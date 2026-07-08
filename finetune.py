# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Takes a model you've already trained and makes it play more like the
# practice engine, without needing any downloaded game data. Here's the
# idea, in plain terms:
#
#   1. Your model plays out a bunch of games against itself, choosing
#      its own moves as it normally would.
#   2. At EVERY position along the way, before moving on, the practice
#      engine is asked: "what would you play here instead?" — its
#      answer becomes the "correct" answer for that exact position.
#   3. We then fine-tune your model's weights so it agrees with the
#      engine's answer at every one of those positions.
#
# The key trick is step 1: the model visits positions IT would actually
# reach — including its own mistakes — and the engine corrects exactly
# those spots. This is a well-known technique for teaching a learner
# from a stronger expert, called DAgger (Dataset Aggregation). It tends
# to work better than just copying the engine's own games, because it
# specifically targets the model's own blind spots instead of positions
# it may never encounter.
#
# Run it like this:
#   python finetune.py --base-model models/chess_model_balanced.pt
#   python finetune.py --base-model models/chess_model_balanced.pt \
#       --num-games 80 --engine-depth 3 --epochs 5 --out my_finetuned_model.pt
# ─────────────────────────────────────────────────────────────────

import argparse
import os

import chess
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import PATHS, get_device, get_play_style
from vocab import MoveVocab
from model import load_checkpoint, save_checkpoint
from ai_player import model_choose_move
import engine

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a trained model using the practice engine as a live teacher.")
    parser.add_argument("--base-model", type=str, required=True, help="Path to the existing checkpoint to improve.")
    parser.add_argument("--out", type=str, default=None, help="Output filename (default: <base name>_finetuned.pt).")
    parser.add_argument("--num-games", type=int, default=40, help="Self-play games to generate teaching positions from.")
    parser.add_argument("--engine-depth", type=int, default=3, help="How deep the teacher engine searches (higher = stronger, slower teacher).")
    parser.add_argument("--play-style", type=str, default="balanced", choices=["solid", "balanced", "creative", "deep_think"], help="Style the model uses to generate its own self-play games.")
    parser.add_argument("--max-plies", type=int, default=60, help="Longest a single self-play game is allowed to run.")
    parser.add_argument("--epochs", type=int, default=3, help="Passes over the collected teaching positions.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5, help="Fine-tuning learning rate — deliberately much smaller than train.py's, so the model adjusts instead of forgetting everything it already knows.")
    return parser.parse_args()


def _trimmed_history_ids(vocab: MoveVocab, board: chess.Board, block_size: int):
    """Same trimming rule as ai_player.py: never hand the model more moves than its context window."""
    history = [vocab.bos_id] + vocab.encode([m.uci() for m in board.move_stack])
    if len(history) > block_size:
        history = history[-block_size:]
    return history


def _engine_value_estimate(board: chess.Board) -> float:
    """
    Converts the engine's raw 'pawns' evaluation into the same -1..1 scale
    the model's value head uses, from the perspective of whoever is about
    to move (matching the convention used everywhere else in this project).
    """
    raw_score = engine.evaluate_board(board)  # White's perspective, in "pawns"
    mover_sign = 1 if board.turn == chess.WHITE else -1
    mover_perspective = raw_score * mover_sign

    if abs(mover_perspective) > 500:  # evaluate_board returns ±9999 for checkmate
        return 1.0 if mover_perspective > 0 else -1.0
    return max(-1.0, min(1.0, mover_perspective / 6.0))  # ~6 pawns of advantage already "feels" maxed out


def collect_teaching_examples(model, vocab, device, num_games, engine_depth, play_style, max_plies, block_size, progress, task_id):
    """
    Plays `num_games` self-play games with the model, and at every
    position records (position so far, engine's recommended move,
    engine's evaluation) as one training example.
    """
    examples = []  # each item: (history_ids, teacher_move_id, value_target)

    for _ in range(num_games):
        board = chess.Board()
        for _ply in range(max_plies):
            if board.is_game_over(claim_draw=True):
                break

            teacher_move = engine.choose_best_move(board, depth=engine_depth)
            teacher_move_id = vocab.move_to_id(teacher_move.uci())
            history_ids = _trimmed_history_ids(vocab, board, block_size)
            value_target = _engine_value_estimate(board)
            examples.append((history_ids, teacher_move_id, value_target))

            # Advance the game with the MODEL's own move (not the teacher's) —
            # this is what lets the model's own tendencies and mistakes get visited,
            # so the teacher's corrections land exactly where they're needed.
            model_move = model_choose_move(model, vocab, board, device, play_style=play_style)
            board.push(model_move)

        progress.update(task_id, advance=1)

    return examples


class TeachingDataset(Dataset):
    """Each example: one position, and the single move the engine says is correct there."""

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        history_ids, teacher_move_id, value_target = self.examples[idx]
        return (
            torch.tensor(history_ids, dtype=torch.long),
            torch.tensor(teacher_move_id, dtype=torch.long),
            torch.tensor(value_target, dtype=torch.float),
        )


def collate_teaching_batch(batch, pad_id: int):
    """Pads positions to the same length within a batch, same idea as dataset.py's collate_batch."""
    inputs, teacher_moves, value_targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)

    padded_inputs = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, inp in enumerate(inputs):
        padded_inputs[i, :inp.size(0)] = inp
        attention_mask[i, :inp.size(0)] = 1

    return padded_inputs, attention_mask, torch.stack(teacher_moves), torch.stack(value_targets)


def run_finetune_epoch(model, loader, optimizer, accelerator, value_loss_weight, progress, task_id):
    model.train()
    policy_loss_fn = nn.CrossEntropyLoss()
    running_policy_loss, running_value_loss, step_count = 0.0, 0.0, 0

    for inputs, mask, teacher_moves, value_targets in loader:
        with accelerator.accumulate(model):
            policy_logits, value = model(inputs, attention_mask=mask)

            # We only ever have a "correct answer" for the LAST position in each
            # sequence (that's the position the teacher was actually asked about),
            # so we only score the model's prediction there — not every position
            # in the sequence like train.py's language-model-style training does.
            last_index = mask.sum(dim=1).long() - 1
            batch_index = torch.arange(inputs.size(0), device=inputs.device)
            last_logits = policy_logits[batch_index, last_index]

            policy_loss = policy_loss_fn(last_logits, teacher_moves)
            value_loss = nn.functional.mse_loss(value, value_targets)
            loss = policy_loss + value_loss_weight * value_loss

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        running_policy_loss += policy_loss.item()
        running_value_loss += value_loss.item()
        step_count += 1
        progress.update(task_id, advance=1)

    return running_policy_loss / max(step_count, 1), running_value_loss / max(step_count, 1)


def plot_losses(history: dict, save_path: str):
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["policy_loss"], marker="o", label="Policy loss (matching the teacher's move)")
    plt.plot(history["epoch"], history["value_loss"], marker="o", label="Value loss (matching the teacher's evaluation)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (lower is better)")
    plt.title("Fine-Tuning Against the Practice Engine")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    console.print(f"[green]\u2713 Saved loss chart to {save_path}[/green]")


def main():
    args = parse_args()
    PATHS.make_folders()
    device = get_device()
    vocab = MoveVocab(PATHS.vocab_file)

    console.rule("[bold gold1]\u265E  Fine-Tuning Against the Practice Engine  \u265E")

    if not os.path.exists(args.base_model):
        console.print(f"[red]Couldn't find {args.base_model} — check the path and try again.[/red]")
        return

    model = load_checkpoint(args.base_model, device)
    play_style = get_play_style(args.play_style)

    summary_table = Table(title="Fine-Tuning Setup")
    summary_table.add_column("Setting")
    summary_table.add_column("Value")
    summary_table.add_row("Base model", args.base_model)
    summary_table.add_row("Device", str(device))
    summary_table.add_row("Self-play games", str(args.num_games))
    summary_table.add_row("Teacher engine depth", str(args.engine_depth))
    summary_table.add_row("Self-play style", args.play_style)
    summary_table.add_row("Epochs", str(args.epochs))
    console.print(summary_table)

    # ── Phase 1: generate teaching positions ────────────────────
    model.eval()  # no dropout noise while the model is choosing its self-play moves
    console.print("\n[bold]Phase 1 — playing self-play games and asking the engine to correct them...[/bold]")
    with Progress(
        TextColumn("[progress.description]{task.description}"), BarColumn(), TimeRemainingColumn(), console=console,
    ) as progress:
        task_id = progress.add_task("Self-play games", total=args.num_games)
        examples = collect_teaching_examples(
            model, vocab, device, args.num_games, args.engine_depth, play_style, args.max_plies,
            model.cfg.block_size, progress, task_id,
        )
    console.print(f"[green]Collected {len(examples)} position/teacher-move examples.[/green]")

    if not examples:
        console.print("[red]No teaching positions were collected — try a higher --max-plies or --num-games.[/red]")
        return

    # ── Phase 2: fine-tune on the engine's corrections ──────────
    console.print("\n[bold]Phase 2 — fine-tuning the model on the engine's corrections...[/bold]")
    dataset = TeachingDataset(examples)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda batch: collate_teaching_batch(batch, vocab.pad_id),
    )

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    accelerator = Accelerator()
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    history = {"epoch": [], "policy_loss": [], "value_loss": []}
    with Progress(
        TextColumn("[progress.description]{task.description}"), BarColumn(), TimeRemainingColumn(), console=console,
    ) as progress:
        for epoch in range(1, args.epochs + 1):
            task_id = progress.add_task(f"\u265F Epoch {epoch}/{args.epochs}", total=len(loader))
            policy_loss, value_loss = run_finetune_epoch(model, loader, optimizer, accelerator, 0.5, progress, task_id)
            history["epoch"].append(epoch)
            history["policy_loss"].append(policy_loss)
            history["value_loss"].append(value_loss)
            console.print(f"Epoch {epoch}: policy loss {policy_loss:.3f}, value loss {value_loss:.3f}")

    # ── Save the result ──────────────────────────────────────────
    base_name = os.path.splitext(os.path.basename(args.base_model))[0]
    out_name = args.out or f"{base_name}_finetuned.pt"
    out_path = os.path.join(PATHS.models_dir, out_name)
    save_checkpoint(accelerator.unwrap_model(model), out_path)
    console.print(f"[green]\u2713 Saved fine-tuned model to {out_path}[/green]")

    plot_path = os.path.join(PATHS.plots_dir, f"finetune_loss_{base_name}.png")
    plot_losses(history, plot_path)

    console.rule("[bold gold1]Done[/bold gold1]")
    console.print(
        f"[bold]Compare it to the original:[/bold] [cyan]python benchmark.py[/cyan] "
        f"now that both {os.path.basename(args.base_model)} and {out_name} are in models/."
    )


if __name__ == "__main__":
    main()
