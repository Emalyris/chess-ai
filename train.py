# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# This is the "practice session" — it shows the neural network thousands
# of real chess moves and, bit by bit, adjusts its internal numbers so
# its guesses get closer to what actually happened in those games.
#
# Run it from a terminal like this:
#   python train.py --epochs 5
#
# It uses `accelerate` so the exact same code works whether you're on a
# plain CPU, an Nvidia GPU, or Apple Silicon — it detects the hardware
# and adapts automatically. It uses `rich` to print a live, readable
# progress bar instead of a wall of text, and `matplotlib` to draw a
# graph of the loss (how wrong the model is) going down over time.
# ─────────────────────────────────────────────────────────────────

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from accelerate import Accelerator
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
import matplotlib
matplotlib.use("Agg")  # draw graphs to a file instead of trying to pop up a window
import matplotlib.pyplot as plt

from config import PATHS, TRAIN_CFG, MODEL_PRESETS, get_model_preset
from vocab import MoveVocab
from model import ChessTransformer, save_checkpoint
from dataset import ChessMoveDataset, collate_batch

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="Train the chess-playing neural network.")
    parser.add_argument("--epochs", type=int, default=TRAIN_CFG.epochs, help="How many full passes over the data.")
    parser.add_argument("--batch-size", type=int, default=TRAIN_CFG.batch_size)
    parser.add_argument("--lr", type=float, default=TRAIN_CFG.learning_rate)
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to continue training from.")
    parser.add_argument(
        "--preset", type=str, default="balanced", choices=list(MODEL_PRESETS.keys()),
        help="Which brain size to train — 'nano' (fast, light), 'balanced' (default), or 'strong' (slow, deep). "
             "Train a few different presets to get genuinely different opponents for AI-vs-AI mode.",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Checkpoint filename to save as (defaults to chess_model_<preset>.pt).",
    )
    return parser.parse_args()


def run_one_epoch(model, loader, optimizer, accelerator, vocab, epoch_num, total_epochs, progress, task_id):
    """Shows the model every batch once, and updates its weights after each one."""
    model.train()
    policy_loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    running_policy_loss, running_value_loss, step_count = 0.0, 0.0, 0

    for step, (inputs, targets, mask, value_targets) in enumerate(loader):
        with accelerator.accumulate(model):
            policy_logits, value = model(inputs, attention_mask=mask)

            # Policy loss: "how wrong was the model about which move comes next?"
            # We reshape so every position in every game is judged individually.
            policy_loss = policy_loss_fn(
                policy_logits.reshape(-1, policy_logits.size(-1)),
                targets.reshape(-1),
            )

            # Value loss: "how wrong was the model's who's-winning guess?"
            # value_targets comes from dataset.py — the REAL outcome of that
            # game, from the perspective of whoever was about to move at
            # each position. This is what makes the value head (and
            # therefore MCTS, see mcts.py) worth trusting.
            value_loss = nn.functional.mse_loss(value, value_targets)

            loss = policy_loss + TRAIN_CFG.value_loss_weight * value_loss

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), TRAIN_CFG.grad_clip)
            optimizer.step()
            optimizer.zero_grad()

        running_policy_loss += policy_loss.item()
        running_value_loss += value_loss.item()
        step_count += 1

        if step % TRAIN_CFG.log_every == 0:
            progress.update(
                task_id,
                advance=TRAIN_CFG.log_every,
                description=f"[cyan]Epoch {epoch_num}/{total_epochs} — "
                             f"policy loss {running_policy_loss/step_count:.3f}, "
                             f"value loss {running_value_loss/step_count:.3f}",
            )

    return running_policy_loss / max(step_count, 1), running_value_loss / max(step_count, 1)


def plot_losses(history: dict, save_path: str):
    """Draws a simple line chart of the losses over each epoch and saves it as an image."""
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["policy_loss"], marker="o", label="Policy loss (move prediction)")
    plt.plot(history["epoch"], history["value_loss"], marker="o", label="Value loss (position evaluation)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (lower is better)")
    plt.title("Chess Model Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    console.print(f"[green]Saved loss chart to {save_path}[/green]")


def main():
    args = parse_args()
    PATHS.make_folders()

    console.rule(f"[bold gold1]\u265E  Chess Neural Network — Training ({args.preset} preset)  \u265E")

    vocab = MoveVocab(PATHS.vocab_file)
    model_cfg = get_model_preset(args.preset)
    model_cfg.vocab_size = len(vocab)  # keep the model in sync with the real move dictionary

    dataset = ChessMoveDataset(PATHS.pgn_dir, PATHS.games_dir, vocab, model_cfg.block_size, TRAIN_CFG.max_games_from_pgn)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, vocab.pad_id),
    )

    accelerator = Accelerator()
    model = ChessTransformer(model_cfg)

    if args.resume and os.path.exists(args.resume):
        console.print(f"[yellow]\u21BB Resuming from checkpoint: {args.resume}[/yellow]")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=TRAIN_CFG.weight_decay)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    summary_table = Table(title="\u2699  Training Setup", title_style="bold gold1")
    summary_table.add_column("Setting", style="bright_black")
    summary_table.add_column("Value", style="bold white")
    summary_table.add_row("Preset", args.preset)
    summary_table.add_row("Device", str(accelerator.device))
    summary_table.add_row("Training games (chunks)", str(len(dataset)))
    summary_table.add_row("Vocabulary size", str(len(vocab)))
    summary_table.add_row("Model parameters", f"{model.num_parameters():,}" if hasattr(model, "num_parameters") else "n/a")
    summary_table.add_row("Epochs", str(args.epochs))
    summary_table.add_row("Batch size", str(args.batch_size))
    console.print(summary_table)

    history = {"epoch": [], "policy_loss": [], "value_loss": []}
    checkpoint_name = args.out or f"chess_model_{args.preset}.pt"
    checkpoint_path = os.path.join(PATHS.models_dir, checkpoint_name)

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        for epoch in range(1, args.epochs + 1):
            task_id = progress.add_task(f"\u265F Epoch {epoch}/{args.epochs}", total=len(loader))
            policy_loss, value_loss = run_one_epoch(
                model, loader, optimizer, accelerator, vocab, epoch, args.epochs, progress, task_id
            )
            history["epoch"].append(epoch)
            history["policy_loss"].append(policy_loss)
            history["value_loss"].append(value_loss)

            unwrapped_model = accelerator.unwrap_model(model)
            save_checkpoint(unwrapped_model, checkpoint_path)
            console.print(f"[green]\u2713 Checkpoint saved -> {checkpoint_path}[/green]")

    plot_path = os.path.join(PATHS.plots_dir, f"training_loss_{args.preset}.png")
    plot_losses(history, plot_path)
    console.rule(f"[bold gold1]\u265B  Training complete — {checkpoint_name} is ready to play  \u265B")
    console.print(
        f"[bold]Play it right now:[/bold] [cyan]python play.py --model models/{checkpoint_name}[/cyan]\n"
        "[bold]Tip:[/bold] this starter run used only a handful of sample games. "
        "Drop real .pgn files (e.g. exported from lichess.org) into data/pgn/ and "
        "re-run this script for a genuinely strong player — see the README's "
        "'Making it stronger' section. Try training a couple of different --preset "
        "options too, then set them against each other in the web app's AI vs AI mode!"
    )


if __name__ == "__main__":
    main()
