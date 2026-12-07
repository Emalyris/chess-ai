# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Makes a trained model stronger by letting the practice engine act as a
# live teacher (a method called DAgger). Each ROUND has three steps:
#
#   1. PLAY   — the model plays games: half against the engine (the
#               opponent it must beat), half against itself. We write
#               down every position it reaches, mistakes included.
#   2. MARK   — the engine looks at every one of those positions and
#               says "the best move here is X". This runs on ALL CPU
#               cores at once, so it is several times faster.
#   3. LEARN  — the model trains to agree with the teacher. Positions
#               where the teacher found a FORCED CHECKMATE count 3x, so
#               the model learns to finish games quickly. The engine
#               itself now always picks the fastest mate (engine.py).
#
# Each new round plays with the improved model, finds its NEW mistakes,
# and adds them to the pile — that pile is what makes DAgger work.
#
#   python finetune.py --base-model models/chess_model_strong.pt --rounds 3
# ─────────────────────────────────────────────────────────────────

import argparse
import os
from multiprocessing import Pool

import chess
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from rich.console import Console

from config import PATHS, PLAY_STYLE_PRESETS, get_device, get_play_style
from vocab import MoveVocab
from model import load_checkpoint, save_checkpoint
from ai_player import model_choose_move
from train_helpers import pick_precision
import engine

console = Console()
MATE_WEIGHT = 3.0  # how much more a "teacher found a checkmate" position counts


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a model with the practice engine as a live teacher.")
    p.add_argument("--base-model", required=True)
    p.add_argument("--out", default=None, help="Output filename (default: <base>_finetuned.pt).")
    p.add_argument("--rounds", type=int, default=3, help="Play -> mark -> learn cycles.")
    p.add_argument("--games-per-round", type=int, default=40)
    p.add_argument("--engine-depth", type=int, default=3, help="Teacher strength (3 is a good balance).")
    p.add_argument("--opponent-depth", type=int, default=2, help="Engine strength when it plays AGAINST the model.")
    p.add_argument("--play-style", default="balanced", choices=list(PLAY_STYLE_PRESETS.keys()))
    p.add_argument("--max-plies", type=int, default=120)
    p.add_argument("--epochs", type=int, default=2, help="Training passes over the pile, per round.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5, help="Small on purpose: adjust, don't forget.")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2, help="CPU cores for the teacher.")
    return p.parse_args()


def play_games(model, vocab, device, style, num_games, opponent_depth, max_plies):
    """Step 1: returns every position reached, as a list of moves from the start."""
    model.eval()
    positions = []
    for game_number in range(num_games):
        board = chess.Board()
        vs_engine = game_number % 2 == 0                   # every other game is against the engine
        model_is_white = (game_number // 2) % 2 == 0       # and colours alternate
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
            positions.append([m.uci() for m in board.move_stack])
            engine_turn = vs_engine and (board.turn == chess.WHITE) != model_is_white
            move = (engine.choose_best_move(board, depth=opponent_depth) if engine_turn
                    else model_choose_move(model, vocab, board, device, play_style=style))
            board.push(move)
    return positions


def _teacher_label(job):
    """Runs on one CPU core: rebuild the position, ask the engine for its move and score."""
    moves, depth = job
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    best_move, score = engine.choose_best_move_with_score(board, depth)
    return moves, best_move.uci(), score


def mark_positions(positions, depth, workers):
    """Step 2: the engine labels every position, in parallel."""
    with Pool(workers) as pool:
        return pool.map(_teacher_label, [(p, depth) for p in positions], chunksize=8)


def to_example(vocab, block_size, moves, teacher_uci, score):
    """Turns one labelled position into (history ids, teacher move id, value target, weight)."""
    history = ([vocab.bos_id] + vocab.encode(moves))[-block_size:]
    found_mate = engine.is_mate_score(score) and score > 0
    value = 1.0 if found_mate else -1.0 if engine.is_mate_score(score) else max(-1.0, min(1.0, score / 6.0))
    return history, vocab.move_to_id(teacher_uci), value, MATE_WEIGHT if found_mate else 1.0


def collate(batch, pad_id):
    histories, moves, values, weights = zip(*batch)
    length = max(len(h) for h in histories)
    inputs = torch.full((len(batch), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.long)
    for i, h in enumerate(histories):
        inputs[i, :len(h)] = torch.tensor(h)
        mask[i, :len(h)] = 1
    return inputs, mask, torch.tensor(moves), torch.tensor(values), torch.tensor(weights)


def learn(model, examples, args, vocab, accelerator):
    """Step 3: train on the whole pile so far (old mistakes AND new ones)."""
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, vocab.pad_id))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    model.train()
    for epoch in range(args.epochs):
        total, steps = 0.0, 0
        for inputs, mask, teacher_moves, values, weights in loader:
            logits, value = model(inputs, attention_mask=mask)
            last = mask.sum(dim=1) - 1   # we only have a teacher answer for the LAST position
            last_logits = logits[torch.arange(inputs.size(0), device=inputs.device), last].float()
            policy = (F.cross_entropy(last_logits, teacher_moves, reduction="none") * weights).sum() / weights.sum()
            loss = policy + 0.5 * F.mse_loss(value.float(), values.float())
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total, steps = total + policy.item(), steps + 1
        console.print(f"  epoch {epoch + 1}: teacher-agreement loss {total / max(steps, 1):.3f}")
    return accelerator.unwrap_model(model)


def main():
    args = parse_args()
    PATHS.make_folders()
    device = get_device()
    vocab = MoveVocab(PATHS.vocab_file)
    model = load_checkpoint(args.base_model, device)
    style = get_play_style(args.play_style)
    accelerator = Accelerator(mixed_precision=pick_precision())
    out_name = args.out or f"{os.path.splitext(os.path.basename(args.base_model))[0]}_finetuned.pt"
    out_path = os.path.join(PATHS.models_dir, out_name)

    pile = []
    for round_number in range(1, args.rounds + 1):
        console.rule(f"[bold gold1]Round {round_number}/{args.rounds}")
        positions = play_games(model, vocab, device, style, args.games_per_round, args.opponent_depth, args.max_plies)
        console.print(f"Played {args.games_per_round} games -> {len(positions):,} positions. Teacher is marking them...")
        labelled = mark_positions(positions, args.engine_depth, args.workers)
        new_examples = [to_example(vocab, model.cfg.block_size, *item) for item in labelled]
        mates = sum(1 for e in new_examples if e[3] == MATE_WEIGHT)
        pile += new_examples
        console.print(f"Pile now {len(pile):,} positions ({mates} new forced-mate lessons).")
        model = learn(model, pile, args, vocab, accelerator)
        save_checkpoint(model, out_path, extra={"finetune_round": round_number})
        console.print(f"[green]Saved {out_path}[/green]")

    console.print(f"Compare it: [cyan]python benchmark.py --vs-engine --models {out_name}[/cyan]")


if __name__ == "__main__":
    main()
