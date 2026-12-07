# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# The "practice session". The model reads real master games and, step by
# step, adjusts its numbers so its guesses get closer to the real moves.
#
# What makes this version FAST (see train_helpers.py for the tools):
#   - reads the game cache (data_cache.py), not slow PGN text, every run
#   - 16-bit maths on GPU/TPU, fused attention (model.py), tidy batches
#   - a --time-budget so a Colab session never ends before you save
#
# What makes it learn to WIN FAST: every move carries a weight from
# data_cache.py (winners, short wins and mating moves count most).
#
#   python train.py --preset strong --time-budget 90
#   python train.py --resume models/chess_model_strong.pt --epochs 2 --lr 1e-4
# ─────────────────────────────────────────────────────────────────

import argparse
import functools
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from rich.console import Console

from config import PATHS, TRAIN_CFG, MODEL_PRESETS, ModelConfig, get_model_preset
from vocab import MoveVocab
from model import ChessTransformer, save_checkpoint
from dataset import CachedGameDataset, collate_batch, load_or_build_cache
from train_helpers import (LengthGroupedBatches, cosine_schedule, pick_precision, tpu_is_available,
                           top1_accuracy, weighted_policy_loss)

console = Console()


def parse_args():
    p = argparse.ArgumentParser(description="Train the chess network (fast, weighted toward quick wins).")
    p.add_argument("--preset", default="balanced", choices=list(MODEL_PRESETS.keys()))
    p.add_argument("--epochs", type=int, default=TRAIN_CFG.epochs)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--time-budget", type=float, default=0, help="Stop and save after this many minutes (0 = no limit).")
    p.add_argument("--resume", default=None, help="Continue from this checkpoint (keeps ITS brain size).")
    p.add_argument("--cache", default=os.path.join(PATHS.models_dir, "game_cache.pt"))
    p.add_argument("--out", default=None, help="Checkpoint filename (default chess_model_<preset>.pt).")
    p.add_argument("--compile", action="store_true", help="torch.compile on GPU: faster steps, ~1-2 min warm-up.")
    p.add_argument("--workers", type=int, default=2, help="Background loader processes.")
    return p.parse_args()


def build_model(args, vocab):
    """New model from a preset, or the saved model (and its own size) when resuming."""
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = ChessTransformer(ModelConfig(**saved["config"]))
        model.load_state_dict(saved["model_state"])
        console.print(f"[yellow]Resuming from {args.resume}[/yellow]")
        return model
    cfg = get_model_preset(args.preset)
    cfg.vocab_size = len(vocab)
    return ChessTransformer(cfg)


@torch.no_grad()
def evaluate(model, loader, max_batches=100):
    """Checks the model on held-out games: weighted loss and top-1 move accuracy."""
    model.eval()
    total_loss, batches, correct, counted = 0.0, 0, 0, 0
    for inputs, targets, mask, weights, value_index, value_targets in loader:
        logits, _ = model(inputs, attention_mask=mask, value_index=value_index)
        total_loss += weighted_policy_loss(logits, targets, weights).item()
        hit, seen = top1_accuracy(logits, targets, weights)
        correct, counted, batches = correct + hit, counted + seen, batches + 1
        if batches >= max_batches:
            break
    model.train()
    return total_loss / max(batches, 1), 100.0 * correct / max(counted, 1)


def main():
    args = parse_args()
    PATHS.make_folders()
    started = time.time()
    on_tpu = tpu_is_available()
    accelerator = Accelerator(mixed_precision=pick_precision())

    vocab = MoveVocab(PATHS.vocab_file)
    model = build_model(args, vocab)
    block = model.cfg.block_size
    cache = load_or_build_cache(args.cache)
    train_set, val_set = CachedGameDataset(cache, block, "train"), CachedGameDataset(cache, block, "val")

    # TPU: one fixed shape. GPU/CPU: tidy length groups, padded to multiples of 16.
    collate = functools.partial(collate_batch, pad_id=vocab.pad_id, fixed_length=block if on_tpu else None,
                                max_length=block)
    loader_opts = dict(collate_fn=collate, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    if on_tpu:
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_opts)
    else:
        train_loader = DataLoader(train_set, batch_sampler=LengthGroupedBatches(train_set.lengths, args.batch_size), **loader_opts)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, drop_last=on_tpu, **loader_opts)

    fused = torch.cuda.is_available()  # one fused GPU kernel for the whole optimizer step
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=TRAIN_CFG.weight_decay,
                                  betas=(0.9, 0.95), fused=fused)
    scheduler = cosine_schedule(optimizer, total_steps=len(train_loader) * args.epochs)
    if args.compile and torch.cuda.is_available():
        model = torch.compile(model, dynamic=True)
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler)

    out_name = args.out or f"chess_model_{args.preset}.pt"
    out_path = os.path.join(PATHS.models_dir, out_name)
    console.print(f"[bold]Device[/bold] {accelerator.device} | precision {accelerator.mixed_precision} | "
                  f"{len(train_set):,} train slices, {len(val_set):,} val | block {block} | batch {args.batch_size}")

    step, out_of_time = 0, False
    for epoch in range(1, args.epochs + 1):
        for inputs, targets, mask, weights, value_index, value_targets in train_loader:
            logits, value = model(inputs, attention_mask=mask, value_index=value_index)
            policy_loss = weighted_policy_loss(logits, targets, weights)
            value_loss = F.mse_loss(value.float(), value_targets)
            loss = policy_loss + TRAIN_CFG.value_loss_weight * value_loss
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), TRAIN_CFG.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % 100 == 0:
                minutes = (time.time() - started) / 60
                console.print(f"epoch {epoch} step {step}/{len(train_loader) * args.epochs} | "
                              f"policy {policy_loss.item():.3f} value {value_loss.item():.3f} | {minutes:.1f} min")
            if args.time_budget and (time.time() - started) / 60 > args.time_budget:
                out_of_time = True
                break

        val_loss, val_acc = evaluate(model, val_loader)
        save_checkpoint(accelerator.unwrap_model(model), out_path,
                        extra={"epoch": epoch, "val_loss": val_loss, "val_top1": val_acc})
        console.print(f"[green]Epoch {epoch}: held-out loss {val_loss:.3f}, top-1 accuracy {val_acc:.1f}% "
                      f"-> saved {out_path}[/green]")
        if out_of_time:
            console.print("[yellow]Time budget reached — stopped early and saved.[/yellow]")
            break

    console.rule(f"[bold gold1]Done in {(time.time() - started) / 60:.1f} min — {out_name}")


if __name__ == "__main__":
    main()
