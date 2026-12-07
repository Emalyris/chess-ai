# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Small tools that make train.py FAST, kept here so train.py stays short:
#   1) pick_precision()  — uses 16-bit maths on GPUs/TPUs (about 2x faster,
#                          half the memory) and plain 32-bit on a CPU.
#   2) LengthGroupedBatches — puts games of similar length in the same
#                          batch, so we waste almost no time on padding.
#   3) cosine_schedule() — starts the learning rate gently, then lowers it
#                          smoothly, like slowing a car before you park.
#   4) weighted_policy_loss() — "how wrong was each guess", times the
#                          weight data_cache.py gave that move.
# ─────────────────────────────────────────────────────────────────

import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


def tpu_is_available() -> bool:
    """True on a Colab TPU runtime that has torch_xla installed."""
    try:
        import torch_xla.core.xla_model  # noqa: F401  (only checking that it exists)
        return True
    except ImportError:
        return False


def pick_precision() -> str:
    """
    Chooses the number format for training:
      - "bf16": TPUs and newer GPUs (A100, L4, H100) — fast and stable
      - "fp16": older GPUs like the free T4 — fast, needs loss scaling (accelerate does it)
      - "no":   CPU — keep normal 32-bit numbers
    """
    if tpu_is_available():
        return "bf16"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True  # free speed-up on A100/L4
        torch.backends.cudnn.allow_tf32 = True
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "no"


class LengthGroupedBatches(Sampler):
    """
    Short games and long games mixed in one batch means short ones get
    padded with lots of empty seats — wasted work. This sampler shuffles,
    then takes a big handful of examples, sorts that handful by length,
    and cuts it into batches. Batches stay random, but each one is tidy.
    """

    def __init__(self, lengths, batch_size: int, handful_batches: int = 64, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.handful = batch_size * handful_batches
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        batches = []
        for start in range(0, len(order), self.handful):
            handful = sorted(order[start:start + self.handful], key=lambda i: self.lengths[i])
            batches += [handful[i:i + self.batch_size] for i in range(0, len(handful), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


def cosine_schedule(optimizer, total_steps: int, warmup_fraction: float = 0.02, floor: float = 0.1):
    """Warm up for the first 2% of steps, then glide down to 10% of the top learning rate."""
    warmup_steps = max(1, int(total_steps * warmup_fraction))

    def scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def weighted_policy_loss(policy_logits, targets, weights):
    """Average guessing error, where each move counts as much as its weight says."""
    per_move = F.cross_entropy(
        policy_logits.reshape(-1, policy_logits.size(-1)).float(), targets.reshape(-1), reduction="none",
    )
    flat_weights = weights.reshape(-1)
    return (per_move * flat_weights).sum() / flat_weights.sum().clamp_min(1e-6)


def top1_accuracy(policy_logits, targets, weights):
    """Share of real moves where the model's #1 guess was the move actually played."""
    real = weights > 0
    correct = (policy_logits.argmax(dim=-1) == targets) & real
    return correct.sum().item(), real.sum().item()
