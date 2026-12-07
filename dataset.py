# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Hands training examples to train.py, read from the fast cache file
# that data_cache.py builds (models/game_cache.pt).
#
# Each example is a slice of one real game:
#   - the moves so far (what the model reads)
#   - the next move at every point (what the model must guess)
#   - a WEIGHT for every guess (from data_cache.py: winners' moves, short
#     wins and checkmate finishes count most)
#   - one random point in the slice where the model must also say
#     "who is winning here?", graded against how the game really ended
#
# Picking a RANDOM point for the "who is winning" question matters. If we
# always asked at the very end of the game, the model would only learn
# to judge finished positions — useless for MCTS look-ahead, which asks
# about positions in the middle of the game.
# ─────────────────────────────────────────────────────────────────

import os
import random

import torch
from torch.utils.data import Dataset

from config import PATHS


def load_or_build_cache(cache_path: str, workers: int = None):
    """Loads the game cache, or builds it once if it does not exist yet."""
    if not os.path.exists(cache_path):
        from data_cache import build_cache, WeightRules
        print(f"No cache at {cache_path} yet — reading every PGN game once (this happens one time only)...")
        build_cache(PATHS.pgn_dir, PATHS.games_dir, cache_path, workers or os.cpu_count() or 2, WeightRules())
    return torch.load(cache_path, weights_only=False)


class CachedGameDataset(Dataset):
    """
    Cuts every game into slices that fit the model's memory (block_size).
    split='train' uses 99% of games, split='val' keeps 1% aside so we can
    check the model on games it has NEVER seen (an honest test).
    """

    def __init__(self, cache: dict, block_size: int, split: str = "train"):
        self.tokens = cache["tokens"]
        self.weights = cache["weights"]
        self.results = cache["results"]
        offsets = cache["offsets"].tolist()
        self.samples = []      # each item: (game_index, start, end) inside the token list
        self.lengths = []      # slice lengths, used to group similar lengths into one batch

        for game_index in range(len(offsets) - 1):
            is_val_game = game_index % 100 == 0
            if is_val_game != (split == "val"):
                continue
            game_start, game_end = offsets[game_index], offsets[game_index + 1]
            for start in range(game_start, game_end - 1, block_size):
                end = min(start + block_size + 1, game_end)
                if end - start >= 4:
                    self.samples.append((game_index, start - game_start, end - game_start))
                    self.lengths.append(end - start - 1)
        self.offsets = offsets

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        game_index, start, end = self.samples[idx]
        base = self.offsets[game_index]
        chunk = self.tokens[base + start: base + end].long()
        target_weights = self.weights[base + start + 1: base + end].float()

        # Pick one random point to ask "who is winning?". At input position p,
        # (start + p) moves have been played, so White is to move when it is even.
        value_index = random.randrange(chunk.size(0) - 1)
        white_to_move = (start + value_index) % 2 == 0
        result_white_pov = float(self.results[game_index])
        value_target = result_white_pov if white_to_move else -result_white_pov

        return chunk[:-1], chunk[1:], target_weights, value_index, value_target


def collate_batch(batch, pad_id: int, pad_multiple: int = 16, fixed_length: int = None, max_length: int = None):
    """
    Pads every slice in the batch to the same length, like adding blank
    pages so notebooks stack evenly. Lengths round up to a multiple of 16
    (GPUs like round numbers), but never past max_length. On a TPU, fixed_length pads everything to
    ONE size, because a TPU re-plans its work for every new shape it sees.
    """
    inputs, targets, weights, value_index, value_targets = zip(*batch)
    longest = max(x.size(0) for x in inputs)
    length = fixed_length or ((longest + pad_multiple - 1) // pad_multiple) * pad_multiple
    if max_length:
        length = min(length, max_length)  # never longer than the model's memory (e.g. 220, not 224)

    padded_inputs = torch.full((len(batch), length), pad_id, dtype=torch.long)
    padded_targets = torch.full((len(batch), length), pad_id, dtype=torch.long)
    padded_weights = torch.zeros((len(batch), length), dtype=torch.float)
    attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
    for i, (inp, tgt, wgt) in enumerate(zip(inputs, targets, weights)):
        padded_inputs[i, :inp.size(0)] = inp
        padded_targets[i, :tgt.size(0)] = tgt
        padded_weights[i, :wgt.size(0)] = wgt
        attention_mask[i, :inp.size(0)] = 1

    return (padded_inputs, padded_targets, attention_mask, padded_weights,
            torch.tensor(value_index, dtype=torch.long), torch.tensor(value_targets, dtype=torch.float))
