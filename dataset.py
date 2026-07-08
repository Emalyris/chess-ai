# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# train.py needs lots of example games to learn from. This file finds
# them (from .pgn files you download, plus any games you've played and
# saved with records.py), turns each game into a list of move-ids using
# our vocabulary, and serves them up in batches for training — like a
# teaching assistant handing out worksheets to the model one stack at a time.
#
# It also works out a real "value target" for every training example:
# who actually went on to win THIS game, from the perspective of
# whoever was about to move at that point. Earlier versions of this
# file skipped this and just trained the value head toward a constant
# 0 — which meant the value head never learned anything. That mattered
# once MCTS came along (see mcts.py), since search quality depends
# entirely on the value head giving an honest opinion.
# ─────────────────────────────────────────────────────────────────

import glob
import os

import chess
import chess.pgn
import torch
from torch.utils.data import Dataset

from vocab import MoveVocab
from records import GameRecorder


def _games_from_pgn_files(pgn_dir: str, max_games: int):
    """Reads every .pgn file in a folder and yields each game as (moves, result_string)."""
    games_found = 0
    for pgn_path in sorted(glob.glob(os.path.join(pgn_dir, "*.pgn"))):
        with open(pgn_path, encoding="utf-8", errors="ignore") as pgn_file:
            while games_found < max_games:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break  # reached the end of this file
                moves = [move.uci() for move in game.mainline_moves()]
                if len(moves) >= 4:  # skip tiny/aborted games, they teach us nothing useful
                    yield moves, game.headers.get("Result", "*")
                    games_found += 1


def _games_from_recorded_play(games_dir: str):
    """Pulls in games you've actually played through play.py or app.py, with their real result."""
    recorder = GameRecorder(games_dir)
    for record in recorder.load_all_games():
        if len(record["moves_uci"]) >= 4:
            yield record["moves_uci"], record.get("result", "*")


def _result_to_value(result_string: str) -> float:
    """Turns a PGN result like '1-0' into a -1..1 number from White's perspective."""
    return {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}.get(result_string, 0.0)


class ChessMoveDataset(Dataset):
    """
    Each training example is: "here are the first N moves of a game,
    predict move N+1, and also guess who's winning at that point" — where
    "who's winning" is graded against what actually happened by the end
    of that real game.
    """

    def __init__(self, pgn_dir: str, games_dir: str, vocab: MoveVocab, block_size: int, max_games: int = 5000):
        self.vocab = vocab
        self.block_size = block_size
        self.examples = []  # each item: (list_of_move_ids, value_target)

        all_games = list(_games_from_pgn_files(pgn_dir, max_games))
        all_games += list(_games_from_recorded_play(games_dir))

        for moves, result_string in all_games:
            result_white_pov = _result_to_value(result_string)
            num_moves = len(moves)
            move_ids = [vocab.bos_id] + vocab.encode(moves) + [vocab.eos_id]

            # A game can be longer than the model's memory window, so we
            # slide a window across it, creating several training examples
            # from one long game — like cutting a long book into chapters.
            for start in range(0, max(1, len(move_ids) - 1), block_size):
                chunk = move_ids[start:start + block_size + 1]
                if len(chunk) < 4:
                    continue

                # Figure out whose turn it is right after this chunk's last
                # input token — White moves on ply 0, 2, 4..., Black on
                # ply 1, 3, 5..., so the value target needs to flip
                # depending on who's actually about to move there.
                last_index_in_game = min(max(start + len(chunk) - 2, 0), num_moves)
                mover_is_white = (last_index_in_game % 2 == 0)
                value_target = result_white_pov if mover_is_white else -result_white_pov

                self.examples.append((chunk, value_target))

        if not self.examples:
            raise ValueError(
                "No training games were found! Drop some .pgn files into data/pgn/ "
                "(for example, a game export from lichess.org) and try again."
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        chunk, value_target = self.examples[idx]
        # The model reads all-but-the-last move, and tries to predict all-but-the-first —
        # a one-step-ahead sliding comparison, the standard way to train a language model.
        input_ids = chunk[:-1]
        target_ids = chunk[1:]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
            torch.tensor(value_target, dtype=torch.float),
        )


def collate_batch(batch, pad_id: int):
    """
    Games in a batch aren't all the same length, so we pad the short ones
    with the <pad> token up to the longest one in the batch — like adding
    blank pages to shorter notebooks so they all stack evenly.
    """
    inputs, targets, value_targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)

    padded_inputs = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    padded_targets = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        padded_inputs[i, :inp.size(0)] = inp
        padded_targets[i, :tgt.size(0)] = tgt
        attention_mask[i, :inp.size(0)] = 1

    return padded_inputs, padded_targets, attention_mask, torch.stack(value_targets)
