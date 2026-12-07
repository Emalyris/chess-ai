# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Reads EVERY game in data/pgn/ (about 413,000 master games) once,
# turns each one into move numbers, and saves the result in one small
# file: models/game_cache.pt. Training then loads that file in seconds
# instead of re-reading slow text files every run.
#
# It also decides HOW MUCH each move should teach the model. We want a
# model that wins, and wins fast, so:
#   - moves played by the WINNER count fully
#   - moves played by the LOSER count only a little
#   - short wins count more than long, slow wins
#   - the last few moves of a CHECKMATE count extra ("how to finish")
#   - draws count a little (they still show solid, legal chess)
# Think of a teacher who grades the winning player's answers most
# carefully, and the fastest, cleanest wins most of all.
#
# Run it:  python data_cache.py --workers 4
# ─────────────────────────────────────────────────────────────────

import argparse
import glob
import os
import time
from array import array
from dataclasses import dataclass, asdict
from multiprocessing import Pool

import chess.pgn
import torch

from config import PATHS
from vocab import MoveVocab
from records import GameRecorder


@dataclass
class WeightRules:
    """The grading rules. Change a number here to change what the model values."""
    loser_weight: float = 0.25       # how much the losing side's moves teach
    draw_weight: float = 0.3         # how much a drawn game's moves teach
    quick_win_plies: int = 80        # a win in this many plies (half-moves) gets weight 1.0
    max_speed_bonus: float = 2.0     # very short wins get at most this multiplier
    min_speed_bonus: float = 0.6     # very long wins get at least this multiplier
    mate_finish_plies: int = 10      # the winner's last N plies before checkmate...
    mate_finish_bonus: float = 2.0   # ...get multiplied by this
    min_elo: int = 0                 # skip games where either player is rated below this (0 = keep all)


class MoveCollector(chess.pgn.BaseVisitor):
    """
    A light PGN reader. python-chess normally builds a full tree for every
    game (slow). This one only writes down the moves, the result, and
    whether the last move was a checkmate ('#' in the notation).
    """

    def begin_game(self):
        self.moves, self.headers, self.last_san, self.board, self.broken = [], {}, "", None, False

    def handle_error(self, error):
        self.broken = True  # a typo or illegal move in the file: we drop this one game, not the whole run

    def visit_header(self, tagname, tagvalue):
        self.headers[tagname] = tagvalue

    def begin_variation(self):
        return chess.pgn.SKIP  # side lines are opinions, not the real game

    def parse_san(self, board, san):
        self.last_san = san
        return board.parse_san(san)

    def visit_move(self, board, move):
        self.moves.append(move.uci())
        self.board = board  # the reader plays the move on this same board right after

    def result(self):
        # Many PGN files leave out the '#', so we also ask the final board directly.
        final_board = getattr(self, "board", None)
        ended_in_mate = self.last_san.endswith("#") or bool(final_board and final_board.is_checkmate())
        result = "broken" if self.broken else self.headers.get("Result", "*")
        return self.moves, result, ended_in_mate, self.headers


def _rating(headers, key):
    try:
        return int(headers.get(key, "0"))
    except ValueError:
        return 0


def move_weights(num_moves: int, result: str, ended_in_mate: bool, rules: WeightRules):
    """Gives one weight per move, plus one for the end-of-game token."""
    if result == "1/2-1/2":
        return [rules.draw_weight] * (num_moves + 1)

    winner_is_white = result == "1-0"
    speed = rules.quick_win_plies / max(num_moves, 1)
    speed = max(rules.min_speed_bonus, min(rules.max_speed_bonus, speed))
    weights = []
    for ply in range(num_moves):
        mover_is_white = ply % 2 == 0
        weight = speed if mover_is_white == winner_is_white else rules.loser_weight
        if ended_in_mate and mover_is_white == winner_is_white and ply >= num_moves - rules.mate_finish_plies:
            weight *= rules.mate_finish_bonus
        weights.append(weight)
    weights.append(speed)  # the end token: "this game is over" after a win
    return weights


def _read_one_file(job):
    """Runs inside a worker process: reads one .pgn file, returns its usable games."""
    pgn_path, rules = job
    games = []
    with open(pgn_path, encoding="utf-8", errors="ignore") as pgn_file:
        while True:
            parsed = chess.pgn.read_game(pgn_file, Visitor=MoveCollector)
            if parsed is None:
                break
            moves, result, ended_in_mate, headers = parsed
            if len(moves) < 4 or result not in ("1-0", "0-1", "1/2-1/2"):
                continue
            if rules.min_elo and min(_rating(headers, "WhiteElo"), _rating(headers, "BlackElo")) < rules.min_elo:
                continue
            games.append((moves, result, ended_in_mate))
    return games


def build_cache(pgn_dir, games_dir, out_path, workers, rules: WeightRules):
    """Reads all games (in parallel), encodes them, and saves one cache file."""
    started = time.time()
    pgn_files = sorted(glob.glob(os.path.join(pgn_dir, "*.pgn")))
    with Pool(workers) as pool:
        per_file = pool.map(_read_one_file, [(path, rules) for path in pgn_files], chunksize=1)
    all_games = [game for file_games in per_file for game in file_games]
    for record in GameRecorder(games_dir).load_all_games():  # your own saved games too
        if len(record["moves_uci"]) >= 4:
            all_games.append((record["moves_uci"], record.get("result", "*"), False))

    vocab = MoveVocab(PATHS.vocab_file)
    # array() stores plain numbers compactly — a Python list of 35 million
    # numbers would need several GB of memory, an array needs about 70 MB.
    tokens, weights, offsets, results = array("h"), array("f"), [0], []
    for moves, result, ended_in_mate in all_games:
        game_tokens = [vocab.bos_id] + vocab.encode(moves) + [vocab.eos_id]
        tokens.extend(game_tokens)
        weights.extend([0.0] + move_weights(len(moves), result, ended_in_mate, rules))
        offsets.append(len(tokens))
        results.append({"1-0": 1, "0-1": -1}.get(result, 0))

    cache = {
        "tokens": torch.frombuffer(tokens, dtype=torch.int16).clone(),
        "weights": torch.frombuffer(weights, dtype=torch.float32).to(torch.float16),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "results": torch.tensor(results, dtype=torch.int8),
        "rules": asdict(rules),
        "mates": sum(1 for g in all_games if g[2]),
    }
    torch.save(cache, out_path)
    print(f"Saved {len(all_games):,} games ({len(tokens):,} tokens, {cache['mates']:,} end in mate) "
          f"to {out_path} in {time.time() - started:.0f}s")
    return cache


def main():
    parser = argparse.ArgumentParser(description="Read all PGN games once and save a fast training cache.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--out", type=str, default=os.path.join(PATHS.models_dir, "game_cache.pt"))
    parser.add_argument("--min-elo", type=int, default=0, help="Skip games with a player rated below this.")
    parser.add_argument("--loser-weight", type=float, default=WeightRules.loser_weight)
    parser.add_argument("--draw-weight", type=float, default=WeightRules.draw_weight)
    args = parser.parse_args()
    PATHS.make_folders()
    rules = WeightRules(loser_weight=args.loser_weight, draw_weight=args.draw_weight, min_elo=args.min_elo)
    build_cache(PATHS.pgn_dir, PATHS.games_dir, args.out, args.workers, rules)


if __name__ == "__main__":
    main()
