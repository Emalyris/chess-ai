# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Every game played (whether in the terminal with play.py, or in the
# browser with app.py) gets saved to disk here. Think of it like a
# chess diary: every move, every capture, who won, and when.
# Two reasons this matters:
#   1) You can look back at old games later (a "history" feature).
#   2) train.py can read these saved games back in as MORE training
#      data, so the model can slowly learn from games it actually
#      played — not just from files you downloaded.
# ─────────────────────────────────────────────────────────────────

import os
import json
import glob
from datetime import datetime, timezone

import chess
import chess.pgn

from config import PATHS


class GameRecorder:
    """Handles saving a finished (or in-progress) game to disk and reading them back."""

    def __init__(self, games_dir: str = None):
        self.games_dir = games_dir or PATHS.games_dir
        os.makedirs(self.games_dir, exist_ok=True)

    def save_game(self, board: chess.Board, white_name: str, black_name: str, game_id: str = None) -> str:
        """
        Writes one finished (or ongoing) game to a .json file.
        Returns the file path it was saved to, in case the caller wants it.
        """
        game_id = game_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        record = {
            "game_id": game_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "white": white_name,
            "black": black_name,
            "result": board.result(claim_draw=True),
            "moves_uci": [move.uci() for move in board.move_stack],
            "final_fen": board.fen(),
        }
        file_path = os.path.join(self.games_dir, f"{game_id}.json")
        with open(file_path, "w") as f:
            json.dump(record, f, indent=2)
        return file_path

    def load_all_games(self):
        """Reads back every saved game as a list of move-lists, for extra training data."""
        games = []
        for file_path in sorted(glob.glob(os.path.join(self.games_dir, "*.json"))):
            with open(file_path) as f:
                games.append(json.load(f))
        return games

    def list_recent(self, limit: int = 20):
        """Returns the newest few games first — handy for a 'game history' list in the UI."""
        games = self.load_all_games()
        games.sort(key=lambda g: g["saved_at"], reverse=True)
        return games[:limit]

    def export_pgn(self, game_record: dict) -> str:
        """
        Converts one saved JSON game record into standard PGN text — the
        universal chess file format, so you can open it in any chess
        program (lichess.org's "import game" tool, ChessBase, etc.).
        """
        board = chess.Board()
        game = chess.pgn.Game()
        game.headers["White"] = game_record["white"]
        game.headers["Black"] = game_record["black"]
        game.headers["Result"] = game_record["result"]
        game.headers["Date"] = game_record["saved_at"][:10]

        node = game
        for uci_move in game_record["moves_uci"]:
            move = chess.Move.from_uci(uci_move)
            node = node.add_variation(move)
            board.push(move)

        return str(game)


if __name__ == "__main__":
    # Quick demo: record a short fake game, then read it straight back.
    PATHS.make_folders()
    demo_board = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        demo_board.push(chess.Move.from_uci(uci))

    recorder = GameRecorder()
    saved_path = recorder.save_game(demo_board, white_name="demo-human", black_name="demo-engine")
    print("Saved to:", saved_path)

    games = recorder.load_all_games()
    print(f"Found {len(games)} saved game(s) on disk.")
    print("PGN of the last one:\n", recorder.export_pgn(games[-1]))
