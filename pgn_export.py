# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Turns every game you've saved (data/games/*.json) into standard PGN
# files — the universal chess file format every chess program can open
# (lichess.org's "import game" tool, ChessBase, Chess.com's analysis
# board, and so on). Handy for reviewing your games somewhere else, or
# just archiving them outside this project.
#
# Run it any time with:
#   python pgn_export.py                       # one combined file with every saved game
#   python pgn_export.py --split               # one .pgn file per game instead
#   python pgn_export.py --output-dir my_games # choose where the files land
#
# IMPORTANT: this writes to data/pgn_exported/ by default, NOT data/pgn/.
# train.py already reads your saved games directly from data/games/, so
# if these exports also landed in data/pgn/, every game would be counted
# TWICE during training. Keeping them separate avoids that — if you ever
# want to intentionally feed exported games back in a second time (to
# weight them more heavily), you can manually copy files from here into
# data/pgn/, but that's a deliberate choice, not the default.
# ─────────────────────────────────────────────────────────────────

import argparse
import os

from rich.console import Console

from config import PATHS
from records import GameRecorder

console = Console()
DEFAULT_OUTPUT_DIR = os.path.join(PATHS.root, "data", "pgn_exported")


def parse_args():
    parser = argparse.ArgumentParser(description="Export your saved games to standard PGN files.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Folder to write .pgn files into.")
    parser.add_argument("--split", action="store_true", help="Write one .pgn file per game instead of one combined file.")
    parser.add_argument("--combined-name", type=str, default="compiled_games.pgn", help="Filename used when NOT using --split.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    recorder = GameRecorder(PATHS.games_dir)
    games = recorder.load_all_games()

    console.rule("[bold gold1]\u265F  PGN Export  \u265F")

    if not games:
        console.print(
            "[yellow]No saved games found in data/games/ yet.[/yellow] "
            "Play a game first with play.py or the web app, then run this again."
        )
        return

    if args.split:
        for game in games:
            pgn_text = recorder.export_pgn(game)
            file_path = os.path.join(args.output_dir, f"{game['game_id']}.pgn")
            with open(file_path, "w") as f:
                f.write(pgn_text + "\n")
        console.print(f"[green]\u2713 Wrote {len(games)} individual .pgn files to {args.output_dir}[/green]")
    else:
        combined_path = os.path.join(args.output_dir, args.combined_name)
        with open(combined_path, "w") as f:
            for game in games:
                f.write(recorder.export_pgn(game) + "\n\n")
        console.print(f"[green]\u2713 Wrote {len(games)} games into one combined file: {combined_path}[/green]")

    console.print(
        "[dim]Tip: these live in data/pgn_exported/, separate from data/pgn/, so train.py "
        "never counts a saved game twice (it already reads data/games/ directly).[/dim]"
    )


if __name__ == "__main__":
    main()
