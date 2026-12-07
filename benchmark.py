# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# A standalone report card for every "player" you have: the built-in
# practice engine, plus every trained checkpoint sitting in models/.
# It plays a small round-robin tournament between all of them (each
# pair plays a few games, split evenly on color), tallies wins / draws
# / losses, and saves ONE combined image with the results as a bar
# chart — so after you train a new model, you can run this and
# actually see whether it's better than your last one, at a glance.
#
# Run it any time with:
#   python benchmark.py
#   python benchmark.py --games-per-pairing 6 --max-plies 120
#   python benchmark.py --style creative
#   python benchmark.py --vs-engine --style guarded      (each model vs the engine only — much faster)
#   python benchmark.py --vs-engine --models chess_model_strong.pt
#
# Besides wins/draws/losses it reports HOW FAST each player wins:
# the average number of plies (half-moves) per win, and how many wins
# were real checkmates. Fewer plies per win = a sharper finisher.
# ─────────────────────────────────────────────────────────────────

import argparse
import glob
import itertools
import json
import os
import time

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn
from rich.table import Table

from config import PATHS, PLAY_STYLE_PRESETS, get_device, get_play_style
from vocab import MoveVocab
from model import load_checkpoint
from ai_player import model_choose_move
import engine

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark every chess player you have against every other one.")
    parser.add_argument("--games-per-pairing", type=int, default=4, help="Games played between each pair of players (split evenly by color).")
    parser.add_argument("--max-plies", type=int, default=120, help="Adjudicate a game as a draw if it runs on this long without a natural result.")
    parser.add_argument("--style", type=str, default="balanced", choices=list(PLAY_STYLE_PRESETS.keys()), help="Play style applied to every neural-network player.")
    parser.add_argument("--no-engine", action="store_true", help="Skip the built-in practice engine and only compare your trained models.")
    parser.add_argument("--vs-engine", action="store_true", help="Only play each model against the engine (skips model-vs-model games).")
    parser.add_argument("--models", nargs="+", default=None, help="Only these checkpoint filenames (default: every .pt in models/).")
    parser.add_argument("--engine-depth", type=int, default=2, help="How deep the practice engine searches (2 = the app's opponent).")
    return parser.parse_args()


def player_label(player_id: str) -> str:
    """Turns 'engine' / 'chess_model_nano.pt' into something nice to show in charts and tables."""
    if player_id == "engine":
        return "Practice Engine"
    return player_id.replace(".pt", "").replace("chess_model_", "").replace("_", " ").title()


def discover_players(include_engine: bool, only_models=None):
    checkpoints = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PATHS.models_dir, "*.pt"))
                         if os.path.basename(p) != "game_cache.pt")  # the training cache is data, not a player
    if only_models:
        checkpoints = [c for c in checkpoints if c in only_models]
    players = list(checkpoints)
    if include_engine:
        players.append("engine")
    return players


def pick_move(player_id: str, board: chess.Board, vocab, device, style, model_cache: dict, engine_depth: int = 2):
    """Asks whichever kind of player this is for its next move."""
    if player_id == "engine":
        return engine.choose_best_move(board, depth=engine_depth)
    if player_id not in model_cache:
        model_cache[player_id] = load_checkpoint(os.path.join(PATHS.models_dir, player_id), device)
        model_cache[player_id].eval()
    return model_choose_move(model_cache[player_id], vocab, board, device, play_style=style)


def stream_tournament(players, vocab, device, style_name, games_per_pairing, max_plies, pairings=None, engine_depth=2):
    """
    The actual tournament logic, written as a generator that reports
    progress as it happens: every move, every finished game, and a
    running score update — instead of only returning a final answer.
    This is what lets the web app's tournament page show games live;
    run_tournament() below just consumes this same generator for the
    terminal version, so both places play games with identical logic.
    """
    style = get_play_style(style_name)
    model_cache = {}
    stats = {p: {"wins": 0, "draws": 0, "losses": 0, "games": 0, "win_plies": 0, "mates": 0} for p in players}
    pairings = pairings or list(itertools.combinations(players, 2))
    total_games = len(pairings) * games_per_pairing

    yield "tournament_start", {"players": [player_label(p) for p in players], "total_games": total_games}

    game_index = 0
    for player_a, player_b in pairings:
        for game_num in range(games_per_pairing):
            game_index += 1
            # Alternate colors evenly across the games in this pairing.
            white_id, black_id = (player_a, player_b) if game_num % 2 == 0 else (player_b, player_a)
            yield "game_start", {
                "game_index": game_index, "total_games": total_games,
                "white": player_label(white_id), "black": player_label(black_id),
            }

            board = chess.Board()
            for _ in range(max_plies):
                if board.is_game_over(claim_draw=True):
                    break
                mover_id = white_id if board.turn == chess.WHITE else black_id
                move = pick_move(mover_id, board, vocab, device, style, model_cache, engine_depth)
                san = board.san(move)
                board.push(move)
                yield "move", {
                    "game_index": game_index, "san": san, "fen": board.fen(),
                    "mover": player_label(mover_id), "turn": "white" if board.turn == chess.WHITE else "black",
                    "is_check": board.is_check(), "is_checkmate": board.is_checkmate(),
                }

            if board.is_game_over(claim_draw=True):
                outcome = board.outcome(claim_draw=True)
                result = board.result(claim_draw=True)
                reason = outcome.termination.name.replace("_", " ").title() if outcome else "Game over"
            else:
                result, reason = "1/2-1/2", "Move limit reached"

            stats[white_id]["games"] += 1
            stats[black_id]["games"] += 1
            if result in ("1-0", "0-1"):
                winner_id, loser_id = (white_id, black_id) if result == "1-0" else (black_id, white_id)
                stats[winner_id]["wins"] += 1
                stats[winner_id]["win_plies"] += len(board.move_stack)
                stats[winner_id]["mates"] += int(board.is_checkmate())
                stats[loser_id]["losses"] += 1
            else:
                stats[white_id]["draws"] += 1
                stats[black_id]["draws"] += 1

            yield "game_end", {
                "game_index": game_index, "result": result, "reason": reason,
                "white": player_label(white_id), "black": player_label(black_id),
            }
            yield "stats_update", {
                "stats": [
                    {"id": pid, "label": player_label(pid), "score_percent": round(_score_percent(s), 1), **s}
                    for pid, s in sorted(stats.items(), key=lambda item: _score_percent(item[1]), reverse=True)
                ]
            }

    yield "tournament_end", {"stats": stats}


def run_tournament(players, vocab, device, style_name, games_per_pairing, max_plies, pairings=None, engine_depth=2):
    """Terminal version: runs the same generator above, drawing a progress bar as it goes."""
    pairings = pairings or list(itertools.combinations(players, 2))
    total_games = len(pairings) * games_per_pairing
    console.rule(f"[bold gold1]\u265E  Benchmark Tournament — {len(players)} players, {total_games} games  \u265E")

    stats, head_to_head = {}, []
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Playing games...", total=total_games)
        for event_type, data in stream_tournament(players, vocab, device, style_name, games_per_pairing, max_plies,
                                                  pairings=pairings, engine_depth=engine_depth):
            if event_type == "game_end":
                head_to_head.append((data["white"], data["black"], data["result"], data["reason"]))
                progress.update(task_id, advance=1, description=f"{data['white']} vs {data['black']} -> {data['result']}")
            elif event_type == "tournament_end":
                stats = data["stats"]

    return stats, head_to_head


def print_results_table(stats: dict):
    table = Table(title="\U0001F3C6 Tournament Results", title_style="bold gold1")
    table.add_column("Player")
    table.add_column("Games", justify="right")
    table.add_column("Wins", justify="right", style="green")
    table.add_column("Draws", justify="right", style="yellow")
    table.add_column("Losses", justify="right", style="red")
    table.add_column("Score %", justify="right", style="bold gold1")
    table.add_column("Plies/win", justify="right")
    table.add_column("Mates", justify="right")

    ranked = sorted(stats.items(), key=lambda item: _score_percent(item[1]), reverse=True)
    for player_id, s in ranked:
        table.add_row(
            player_label(player_id), str(s["games"]), str(s["wins"]), str(s["draws"]), str(s["losses"]),
            f"{_score_percent(s):.1f}%", average_plies_per_win(s), str(s.get("mates", 0)),
        )
    console.print(table)


def average_plies_per_win(s: dict) -> str:
    """'42.5' plies per win, or '-' if this player never won. Lower = finishes faster."""
    return f"{s['win_plies'] / s['wins']:.1f}" if s.get("wins") else "-"


def _score_percent(s: dict) -> float:
    if s["games"] == 0:
        return 0.0
    points = s["wins"] + 0.5 * s["draws"]
    return 100.0 * points / s["games"]


def save_combined_chart(stats: dict, save_path: str):
    """One image, two views of the same results: overall score, and the win/draw/loss breakdown."""
    ranked = sorted(stats.items(), key=lambda item: _score_percent(item[1]), reverse=True)
    labels = [player_label(p) for p, _ in ranked]
    scores = [_score_percent(s) for _, s in ranked]
    wins = [s["wins"] for _, s in ranked]
    draws = [s["draws"] for _, s in ranked]
    losses = [s["losses"] for _, s in ranked]

    fig, (ax_score, ax_breakdown) = plt.subplots(1, 2, figsize=(12, max(4, len(labels) * 0.6)))

    ax_score.barh(labels, scores, color="#c9a24b")
    ax_score.set_xlabel("Score % (win=1, draw=0.5)")
    ax_score.set_title("Overall Score")
    ax_score.set_xlim(0, 100)
    ax_score.invert_yaxis()

    ax_breakdown.barh(labels, wins, color="#7f9b6e", label="Wins")
    ax_breakdown.barh(labels, draws, left=wins, color="#8a7038", label="Draws")
    ax_breakdown.barh(labels, losses, left=[w + d for w, d in zip(wins, draws)], color="#b5482f", label="Losses")
    ax_breakdown.set_xlabel("Games")
    ax_breakdown.set_title("Win / Draw / Loss Breakdown")
    ax_breakdown.legend()
    ax_breakdown.invert_yaxis()

    fig.suptitle("Chess Mind — Model Benchmark", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    console.print(f"[green]\u2713 Saved combined results chart to {save_path}[/green]")


def main():
    args = parse_args()
    PATHS.make_folders()
    device = get_device()
    vocab = MoveVocab(PATHS.vocab_file)

    players = discover_players(include_engine=not args.no_engine or args.vs_engine, only_models=args.models)
    pairings = [(p, "engine") for p in players if p != "engine"] if args.vs_engine else None
    if len(players) < 2:
        console.print(
            "[red]Need at least 2 players to benchmark. Train a model (train.py) or drop a checkpoint "
            "into models/, and make sure --no-engine isn't hiding your only other opponent.[/red]"
        )
        return

    console.print(f"Players: {', '.join(player_label(p) for p in players)}")
    start_time = time.time()
    stats, head_to_head = run_tournament(players, vocab, device, args.style, args.games_per_pairing, args.max_plies,
                                         pairings=pairings, engine_depth=args.engine_depth)
    elapsed = time.time() - start_time

    print_results_table(stats)

    chart_path = os.path.join(PATHS.plots_dir, "benchmark_results.png")
    save_combined_chart(stats, chart_path)

    summary_path = os.path.join(PATHS.plots_dir, "benchmark_results.json")
    with open(summary_path, "w") as f:
        json.dump({
            "players": players,
            "style": args.style,
            "games_per_pairing": args.games_per_pairing,
            "max_plies": args.max_plies,
            "vs_engine": args.vs_engine,
            "engine_depth": args.engine_depth,
            "stats": stats,
            "head_to_head": [{"white": w, "black": b, "result": r, "reason": reason} for w, b, r, reason in head_to_head],
        }, f, indent=2)

    console.rule(f"[bold gold1]Done in {elapsed:.1f}s — see {chart_path}[/bold gold1]")


if __name__ == "__main__":
    main()
