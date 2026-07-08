# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# This lets you play a full game of chess against the AI right in your
# terminal, with a nice colored board (thanks to the `rich` library),
# move hints, capture/check/checkmate announcements, and automatic
# game-saving when you're done.
#
# Run it like this:
#   python play.py                     (play as White against the AI)
#   python play.py --color black       (play as Black)
#   python play.py --model models/chess_model_balanced.pt
#
# While it's your turn, you can type:
#   e2e4          - make a move in UCI notation (from-square + to-square)
#   Nf3           - or plain algebraic notation, whichever you prefer
#   hint          - ask the AI/engine for its top move suggestions
#   resign        - give up the game early
# ─────────────────────────────────────────────────────────────────

import argparse
import os
import random
import time

import chess
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from config import PATHS, PLAY_CFG, get_device
from vocab import MoveVocab
from model import load_checkpoint
from ai_player import model_choose_move
import engine
from records import GameRecorder

console = Console()
PIECE_NAMES = {
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Play chess against the AI in your terminal.")
    parser.add_argument("--color", choices=["white", "black"], default="white", help="Which side you play.")
    parser.add_argument("--model", type=str, default=None, help="Path to a trained checkpoint (leave blank to use the built-in engine).")
    parser.add_argument("--depth", type=int, default=2, help="How deep the fallback engine thinks ahead (higher = smarter but slower).")
    return parser.parse_args()


def render_board(board: chess.Board, flipped: bool):
    """Draws the board as a colorful panel in the terminal."""
    board_text = board.unicode(borders=True, invert_color=True, empty_square=".")
    if flipped:
        # python-chess doesn't flip for us, so if you're playing Black we
        # just tell you plainly — the ranks/files labels still line up.
        pass
    return Panel(board_text, title="Current Position", border_style="gold1")


def announce_move_effects(board_before: chess.Board, move: chess.Move, mover_label: str):
    """Prints a little pop-up-style message for captures, promotions, checks, and checkmate."""
    captured_piece = board_before.piece_at(move.to_square)
    is_promotion = move.promotion is not None

    board_after = board_before.copy()
    board_after.push(move)

    if captured_piece:
        console.print(Panel(
            f"[bold]{mover_label}[/bold] captured a {PIECE_NAMES[captured_piece.piece_type]}!",
            border_style="red", expand=False,
        ))
    if is_promotion:
        console.print(Panel(
            f"[bold]{mover_label}[/bold] promoted a pawn to a {PIECE_NAMES[move.promotion]}!",
            border_style="magenta", expand=False,
        ))
    if board_after.is_checkmate():
        console.print(Panel("[bold red]Checkmate![/bold red]", expand=False))
    elif board_after.is_check():
        console.print(Panel("[bold yellow]Check![/bold yellow]", expand=False))


def ask_for_promotion_piece() -> str:
    choice = Prompt.ask("Pawn is promoting — choose a piece", choices=["q", "r", "b", "n"], default="q")
    return choice


def parse_user_move(board: chess.Board, raw_text: str):
    """Accepts either UCI ('e2e4') or normal algebraic ('Nf3') notation."""
    raw_text = raw_text.strip()
    try:
        move = chess.Move.from_uci(raw_text)
        if move in board.legal_moves:
            return move
    except ValueError:
        pass
    try:
        move = board.parse_san(raw_text)
        if move in board.legal_moves:
            return move
    except ValueError:
        pass

    # Handle the case where a pawn move is legal except it's missing the
    # promotion piece (typing "e7e8" instead of "e7e8q").
    if len(raw_text) == 4:
        for promo in ("q", "r", "b", "n"):
            try:
                move = chess.Move.from_uci(raw_text + promo)
                if move in board.legal_moves:
                    chosen = ask_for_promotion_piece()
                    return chess.Move.from_uci(raw_text + chosen)
            except ValueError:
                continue
    return None


def show_hint(board: chess.Board):
    """Shows the top few engine-recommended moves — the 'teach me' feature."""
    ranked = engine.rank_candidate_moves(board, depth=2, top_n=3)
    table = Table(title="Top move suggestions")
    table.add_column("Move")
    table.add_column("Engine score (pawns)")
    for move, score in ranked:
        table.add_row(board.san(move), f"{score:+.2f}")
    console.print(table)


def main():
    args = parse_args()
    PATHS.make_folders()
    device = get_device()
    vocab = MoveVocab(PATHS.vocab_file)

    model = None
    if args.model and os.path.exists(args.model):
        console.print(f"[green]Loading trained model from {args.model}...[/green]")
        model = load_checkpoint(args.model, device)
        model.eval()
    else:
        console.print("[yellow]No trained model given — you'll be playing the built-in engine instead. "
                       "Run train.py first if you'd like to play the neural network.[/yellow]")

    board = chess.Board()
    human_is_white = args.color == "white"
    white_name = "You" if human_is_white else ("AI" if model else "Engine")
    black_name = "AI" if (model and not human_is_white) else ("You" if not human_is_white else "Engine")

    console.print(Panel(
        f"[bold gold1]\u265A  Chess Mind  \u265A[/bold gold1]\n"
        f"You are playing [bold]{'White' if human_is_white else 'Black'}[/bold] against "
        f"[bold]{'the neural network' if model else 'the practice engine'}[/bold].\n"
        f"[dim]Type a move like 'e2e4' or 'Nf3', or 'hint' / 'resign' any time.[/dim]",
        border_style="gold1", expand=False,
    ))
    console.print(render_board(board, flipped=not human_is_white))

    while not board.is_game_over(claim_draw=True):
        is_human_turn = (board.turn == chess.WHITE) == human_is_white

        if is_human_turn:
            raw = Prompt.ask("[bold cyan]Your move[/bold cyan] (or 'hint' / 'resign')")
            if raw.lower() == "resign":
                console.print("[bold red]You resigned.[/bold red]")
                break
            if raw.lower() == "hint":
                show_hint(board)
                continue
            move = parse_user_move(board, raw)
            if move is None:
                console.print("[red]That's not a legal move — try again (e.g. 'e2e4' or 'Nf3').[/red]")
                continue
            mover_label = "You"
        else:
            think_seconds = random.uniform(PLAY_CFG.min_think_seconds, PLAY_CFG.max_think_seconds)
            with console.status("[dim]AI is thinking...[/dim]", spinner="dots"):
                if model:
                    move = model_choose_move(model, vocab, board, device)
                else:
                    move = engine.choose_best_move(board, depth=args.depth)
                time.sleep(think_seconds)  # a small human-like pause — the AI already knows its move
            mover_label = "AI"

        board_before = board.copy()
        move_color = "cyan" if mover_label == "You" else "gold1"
        console.print(f"{mover_label} played [bold {move_color}]{board.san(move)}[/bold {move_color}]")
        announce_move_effects(board_before, move, mover_label)
        board.push(move)
        console.print(render_board(board, flipped=not human_is_white))

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
        outcome = "Draw" if result == "1/2-1/2" else ("White wins!" if result == "1-0" else "Black wins!")
        console.print(Panel(f"[bold gold1]\u265B  Game over — {outcome}  \u265B[/bold gold1]", expand=False))

    recorder = GameRecorder()
    saved_path = recorder.save_game(board, white_name, black_name)
    console.print(f"[green]\u2713 Game saved to {saved_path}[/green]")


if __name__ == "__main__":
    main()
