# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# This is the web server behind index.html. It keeps track of every
# in-progress game in memory, and answers requests from the browser like
# "start a new game", "here's my move, what happens next", "what are you
# thinking about", and "give me a hint". It's the bridge between the
# neural network / engine and the chessboard you see in your browser.
#
# Each side of the board (White and Black) is independently set to
# either "human" (a real person clicking the board) or an AI (either the
# built-in practice engine, or one of your trained checkpoints) — which
# is what makes both "play against the AI" and "watch two AIs play each
# other" work through the exact same endpoints.
#
# Run it like this:
#   python app.py
# Then open http://127.0.0.1:5000 in your browser.
# ─────────────────────────────────────────────────────────────────

import glob
import json
import os
import signal
import threading
import time
import uuid

import chess
from flask import Flask, Response, jsonify, request, send_from_directory

from config import PATHS, get_device, get_play_style
from vocab import MoveVocab
from model import load_checkpoint
from ai_player import model_choose_move, model_move_distribution
from mcts import mcts_move_distribution
import engine
from records import GameRecorder
from benchmark import (
    discover_players as tournament_discover_players,
    run_tournament,
    stream_tournament,
    save_combined_chart,
    player_label as tournament_player_label,
    _score_percent as tournament_score_percent,
)

app = Flask(__name__, static_folder=None)
PATHS.make_folders()
DEVICE = get_device()
VOCAB = MoveVocab(PATHS.vocab_file)
RECORDER = GameRecorder()

# Every game currently being played lives here, keyed by a random id.
# This is simple in-memory storage — perfect for one person playing on
# their own computer. Restarting the server clears any unsaved games.
GAMES = {}

# Loaded neural network checkpoints are cached here so we don't have to
# re-read the file from disk on every single move.
LOADED_MODELS = {}

PIECE_NAMES = {
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}


class GameError(Exception):
    """A friendly, expected problem (bad game id, illegal move, missing checkpoint) — not a server bug."""
    pass


def get_model(model_name: str):
    """Loads (or reuses an already-loaded) neural network checkpoint by filename."""
    if model_name not in LOADED_MODELS:
        path = os.path.join(PATHS.models_dir, model_name)
        if not os.path.exists(path):
            raise GameError(f"Couldn't find a trained model called '{model_name}' in the models/ folder.")
        model = load_checkpoint(path, DEVICE)
        model.eval()
        LOADED_MODELS[model_name] = model
    return LOADED_MODELS[model_name]


def player_label(player_id: str) -> str:
    """Turns 'human' / 'engine' / 'chess_model_nano.pt' into something nice to show in the UI."""
    if player_id == "human":
        return "You"
    if player_id == "engine":
        return "Practice Engine"
    return player_id.replace(".pt", "").replace("chess_model_", "").replace("_", " ").title()


def get_game(game_id: str) -> dict:
    if game_id not in GAMES:
        raise GameError("That game no longer exists — start a new one.")
    return GAMES[game_id]


def describe_move(board_before: chess.Board, move: chess.Move, mover_id: str) -> dict:
    """Builds the little 'what just happened' summary the UI pops up for each move."""
    captured_piece = board_before.piece_at(move.to_square)
    board_after = board_before.copy()
    board_after.push(move)

    return {
        "mover": player_label(mover_id),
        "san": board_before.san(move),
        "uci": move.uci(),
        "captured_piece": PIECE_NAMES[captured_piece.piece_type] if captured_piece else None,
        "is_promotion": move.promotion is not None,
        "promoted_to": PIECE_NAMES[move.promotion] if move.promotion else None,
        "is_check": board_after.is_check(),
        "is_checkmate": board_after.is_checkmate(),
        "is_stalemate": board_after.is_stalemate(),
        "is_game_over": board_after.is_game_over(claim_draw=True),
        "result": board_after.result(claim_draw=True) if board_after.is_game_over(claim_draw=True) else None,
    }


def player_for_turn(game: dict, board: chess.Board) -> str:
    """Returns whichever player id ('human' / 'engine' / a checkpoint filename) owns the side to move."""
    return game["white_player"] if board.turn == chess.WHITE else game["black_player"]


def ranked_moves_for(player_id: str, board: chess.Board, style, top_n: int = 5):
    """Gets a best-first list of (move, 0..1 strength score) for whichever kind of player this is — used by both AI move-picking and the 'thinking arrows'."""
    if player_id == "engine":
        ranked = engine.rank_candidate_moves(board, depth=2, top_n=top_n)
        if not ranked:
            return []
        best_score = max(abs(score) for _move, score in ranked) or 1.0
        # Turn raw pawn-value scores into a friendly 0..1 "how strongly recommended" number.
        return [(move, max(0.05, min(1.0, (score + best_score) / (2 * best_score)))) for move, score in ranked]

    model = get_model(player_id)
    if getattr(style, "mcts_simulations", 0) > 0:
        # Show the arrows genuine search visit-shares, not just a one-shot policy guess.
        ranked = mcts_move_distribution(model, VOCAB, board, DEVICE, num_simulations=style.mcts_simulations)
    else:
        ranked = model_move_distribution(model, VOCAB, board, DEVICE)
    return ranked[:top_n]


def ai_pick_move(game: dict) -> chess.Move:
    """Chooses the current AI-controlled side's move."""
    board = game["board"]
    player_id = player_for_turn(game, board)
    if player_id == "human":
        raise GameError("It's a human player's turn — there's no AI move to make right now.")
    if player_id == "engine":
        return engine.choose_best_move(board, depth=2)

    model = get_model(player_id)
    style = get_play_style(game.get("play_style", "balanced"))
    return model_choose_move(model, VOCAB, board, DEVICE, play_style=style)


def game_state_payload(game_id: str, last_events=None) -> dict:
    """Packs up everything the browser needs to redraw the board and side panels."""
    game = GAMES[game_id]
    board = game["board"]
    captured_by_white = [PIECE_NAMES[p.piece_type] for p in game["captured_by_white"]]
    captured_by_black = [PIECE_NAMES[p.piece_type] for p in game["captured_by_black"]]
    mover_id = player_for_turn(game, board)

    return {
        "game_id": game_id,
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "white_player": game["white_player"],
        "black_player": game["black_player"],
        "to_move_is_human": mover_id == "human",
        "to_move_label": player_label(mover_id),
        "move_history_san": list(game["san_history"]),
        "captured_by_white": captured_by_white,
        "captured_by_black": captured_by_black,
        "is_game_over": board.is_game_over(claim_draw=True),
        "result": board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None,
        "last_events": last_events or [],
    }


def apply_move(game_id: str, move: chess.Move) -> dict:
    """Plays one move on the board and records everything that happened for the UI."""
    game = GAMES[game_id]
    board = game["board"]
    mover_id = player_for_turn(game, board)
    event = describe_move(board, move, mover_id)

    captured_piece = board.piece_at(move.to_square)
    if captured_piece:
        bucket = game["captured_by_white"] if board.turn == chess.BLACK else game["captured_by_black"]
        bucket.append(captured_piece)

    board.push(move)
    game["san_history"].append(event["san"])

    if board.is_game_over(claim_draw=True):
        RECORDER.save_game(
            board,
            white_name=player_label(game["white_player"]),
            black_name=player_label(game["black_player"]),
            game_id=game_id,
        )
    return event


@app.errorhandler(GameError)
def handle_game_error(err):
    return jsonify({"error": str(err)}), 400


@app.route("/")
def index():
    return send_from_directory(PATHS.static_dir, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    # Serves style.css, script.js, and anything else next to index.html.
    return send_from_directory(PATHS.static_dir, filename)


@app.route("/api/models")
def list_models():
    """Tells the browser what opponents (or 'human') are available to pick from for each side."""
    checkpoints = [os.path.basename(p) for p in glob.glob(os.path.join(PATHS.models_dir, "*.pt"))
                   if os.path.basename(p) != "game_cache.pt"]  # training data, not a player
    options = [
        {"id": "human", "label": "Human (you play this side)"},
        {"id": "engine", "label": "Practice Engine (always ready, no training needed)"},
    ]
    for checkpoint in sorted(checkpoints):
        options.append({"id": checkpoint, "label": f"Neural Network — {player_label(checkpoint)}"})
    return jsonify(options)


@app.route("/api/new_game", methods=["POST"])
def new_game():
    body = request.get_json(force=True)
    white_player = body.get("white_player", "human")
    black_player = body.get("black_player", "engine")
    play_style = body.get("play_style", "balanced")

    if white_player == "human" and black_player == "human":
        raise GameError("At least one side needs to be an AI — pick an opponent or watch two AIs play.")

    game_id = str(uuid.uuid4())
    GAMES[game_id] = {
        "board": chess.Board(),
        "white_player": white_player,
        "black_player": black_player,
        "play_style": play_style,
        "san_history": [],
        "captured_by_white": [],
        "captured_by_black": [],
    }
    return jsonify(game_state_payload(game_id))


@app.route("/api/move", methods=["POST"])
def make_move():
    """Applies a move for whichever side is set to 'human' — used only for human-made moves."""
    body = request.get_json(force=True)
    game = get_game(body["game_id"])
    board = game["board"]

    if board.is_game_over(claim_draw=True):
        raise GameError("That game is already over.")
    if player_for_turn(game, board) != "human":
        raise GameError("It's not a human player's turn right now.")

    try:
        move = chess.Move.from_uci(body["uci"])
    except ValueError:
        raise GameError("That move wasn't understood.")
    if move not in board.legal_moves:
        raise GameError("That move isn't legal right now.")

    event = apply_move(body["game_id"], move)
    return jsonify(game_state_payload(body["game_id"], [event]))


@app.route("/api/ai_move", methods=["POST"])
def ai_move():
    """
    Makes whichever AI is currently on the move actually play — used both
    for 'the AI replies to you' and for stepping through an AI-vs-AI game.
    """
    body = request.get_json(force=True)
    game_id = body["game_id"]
    game = get_game(game_id)
    board = game["board"]

    if board.is_game_over(claim_draw=True):
        raise GameError("That game is already over.")

    move = ai_pick_move(game)
    event = apply_move(game_id, move)
    return jsonify(game_state_payload(game_id, [event]))


@app.route("/api/model_thoughts", methods=["POST"])
def model_thoughts():
    """
    Returns the current side-to-move AI's top candidate moves — this is
    what powers the animated 'thinking' arrows on the board. Not available
    when it's a human's turn (humans don't have a policy distribution!).
    """
    body = request.get_json(force=True)
    game = get_game(body["game_id"])
    board = game["board"]
    player_id = player_for_turn(game, board)

    if player_id == "human":
        return jsonify([])

    style = get_play_style(game.get("play_style", "balanced"))
    ranked = ranked_moves_for(player_id, board, style, top_n=int(body.get("top_n", 3)))
    return jsonify([
        {
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
            "san": board.san(move),
            "confidence": round(score, 3),
        }
        for move, score in ranked
    ])


@app.route("/api/legal_moves")
def legal_moves():
    """Tells the browser every square a piece on `square` can legally move to — for click-to-highlight."""
    game = get_game(request.args.get("game_id"))
    board = game["board"]
    try:
        square = chess.parse_square(request.args.get("square", ""))
    except ValueError:
        raise GameError("Bad square name.")

    destinations = []
    for move in board.legal_moves:
        if move.from_square == square:
            destinations.append({
                "to": chess.square_name(move.to_square),
                "is_promotion": move.promotion is not None,
            })
    return jsonify(destinations)


@app.route("/api/hint", methods=["POST"])
def hint():
    """Returns the engine's top candidate moves for the 'Analyze position' teaching panel — always available, even on a human's turn."""
    body = request.get_json(force=True)
    game = get_game(body["game_id"])
    board = game["board"]
    ranked = engine.rank_candidate_moves(board, depth=2, top_n=3)
    suggestions = [{"san": board.san(move), "score": round(score, 2)} for move, score in ranked]
    return jsonify(suggestions)


@app.route("/api/resign", methods=["POST"])
def resign():
    body = request.get_json(force=True)
    game_id = body["game_id"]
    game = get_game(game_id)
    RECORDER.save_game(
        game["board"],
        white_name=player_label(game["white_player"]),
        black_name=player_label(game["black_player"]),
        game_id=game_id,
    )
    return jsonify({"saved": True})


@app.route("/api/history")
def history():
    """Lists your recently saved games — for a simple 'past games' browser in the UI."""
    return jsonify(RECORDER.list_recent(limit=20))


@app.route("/review")
def review_page():
    return send_from_directory(PATHS.static_dir, "review.html")


@app.route("/api/games/<game_id>")
def game_detail(game_id):
    """
    Replays one saved game move by move and returns a FEN snapshot (plus
    what happened) after every ply — everything the review page needs to
    let you step back and forth through the game without doing any chess
    logic in the browser.
    """
    record = next((g for g in RECORDER.load_all_games() if g["game_id"] == game_id), None)
    if record is None:
        raise GameError("That saved game could not be found.")

    board = chess.Board()
    steps = [{
        "ply": 0, "san": None, "fen": board.fen(),
        "captured_piece": None, "is_check": False, "is_checkmate": False,
    }]
    for uci in record["moves_uci"]:
        move = chess.Move.from_uci(uci)
        captured_piece = board.piece_at(move.to_square)
        san = board.san(move)
        board.push(move)
        steps.append({
            "ply": len(steps),
            "san": san,
            "fen": board.fen(),
            "captured_piece": PIECE_NAMES[captured_piece.piece_type] if captured_piece else None,
            "is_check": board.is_check(),
            "is_checkmate": board.is_checkmate(),
        })

    return jsonify({
        "game_id": game_id,
        "white": record["white"],
        "black": record["black"],
        "result": record["result"],
        "saved_at": record["saved_at"],
        "steps": steps,
    })


@app.route("/tournament")
def tournament_page():
    return send_from_directory(PATHS.static_dir, "tournament.html")


@app.route("/plots/<path:filename>")
def plot_files(filename):
    """Serves chart images out of plots/ so the tournament page can display them."""
    return send_from_directory(PATHS.plots_dir, filename)


@app.route("/api/tournament/players")
def tournament_players():
    """Lists every possible tournament entrant: the practice engine plus every trained checkpoint."""
    players = tournament_discover_players(include_engine=True)
    return jsonify([{"id": p, "label": tournament_player_label(p)} for p in players])


@app.route("/api/tournament/run", methods=["POST"])
def tournament_run():
    """
    Runs a REAL round-robin tournament between whichever players you picked
    — the exact same game-playing code as benchmark.py, just triggered from
    the browser instead of the terminal. This actually plays every game
    (nothing here is simulated or faked), so larger tournaments take a
    little while; watch the terminal running app.py for live progress.
    """
    body = request.get_json(force=True)
    players = body.get("players", [])
    if len(players) < 2:
        raise GameError("Pick at least 2 players to run a tournament.")

    games_per_pairing = max(1, int(body.get("games_per_pairing", 4)))
    max_plies = max(10, int(body.get("max_plies", 120)))
    style_name = body.get("style", "balanced")

    stats, head_to_head = run_tournament(players, VOCAB, DEVICE, style_name, games_per_pairing, max_plies)

    chart_path = os.path.join(PATHS.plots_dir, "benchmark_results.png")
    save_combined_chart(stats, chart_path)

    ranked = sorted(stats.items(), key=lambda item: tournament_score_percent(item[1]), reverse=True)
    return jsonify({
        "ranked": [
            {
                "id": player_id,
                "label": tournament_player_label(player_id),
                "games": s["games"], "wins": s["wins"], "draws": s["draws"], "losses": s["losses"],
                "score_percent": round(tournament_score_percent(s), 1),
            }
            for player_id, s in ranked
        ],
        "head_to_head": [
            {"white": w, "black": b, "result": r, "reason": reason}
            for w, b, r, reason in head_to_head
        ],
        # cache-bust the image URL so the browser doesn't show a stale chart from a previous run
        "chart_url": f"/plots/benchmark_results.png?t={int(time.time())}",
    })


@app.route("/api/tournament/stream")
def tournament_stream():
    """
    Same tournament, but streamed live as it happens using Server-Sent
    Events: one event per move, one when a game finishes, one whenever
    the scoreboard changes, and a final one with the finished chart.
    This is what powers the tournament page's live board and score ticker.
    Browsers' EventSource only supports GET, so settings arrive as query
    parameters instead of a JSON body.
    """
    players = [p for p in request.args.get("players", "").split(",") if p]
    if len(players) < 2:
        return jsonify({"error": "Pick at least 2 players to run a tournament."}), 400

    games_per_pairing = max(1, int(request.args.get("games_per_pairing", 4)))
    max_plies = max(10, int(request.args.get("max_plies", 120)))
    style_name = request.args.get("style", "balanced")

    def event_stream():
        final_stats = {}
        for event_type, data in stream_tournament(players, VOCAB, DEVICE, style_name, games_per_pairing, max_plies):
            if event_type == "tournament_end":
                final_stats = data["stats"]
            yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

        # The chart is saved AFTER the stream finishes gathering final_stats,
        # then sent as one last event so the page can display it.
        chart_path = os.path.join(PATHS.plots_dir, "benchmark_results.png")
        save_combined_chart(final_stats, chart_path)
        yield f"event: chart_ready\ndata: {json.dumps({'chart_url': f'/plots/benchmark_results.png?t={int(time.time())}'})}\n\n"

    return Response(event_stream(), mimetype="text/event-stream")


@app.route("/api/shutdown", methods=["POST"])
def shutdown():
    """
    Stops the server — the same as pressing Ctrl+C in the terminal it's
    running in. There's no reliable, version-proof way to stop a Flask
    dev server from *inside* the request that asked for it, so this
    replies first, then (a fraction of a second later, on a background
    thread) sends the process the same signal Ctrl+C would.
    """
    def _stop_soon():
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=_stop_soon, daemon=True).start()
    return jsonify({"shutting_down": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
