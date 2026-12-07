# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# A brand-new neural network starts out knowing NOTHING — it hasn't been
# trained on any games yet, so its moves would be random. This file is a
# small, classic, rule-based chess engine (no learning involved, just
# straightforward math) that plays a *reasonable* game right out of the
# box. It's used two ways:
#   1) As the opponent when no trained model checkpoint exists yet, so
#      the app is fun to use on day one.
#   2) As a "coach" — it scores positions so we can tell you in plain
#      English whether a move was good, a blunder, or won material.
#      This powers the "teach / review" features.
# ─────────────────────────────────────────────────────────────────

import chess

# How much each piece is "worth" in points — classic chess wisdom.
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # the king's safety matters, but it has no "trade" value
}


def evaluate_board(board: chess.Board) -> float:
    """
    Gives a position a score in "pawns" from White's point of view.
    Positive = good for White, negative = good for Black, 0 = balanced.
    This adds up material (who has more/stronger pieces) plus a small
    bonus for pieces that control the center and for having more legal
    moves available (being "active" is usually good).
    """
    if board.is_checkmate():
        # The side to move has been checkmated — the WORST possible score for them.
        return -9999 if board.turn == chess.WHITE else 9999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    score = 0.0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES[piece.piece_type]
        # A small nudge for controlling the center 4 squares — classic opening advice.
        center_bonus = 10 if chess.square_file(square) in (3, 4) and chess.square_rank(square) in (3, 4) else 0
        piece_score = value + center_bonus
        score += piece_score if piece.color == chess.WHITE else -piece_score

    # Mobility: having more safe moves available is generally a good sign.
    mobility = board.legal_moves.count()
    score += mobility if board.turn == chess.WHITE else -mobility

    return score / 100.0  # convert "points" into friendlier "pawns" units


MATE_SCORE = 1000.0  # bigger than any material count, in "pawns"


def _ordered_moves(board: chess.Board):
    """
    Tries captures first (biggest victim first), then the other moves.
    Good moves found early let alpha-beta skip far more branches, so the
    same search finishes several times faster.
    """
    def priority(move):
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            return 10 + (PIECE_VALUES[victim.piece_type] // 100 if victim else 1)
        return 1 if move.promotion else 0
    return sorted(board.legal_moves, key=priority, reverse=True)


def _negamax(board: chess.Board, depth: int, alpha: float, beta: float) -> float:
    """
    Looks `depth` moves ahead and assumes both players always play their
    best move, to get a much smarter score than just looking at the
    current position. "Alpha-beta pruning" is a shortcut that skips
    branches that can't possibly change the answer, so it stays fast.

    Checkmate scores include how much depth was LEFT when the mate was
    found. A mate found sooner has more depth left, so it scores higher:
    the engine (and every model it teaches) now prefers the FASTEST mate,
    and the slowest way to get mated when it is losing.
    """
    if board.is_checkmate():
        return -(MATE_SCORE + depth)
    if depth == 0 or board.is_game_over():
        sign = 1 if board.turn == chess.WHITE else -1
        return sign * evaluate_board(board)

    best_score = float("-inf")
    for move in _ordered_moves(board):
        board.push(move)
        score = -_negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break  # the opponent already has a better option elsewhere — stop looking here
    return best_score


def is_mate_score(score: float) -> bool:
    """True when a search score means 'forced checkmate' rather than a material count."""
    return abs(score) >= MATE_SCORE


def choose_best_move(board: chess.Board, depth: int = 2) -> chess.Move:
    """Picks the engine's best move by trying every legal move `depth` steps deep."""
    best_move, _score = choose_best_move_with_score(board, depth)
    return best_move


def choose_best_move_with_score(board: chess.Board, depth: int = 2):
    """Same as choose_best_move, but also returns the score (used for teaching)."""
    best_move, best_score, alpha = None, float("-inf"), float("-inf")
    for move in _ordered_moves(board):
        board.push(move)
        score = -_negamax(board, depth - 1, float("-inf"), -alpha)
        board.pop()
        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, score)
    return best_move, best_score


def rank_candidate_moves(board: chess.Board, depth: int = 2, top_n: int = 5):
    """
    Scores every legal move and returns the best `top_n`, best first.
    This is what powers the "Analyze position" / teaching panel — showing
    a few good options instead of just the single best one.
    """
    scored_moves = []
    for move in _ordered_moves(board):
        board.push(move)
        score = -_negamax(board, depth - 1, float("-inf"), float("inf"))
        board.pop()
        scored_moves.append((move, score))
    scored_moves.sort(key=lambda pair: pair[1], reverse=True)
    return scored_moves[:top_n]


def describe_move_quality(score_before: float, score_after: float, mover_was_white: bool) -> str:
    """
    Turns two raw evaluation numbers into a plain-English verdict, the
    same way a human coach would talk. This is used right after a move
    is played to give the little pop-up review message.
    """
    # Flip the sign so "swing" is always from the mover's own point of view.
    sign = 1 if mover_was_white else -1
    swing = (score_after - score_before) * sign

    if swing <= -3:
        return "Blunder — that move loses significant material or the game."
    if swing <= -1:
        return "Inaccuracy — there was a stronger move available."
    if swing >= 3:
        return "Excellent move — that gains a big advantage!"
    if swing >= 1:
        return "Good move — that improves the position."
    return "Solid, balanced move."


if __name__ == "__main__":
    # Quick sanity check: play the engine against itself for a few moves.
    demo_board = chess.Board()
    for _ in range(4):
        chosen = choose_best_move(demo_board, depth=2)
        print(demo_board.san(chosen))
        demo_board.push(chosen)
    print(demo_board)
