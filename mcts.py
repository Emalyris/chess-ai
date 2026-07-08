# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Implements Monte-Carlo Tree Search (MCTS) — the same core idea behind
# DeepMind's AlphaZero. Instead of trusting the network's very first
# guess, MCTS spends a small "thinking budget" mentally trying out a
# handful of promising lines a few moves deep, using the network's own
# policy to decide what's worth exploring and its value head to judge
# how each line turns out, then plays whichever first move held up best
# across all that exploration — much like a person quietly running
# through a few candidate lines before committing to one.
#
# A note on strength: this search is only as good as the network
# guiding it. Right now, the value head is trained on real game
# outcomes (see dataset.py / train.py), so MCTS has a genuine signal to
# search with — but a small, lightly-trained model will still "see"
# only shallow, rough evaluations. More training data and a bigger
# --preset (config.py) both make this search meaningfully stronger.
# ─────────────────────────────────────────────────────────────────

import math

import chess

from ai_player import evaluate_position


class MCTSNode:
    """One position in the search tree. Tracks how promising it's looked so far."""

    __slots__ = ("prior", "visit_count", "value_sum", "children")

    def __init__(self, prior: float):
        self.prior = prior          # how confident the network's policy was in the move leading here
        self.visit_count = 0        # how many simulations have passed through this node
        self.value_sum = 0.0        # running total of backed-up values, for averaging
        self.children = {}          # move -> MCTSNode

    def q_value(self) -> float:
        """The average outcome seen so far through this node — 'how has this line been going'."""
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def _puct_score(parent_visits: int, child: MCTSNode, c_puct: float) -> float:
    """
    The classic AlphaZero move-selection formula: mostly follow whichever
    move has scored well so far (q_value), but keep giving quieter,
    high-prior moves a chance to prove themselves too (the exploration
    term), especially early on when a node hasn't been tried much.
    """
    exploration = c_puct * child.prior * math.sqrt(parent_visits) / (1 + child.visit_count)
    return child.q_value() + exploration


def _select_child(node: MCTSNode, c_puct: float):
    return max(node.children.items(), key=lambda item: _puct_score(node.visit_count, item[1], c_puct))


def _expand(node: MCTSNode, board: chess.Board, model, vocab, device) -> float:
    """
    Asks the network for this position's move priors and value, and gives
    every legal move its own (not-yet-explored) child node. Returns the
    value to back up the tree — from the perspective of whoever is about
    to move in `board`.
    """
    if board.is_game_over(claim_draw=True):
        # Checkmate is the worst possible outcome for whoever is stuck to move here;
        # anything else (stalemate, insufficient material, etc.) is a plain draw.
        return -1.0 if board.is_checkmate() else 0.0

    ranked, value = evaluate_position(model, vocab, board, device)
    for move, prob in ranked:
        node.children[move] = MCTSNode(prior=prob)
    return value


def _run_simulations(root: MCTSNode, root_board: chess.Board, model, vocab, device, num_simulations: int, c_puct: float):
    """Grows the tree by `num_simulations` simulated look-aheads, mutating `root` in place."""
    for _ in range(num_simulations):
        board = root_board.copy()
        node = root
        path = [node]

        # 1) SELECT — walk down the existing tree toward the most promising, still-worth-trying move.
        while node.children:
            move, child = _select_child(node, c_puct)
            board.push(move)
            path.append(child)
            node = child

        # 2) EXPAND + EVALUATE — ask the network about the new leaf position we just reached.
        value = _expand(node, board, model, vocab, device)

        # 3) BACKPROPAGATE — carry that evaluation back up the path, flipping sign each
        #    ply since a good result for one side is exactly as bad for the other.
        for ancestor in reversed(path):
            ancestor.visit_count += 1
            ancestor.value_sum += value
            value = -value


def mcts_search(model, vocab, root_board: chess.Board, device, num_simulations: int = 50, c_puct: float = 1.5):
    """Runs the search and returns the single best move (the most-visited one)."""
    root = MCTSNode(prior=1.0)
    _expand(root, root_board, model, vocab, device)
    if not root.children:
        return None  # no legal moves — the game is already over

    _run_simulations(root, root_board, model, vocab, device, num_simulations, c_puct)
    return max(root.children.items(), key=lambda item: item[1].visit_count)[0]


def mcts_move_distribution(model, vocab, root_board: chess.Board, device, num_simulations: int = 50, c_puct: float = 1.5):
    """
    Same search, but returns a best-first (move, visit-share) list instead
    of a single move — used to draw "thinking" arrows that reflect what
    was actually searched, rather than a one-shot policy guess.
    """
    root = MCTSNode(prior=1.0)
    _expand(root, root_board, model, vocab, device)
    if not root.children:
        return []

    _run_simulations(root, root_board, model, vocab, device, num_simulations, c_puct)
    total_visits = sum(child.visit_count for child in root.children.values()) or 1
    ranked = sorted(root.children.items(), key=lambda item: item[1].visit_count, reverse=True)
    return [(move, child.visit_count / total_visits) for move, child in ranked]
