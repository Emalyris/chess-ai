# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Both the terminal game (play.py) and the web app (app.py) need to ask
# "given this position, what move does the neural network want to play?"
# — and the web app also wants to ask "what moves is it CONSIDERING?" so
# it can draw little animated arrows before the move lands. Rather than
# writing that logic twice, it lives here once and both files borrow it.
#
# It also holds the fix for a real bug: the network can only "remember"
# up to `block_size` moves at once (its context window). In a long game
# — especially AI-vs-AI games that ramble on for 100+ moves — the move
# history eventually grows past that window, and without trimming it,
# PyTorch crashes with "index out of range in self". We now always feed
# the network only its most recent `block_size` moves, the same way a
# person would just focus on the recent position rather than the entire
# move list if asked to remember too much at once.
# ─────────────────────────────────────────────────────────────────

import chess
import torch

from config import PLAY_CFG
from vocab import MoveVocab


def legal_move_ids(board: chess.Board, vocab: MoveVocab):
    """Maps every legal move right now to its vocabulary id."""
    return {vocab.move_to_id(move.uci()): move for move in board.legal_moves}


def _history_ids(vocab: MoveVocab, board: chess.Board, block_size: int):
    """
    Builds the token sequence the network sees, trimmed to the most recent
    `block_size` moves so it never overflows the model's context window.
    """
    full_history = [vocab.bos_id] + vocab.encode([m.uci() for m in board.move_stack])
    if len(full_history) > block_size:
        full_history = full_history[-block_size:]
    return full_history


def evaluate_position(model, vocab: MoveVocab, board: chess.Board, device: torch.device):
    """
    Runs the network ONCE on the current position and returns both halves
    of its opinion together:
      - a best-first list of (legal move, probability) — "what to play"
      - a single value estimate for whoever is about to move, from -1
        (losing) to +1 (winning) — "how good is this for me"
    Sharing one forward pass like this is what makes MCTS affordable —
    it needs both numbers at every position it looks at.
    """
    move_lookup = legal_move_ids(board, vocab)
    history_ids = _history_ids(vocab, board, model.cfg.block_size)
    input_ids = torch.tensor([history_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        policy_logits, value = model(input_ids)
    next_move_logits = policy_logits[0, -1]

    # Only the legal moves are allowed to "win" — everything else gets -infinity
    # so it can never be picked, no matter how confident the model is about it.
    masked_logits = torch.full_like(next_move_logits, float("-inf"))
    for token_id in move_lookup:
        masked_logits[token_id] = next_move_logits[token_id]

    probabilities = torch.softmax(masked_logits, dim=-1)
    ranked_ids = torch.argsort(probabilities, descending=True)[: len(move_lookup)]
    ranked = [(move_lookup[i.item()], probabilities[i].item()) for i in ranked_ids if i.item() in move_lookup]
    return ranked, value.item()


def model_move_distribution(model, vocab: MoveVocab, board: chess.Board, device: torch.device):
    """
    Asks the neural network how confident it is about every LEGAL move
    right now, and hands back a list of (move, probability) sorted
    best-first. Used for both actually picking a move and for showing
    "what the AI is thinking about" arrows on the board.
    """
    ranked, _value = evaluate_position(model, vocab, board, device)
    return ranked


def model_choose_move(model, vocab: MoveVocab, board: chess.Board, device: torch.device, play_style=None) -> chess.Move:
    """
    Picks the neural network's actual move. `play_style` controls its
    "personality" (see config.PLAY_STYLE_PRESETS):
      - low temperature/top_k plays it safe and sticks to its favorite
      - higher values make it more willing to gamble on a riskier-looking option
      - a positive `mcts_simulations` switches it to genuine look-ahead
        search instead of a one-shot guess (see mcts.py)
    """
    style = play_style or PLAY_CFG

    if getattr(style, "mcts_simulations", 0) > 0:
        from mcts import mcts_search  # imported here to avoid a circular import at startup
        move = mcts_search(model, vocab, board, device, num_simulations=style.mcts_simulations)
        if move is not None:
            return move
        # Fall through to the plain policy if MCTS somehow found nothing (shouldn't happen).

    ranked = model_move_distribution(model, vocab, board, device)
    k = min(style.top_k, len(ranked))
    top_moves = ranked[:k]
    # Re-weight just the shortlist by temperature, then roll the dice among them.
    scores = torch.tensor([prob for _move, prob in top_moves])
    reweighted = torch.softmax(torch.log(scores + 1e-9) / max(style.temperature, 1e-6), dim=-1)
    chosen_index = torch.multinomial(reweighted, 1).item()
    return top_moves[chosen_index][0]
