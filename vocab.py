# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# A transformer (like this chess model) doesn't understand chess moves —
# it only understands numbers. This file builds a "dictionary" that gives
# every possible chess move its own number (a token id), the same way a
# word gets a number in a language model's vocabulary.
#
# We use the `tokenizers` library (the same one behind Hugging Face
# models) even though our "words" are simple move codes like "e2e4",
# because it gives us fast, reliable save/load and a consistent format.
# ─────────────────────────────────────────────────────────────────

import os
import chess
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

# These four tokens are not real moves — they are "control" words the
# model needs: PAD fills empty space, BOS marks "game starts here",
# EOS marks "game ends here", UNK is a safety net for anything unknown.
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def generate_all_uci_moves():
    """
    Builds every move string the model could ever need to say, e.g. "e2e4",
    "g1f3", "e7e8q" (a pawn promoting to queen).

    Think of a chess board as an 8x8 grid of drawers, numbered 0 to 63.
    For every pair of drawers (a "from" drawer and a "to" drawer), we ask:
    "could ANY piece (queen-like sliding, or a knight hop) ever legally
    travel between these two drawers?" If yes, that's a real move code.
    We also add the extra "which piece do I turn into" versions for pawns
    that reach the far end of the board (promotion).
    """
    moves = set()

    for from_square in chess.SQUARES:
        from_file, from_rank = chess.square_file(from_square), chess.square_rank(from_square)

        for to_square in chess.SQUARES:
            if to_square == from_square:
                continue
            to_file, to_rank = chess.square_file(to_square), chess.square_rank(to_square)
            file_gap = to_file - from_file
            rank_gap = to_rank - from_rank

            # A "queen-style" move: straight line or diagonal, any distance.
            is_straight_line = (file_gap == 0 or rank_gap == 0)
            is_diagonal = abs(file_gap) == abs(rank_gap)
            # A "knight-style" hop: the classic L-shape.
            is_knight_hop = {abs(file_gap), abs(rank_gap)} == {1, 2}

            if not (is_straight_line or is_diagonal or is_knight_hop):
                continue  # No piece can ever travel this way — skip it.

            base_move = chess.square_name(from_square) + chess.square_name(to_square)
            moves.add(base_move)

            # Pawn promotions only happen when a pawn lands on the very
            # last row (rank 8 for White, rank 1 for Black) and only move
            # one step forward or one step diagonally (a capture).
            reaches_last_row = to_rank in (0, 7)
            is_pawn_like_step = is_diagonal and abs(rank_gap) == 1
            is_pawn_like_push = file_gap == 0 and abs(rank_gap) == 1
            if reaches_last_row and (is_pawn_like_step or is_pawn_like_push):
                for promotion_piece in ("q", "r", "b", "n"):
                    moves.add(base_move + promotion_piece)

    return sorted(moves)


def build_tokenizer(save_path: str) -> Tokenizer:
    """Creates the move dictionary from scratch and saves it to disk."""
    all_moves = generate_all_uci_moves()
    # Every special token plus every possible move gets its own id number.
    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS + all_moves)}

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    # Moves in our training text are written space-separated ("e2e4 e7e5 ..."),
    # so splitting on whitespace is all the pre-processing we need.
    tokenizer.pre_tokenizer = Whitespace()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    return tokenizer


def load_or_build_tokenizer(save_path: str) -> Tokenizer:
    """Loads the move dictionary if it already exists, otherwise builds it once."""
    if os.path.exists(save_path):
        return Tokenizer.from_file(save_path)
    return build_tokenizer(save_path)


class MoveVocab:
    """
    A small, friendly wrapper around the tokenizer so the rest of the
    project never has to think about token ids directly — just moves in,
    moves out.
    """

    def __init__(self, vocab_file: str):
        self.tokenizer = load_or_build_tokenizer(vocab_file)
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        self.bos_id = self.tokenizer.token_to_id("<bos>")
        self.eos_id = self.tokenizer.token_to_id("<eos>")
        self.unk_id = self.tokenizer.token_to_id("<unk>")

    def __len__(self):
        return self.tokenizer.get_vocab_size()

    def encode(self, uci_moves):
        """Turns a list of moves like ["e2e4", "e7e5"] into a list of ids."""
        text = " ".join(uci_moves)
        return self.tokenizer.encode(text).ids

    def decode_id(self, token_id: int):
        """Turns a single id back into a move string, e.g. 512 -> 'e2e4'."""
        return self.tokenizer.id_to_token(token_id)

    def move_to_id(self, uci_move: str):
        token_id = self.tokenizer.token_to_id(uci_move)
        return token_id if token_id is not None else self.unk_id


if __name__ == "__main__":
    # Running this file directly lets you sanity-check the vocabulary size.
    from config import PATHS
    PATHS.make_folders()
    vocab = MoveVocab(PATHS.vocab_file)
    print(f"Move vocabulary built with {len(vocab)} tokens (moves + special tokens).")
    print("Example encode('e2e4 e7e5 g1f3'):", vocab.encode(["e2e4", "e7e5", "g1f3"]))
