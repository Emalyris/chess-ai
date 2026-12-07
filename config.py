# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# This is the "settings panel" for the whole chess AI project.
# Every other file (model.py, train.py, play.py, app.py) reads its
# numbers and folder paths from here instead of hard-coding them.
# If you want a bigger brain, a longer memory of past moves, or a
# different folder for saved games, this is the ONE place to change it.
# ─────────────────────────────────────────────────────────────────

import os
import torch
from dataclasses import dataclass, field

# The main project folder (where this file lives). Everything else
# is described relative to this so the project works no matter where
# you put it on your computer.
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Paths:
    """Every folder the project reads from or writes to, in one place."""
    root: str = ROOT_DIR
    models_dir: str = os.path.join(ROOT_DIR, "models")          # trained brain checkpoints (.pt files)
    pgn_dir: str = os.path.join(ROOT_DIR, "data", "pgn")        # drop downloaded .pgn game files here to train on them
    games_dir: str = os.path.join(ROOT_DIR, "data", "games")    # games YOU play get auto-saved here
    plots_dir: str = os.path.join(ROOT_DIR, "plots")            # loss graphs from training land here
    vocab_file: str = os.path.join(ROOT_DIR, "models", "move_vocab.json")  # the move "dictionary" (tokenizer)
    static_dir: str = os.path.join(ROOT_DIR, "static")          # the web page files

    def make_folders(self):
        # Make sure every folder above actually exists on disk.
        # Like double-checking every drawer is built before you try to use it.
        for folder in [self.models_dir, self.pgn_dir, self.games_dir, self.plots_dir]:
            os.makedirs(folder, exist_ok=True)


@dataclass
class ModelConfig:
    """
    The 'brain size' of the chess model.
    This is a GPT-style transformer: the same family of architecture behind
    modern language models, except instead of predicting the next WORD in a
    sentence, it predicts the next MOVE in a chess game.

    Defaults below are a genuinely small model on purpose — it trains fast
    on a normal laptop CPU so you can see it working today. Once you have
    a real GPU and real game data, raise n_layer / n_head / n_embd for a
    stronger player (see README "Making it stronger" section).
    """
    vocab_size: int = 1972          # every possible UCI move + 4 special tokens (auto-verified against vocab.py at startup)
    block_size: int = 160           # how many past moves (tokens) the model can "remember" at once
    n_layer: int = 6                # how many transformer blocks stacked on top of each other (depth)
    n_head: int = 8                 # how many attention "spotlights" look at the board history at once
    n_embd: int = 256               # how wide each move's internal representation is (capacity)
    dropout: float = 0.1            # randomly ignores some connections during training so it doesn't memorize games by heart
    bos_id: int = 1                 # "beginning of game" token id
    eos_id: int = 2                 # "end of game" token id
    pad_id: int = 0                 # "empty seat" token id used for padding short games


@dataclass
class TrainConfig:
    """Knobs for the training run itself."""
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 5
    value_loss_weight: float = 0.5   # how much the "who's winning" guess matters vs picking the right move
    grad_clip: float = 1.0           # stops any single bad batch from throwing training off a cliff
    log_every: int = 20              # print a progress update every N training steps


@dataclass
class PlayConfig:
    """Knobs used only when the model is actually playing a move."""
    temperature: float = 0.6         # 0 = always the model's #1 choice, higher = more varied/creative play
    top_k: int = 8                   # only consider the model's K most-likely legal moves when sampling
    mcts_simulations: int = 0        # reserved for future upgrade (see README) — 0 means "off" for now
    min_think_seconds: float = 0.6   # smallest "thinking" pause before the AI plays, purely for feel
    max_think_seconds: float = 1.8   # largest "thinking" pause — the AI already knows its move instantly,
                                      # this just stops it from feeling like a robot slapping pieces down
    take_mate_in_one: bool = True    # if any move checkmates right now, play it — never miss a quick win
    guard_depth: int = 0             # >0: a short engine look-ahead throws out moves that blunder (see ai_player.py)
    guard_margin: float = 1.0        # a move is a "blunder" if it scores this many pawns worse than the best move


# ── Model presets ───────────────────────────────────────────────
# Different "brain sizes" you can train, so you end up with several
# genuinely different checkpoints — handy for the web app's "AI vs AI"
# mode, where you get to watch two of your own trained models face off.
# Bigger presets think more deeply but take longer to train and to run.
MODEL_PRESETS = {
    "nano": ModelConfig(block_size=96, n_layer=3, n_head=4, n_embd=128),
    "balanced": ModelConfig(),  # the defaults above — a good all-round starting point
    "strong": ModelConfig(block_size=220, n_layer=10, n_head=12, n_embd=384),
}

# ── Play-style presets ──────────────────────────────────────────
# A lightweight way to give a trained model a different "personality"
# at PLAY time, no retraining needed — how sure of itself vs. how
# willing to gamble on a riskier-looking move it is.
PLAY_STYLE_PRESETS = {
    "solid": PlayConfig(temperature=0.25, top_k=3),      # plays it safe, sticks to its top pick almost always
    "balanced": PlayConfig(temperature=0.6, top_k=8),    # a healthy mix of confident and exploratory
    "creative": PlayConfig(temperature=1.1, top_k=25),   # far more willing to try an unusual-looking move
    "deep_think": PlayConfig(temperature=0.6, top_k=8, mcts_simulations=48),  # actually looks ahead before playing (see mcts.py) — slower, but reasons more like a real opponent
    "guarded": PlayConfig(temperature=0.3, top_k=8, guard_depth=2, guard_margin=0.8),  # the model's taste, but a short engine check vetoes blunders and always takes the fastest mate
}


def get_model_preset(name: str) -> ModelConfig:
    """Looks up a named model size preset, falling back to 'balanced' if the name is unknown."""
    return MODEL_PRESETS.get(name, MODEL_PRESETS["balanced"])


def get_play_style(name: str) -> PlayConfig:
    """Looks up a named play-style preset, falling back to 'balanced' if the name is unknown."""
    return PLAY_STYLE_PRESETS.get(name, PLAY_STYLE_PRESETS["balanced"])


def get_device() -> torch.device:
    """
    Picks the best available hardware automatically:
    NVIDIA GPU > Apple Silicon GPU > plain CPU.
    Note: an early-2014 Intel MacBook Air has none of the fast options,
    so it will correctly fall back to CPU — see the README for what
    that means for training speed.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


PATHS = Paths()
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainConfig()
PLAY_CFG = PlayConfig()
