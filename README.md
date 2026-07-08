<div align="center">

# ♛ Chess Mind

**A transformer neural network that plays, teaches, and reviews chess — plus a terminal app, a browser app, and a full training pipeline.**

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![PyTorch](https://img.shields.io/badge/torch-2.2.2-ee4c2c)
![License](https://img.shields.io/badge/chess%20engine-python--chess%20(GPL--3.0)-lightgrey)
![Status](https://img.shields.io/badge/status-hobby%20project-brightgreen)

</div>

---

## Contents

- [What's actually in the box](#whats-actually-in-the-box)
- [Features](#features)
- [How it actually thinks](#how-it-actually-thinks-the-short-honest-version)
- [File-by-file guide](#file-by-file-guide)
- [Setup](#setup)
- [Playing right now](#playing-right-now-no-training-required)
- [Training the model](#training-the-model)
- [Model & play-style presets](#model--play-style-presets)
- [Benchmarking your models](#benchmarking-your-models)
- [Exporting your games to PGN](#exporting-your-games-to-pgn)
- [Fine-tuning a model against the practice engine](#fine-tuning-a-model-against-the-practice-engine)
- [Making it stronger](#making-it-stronger)
- [Training a heavy model on Google Colab](#training-a-heavy-model-on-google-colab-free-gpu)
- [Where your data lives](#where-your-data-lives)
- [Credits & licenses](#credits--licenses)
- [Push this project to GitHub](#push-this-project-to-github)

---

## ⚠️ Compatibility note (please read first)

This stack (PyTorch + Transformers) is heavy software. If you're on an
early-2014 MacBook Air (or any machine without a dedicated GPU), everything
here will still *run* — `play.py` and `app.py` are fast even on an old
CPU — but *training* a genuinely strong model on thousands of games will
be slow. For real training runs, use a free GPU notebook like
[Google Colab](https://colab.research.google.com/) instead of your laptop,
then copy the resulting checkpoint from `models/` back down. Use Python
3.10 or 3.11 (not 3.12+) for the smoothest install.

---

## What's actually in the box

Be honest with yourself about one thing before you start: a neural network
knows *nothing* the moment it's created. It has to learn from games, the
same way a person does. This project ships with:

- A **complete, tested, working pipeline** — vocabulary, model, training
  loop, both front-ends — all wired together and verified to run end to end.
- Two **tiny demo checkpoints** (`chess_model_nano.pt`, `chess_model_balanced.pt`),
  each trained on just 5 famous short games, so you can see the whole
  system working today — including two of your own models playing each
  other. They will play those 5 games' opening moves confidently and then
  get confused — they're *proof the pipeline works*, not strong opponents.
- A **built-in fallback engine** (`engine.py`) — classic, rule-based, no
  learning involved — that plays a genuinely reasonable game immediately,
  so the app is fun to use on day one while your neural network is still
  learning.

To get a model that actually plays *well*, feed it real games — see
[Making it stronger](#making-it-stronger). That's not a limitation of this
code, it's just how machine learning works: the model is only ever as good
as what it's shown.

---

## Features

- 🧠 A GPT-style transformer that reads a game's moves so far and predicts
  the next move (policy) and who's winning (value)
- ♟️ Full legal chess rules (castling, en passant, promotion, checkmate,
  stalemate, draws) via the battle-tested `python-chess` library
- 🖥️ A terminal game (`play.py`) with a colored board, a "thinking" spinner,
  move hints, and capture/check/checkmate announcements
- 🌐 A browser app (`app.py` + `static/`) with a hand-styled wooden board,
  click-to-move with legal-move highlighting, a promotion picker, and an
  "Analyze Position" panel that explains the engine's top move choices
- 🤖 **AI vs AI mode** — set *both* sides to a trained checkpoint (or the
  practice engine) and watch two of your own models play each other
- ➰ **Animated "thinking" arrows** — toggle "Show AI thinking" to watch
  glowing arrows show you the AI's top candidate moves before it plays,
  colored by side (brass/gold for White, teal for Black) so you can
  always tell whose idea an arrow belongs to, fading in and pulsing on
  its favorite
- 📖 **Review page** — step back and forth (or auto-play) through any
  saved game, move by move, with the board and move list in sync
- ⏱️ A short, human-like "thinking" pause before every AI move — it
  already knows its answer instantly, but an instant reply feels robotic,
  not like an opponent
- 🎨 Animated pop-ups for captures, promotions, checks, and checkmate
- 🎭 **Play-style presets** (Solid / Balanced / Creative) that change how
  cautious or adventurous an AI plays, with no retraining needed
- 💾 Every game you play is automatically saved (`records.py`) so you can
  review it later or feed it back into training
- 📈 Training progress shown live in the terminal (`rich`) with a loss
  graph saved as a PNG at the end (`matplotlib`)

---

## How it actually thinks (the short, honest version)

A chess position isn't fed to the model as a picture of a board. Instead,
the model reads the **list of moves played so far**, written like a
sentence: `e2e4 e7e5 g1f3 ...`. This is exactly how language models read
text — except our "words" are chess moves instead of English words. That's
why this project uses `transformers`, `tokenizers`, and `accelerate`: the
same tools used to build language models, repurposed for a much smaller,
closed vocabulary of ~1,972 possible chess moves instead of a huge
vocabulary of English words.

Given that list of moves, the model outputs two things:
1. **Policy** — a probability for every possible next move (we only ever
   let it pick moves that are *actually legal* right now — see `ai_player.py`)
2. **Value** — a single number from -1 to +1 guessing who's winning

This "policy + value" idea is the same one behind DeepMind's AlphaZero,
just with a simpler transformer reading move sequences instead of a
convolutional network reading board images. The same policy output also
powers the animated "thinking" arrows — they're a direct visualization of
the model's own probabilities, not a separate guess.

---

## File-by-file guide

| File | What it does |
|---|---|
| `config.py` | Every setting in the project — model size, file paths, training knobs, and the model/play-style presets |
| `vocab.py` | Builds the fixed "dictionary" that turns chess moves into numbers the model can read |
| `model.py` | The neural network itself — the transformer with its policy and value heads |
| `dataset.py` | Turns `.pgn` game files (and your saved games) into training examples |
| `engine.py` | A simple rule-based chess engine — the fallback opponent and the "teach me" coach |
| `ai_player.py` | Shared logic `play.py` and `app.py` use to ask the neural network for a move, or to rank its top candidates |
| `records.py` | Saves finished games to disk and reads them back (for review or more training) |
| `train.py` | The training script — run this to teach a model preset from real games |
| `benchmark.py` | Standalone tournament tool — pits all your checkpoints (and the engine) against each other and saves a combined results chart |
| `pgn_export.py` | Standalone tool — turns every saved game into standard PGN files for use outside this project |
| `finetune.py` | Standalone tool — fine-tunes an existing checkpoint using the practice engine as a live teacher |
| `Train_On_Colab.ipynb` | Notebook to train a heavier model on Google Colab's free GPU, then download the checkpoint |
| `mcts.py` | Optional look-ahead search (Monte-Carlo Tree Search) guided by the model's own policy and value — used by the "Deep Think" style |
| `play.py` | Play a full game against the AI right in your terminal |
| `app.py` | The Flask web server behind the browser app — also runs AI-vs-AI games, the tournament page (including live streaming), the review page, and the "thinking" endpoint |
| `static/index.html` | The main play page structure |
| `static/tournament.html` | The tournament page — pick players, watch real games happen live |
| `static/review.html` | The review page — step through any saved game move by move |
| `static/style.css` | The look for all three pages (colors, fonts, board styling, arrows, pop-ups) |
| `static/script.js` | Behavior for the play page (clicking, moves, arrows, auto-play, pop-ups) |
| `static/tournament.js` | Behavior for the tournament page (live board, move ticker, live scoreboard via Server-Sent Events) |
| `static/review.js` | Behavior for the review page (loading games, stepping through moves) |
| `data/pgn/` | Drop `.pgn` game files here to train on them (a small sample is included) |
| `data/games/` | Your own played games get auto-saved here |
| `data/pgn_exported/` | Where `pgn_export.py` writes its output |
| `models/` | Trained checkpoints live here |
| `plots/` | Training loss graphs and benchmark charts land here |

> A quick note on file sizes: a couple of files here (`app.py`, `train.py`,
> `script.js`, `style.css`) run a bit longer than a "keep every file tiny"
> rule would normally allow, because splitting a Flask API or a styled web
> page into many small pieces tends to make it *harder* to follow, not
> easier. Everything is still organized by single responsibility — one
> file, one job — and heavily commented section by section.

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 2. Install everything
pip install -r requirements.txt
```

---

## Playing right now (no training required)

**In your terminal:**
```bash
python play.py                        # play White against the built-in engine
python play.py --color black          # play Black instead
python play.py --model models/chess_model_balanced.pt   # play a (tiny demo) neural network instead
```
While it's your turn, type a move like `e2e4` or `Nf3`, type `hint` for
move suggestions, or `resign` to give up.

**In your browser:**
```bash
python app.py
```
Then open **http://127.0.0.1:5000**:

1. Pick who plays **White** and who plays **Black** — each can be
   **Human**, the **Practice Engine**, or any trained checkpoint. Set
   *both* to an AI to watch them play each other.
2. Pick an **AI style** (Solid / Balanced / Creative) — this applies to
   whichever side(s) are AI-controlled.
3. Leave **"Show AI thinking"** checked to see glowing arrows for the
   AI's top candidate moves before it plays.
4. Click **New Game**. If you're playing a side yourself, click a piece
   to see its legal moves highlighted, then click a highlighted square
   to move there. Captures, checks, checkmate, and pawn promotion all
   pop up automatically.
5. In AI-vs-AI mode, use **Pause / Resume Auto-Play** to stop the game
   from advancing on its own, and **Play Next AI Move** to step through
   it one move at a time.
6. **Analyze Position** shows the engine's top move ideas any time it's
   your turn — a plain-English "which move is strongest and why" panel.
7. **Shut Down Server** stops the app cleanly from the browser — the
   same as pressing Ctrl+C in the terminal it's running in.

Open **http://127.0.0.1:5000/review** any time to step back and forth
through any saved game — pick one from the list, then use the buttons,
the slider, or "Auto-Play" to watch it unfold move by move.

---

## Training the model

```bash
python train.py --epochs 5
```
This reads every `.pgn` file in `data/pgn/` (a handful of famous short
games are included as a starter) plus any games you've saved by playing,
trains the model, prints live progress in your terminal, saves a
checkpoint to `models/chess_model_balanced.pt` after every epoch, and
saves a loss graph to `plots/training_loss_balanced.png`.

Useful flags:
```bash
python train.py --preset nano --epochs 5             # small & fast
python train.py --preset strong --epochs 20 --lr 0.0003   # bigger & slower
python train.py --resume models/chess_model_balanced.pt --epochs 5   # keep training an existing checkpoint
python train.py --out my_model.pt                     # choose your own checkpoint filename
```

---

## Model & play-style presets

Two independent ways to get different-feeling opponents, both defined in
`config.py`:

**Model presets** (`--preset` in `train.py`) — genuinely different brain
*sizes*, so you can train a few and then set them against each other in
AI-vs-AI mode:

| Preset | Layers | Heads | Width | Feel |
|---|---|---|---|---|
| `nano` | 3 | 4 | 128 | Fast to train, plays quickly, "sees" less |
| `balanced` | 6 | 8 | 256 | The default — a good all-round starting point |
| `strong` | 10 | 12 | 384 | Slower to train and to run, "sees" more |

**Play-style presets** (the "AI style" dropdown in the web app, or
`config.get_play_style()`) — a lightweight personality dial applied at
play time, no retraining needed:

| Style | Behavior |
|---|---|
| `solid` | Plays it safe, sticks to its favorite move almost always |
| `balanced` | A healthy mix of confident and exploratory |
| `creative` | Far more willing to gamble on an unusual-looking move |

Mix and match: a `strong`-preset model set to `creative` style plays very
differently from a `nano`-preset model set to `solid` style, even before
you've done any custom training.

---

## Benchmarking your models

Trained a new checkpoint and wondering if it's actually better than your
last one? Run:

```bash
python benchmark.py
```

This plays a small round-robin tournament between the practice engine and
every checkpoint in `models/`, tallies wins/draws/losses, prints a results
table in your terminal, and saves **one combined chart** —
`plots/benchmark_results.png` — with the overall score for each player
next to a win/draw/loss breakdown, so you can see at a glance whether your
newest model actually improved. A `plots/benchmark_results.json` is saved
alongside it with the full head-to-head details if you want to dig deeper.

Useful flags:
```bash
python benchmark.py --games-per-pairing 6 --max-plies 150   # more, longer games (slower, more reliable)
python benchmark.py --style deep_think                       # benchmark with MCTS turned on
python benchmark.py --no-engine                              # only compare your own trained models
```
Run it after every training session to build a little history of how your
models are progressing.

Prefer watching over reading a terminal? Open **http://127.0.0.1:5000/tournament**
while `app.py` is running: pick players with checkboxes, hit **Run
Tournament**, and watch it live — a real board updating move by move, a
scrolling move ticker, and a scoreboard that updates the instant each
game finishes, all streamed from the server as the games are actually
played (nothing simulated or pre-computed).

---

## Exporting your games to PGN

```bash
python pgn_export.py                # one combined file with every saved game
python pgn_export.py --split        # one .pgn file per game instead
python pgn_export.py --output-dir somewhere_else
```

Turns everything in `data/games/` into standard PGN, written to
`data/pgn_exported/` — open it in lichess.org's "import game" tool,
ChessBase, or any other chess software. This folder is intentionally kept
separate from `data/pgn/`: `train.py` already reads `data/games/` directly
when building its training set, so if these exports also landed in
`data/pgn/`, every game would be counted twice. Copy files across
manually if you ever want to deliberately weight certain games more.

---

## Fine-tuning a model against the practice engine

Already have a trained checkpoint and want it to play more like the
(much stronger) practice engine, without downloading any new game data?

```bash
python finetune.py --base-model models/chess_model_balanced.pt
```

Here's what actually happens: your model plays a batch of games against
itself, choosing its own moves as usual. At every position along the
way, before moving on, the practice engine is asked what it would have
played there instead — and that becomes the "correct" answer for that
exact position. The model is then fine-tuned to agree with the engine
at every one of those spots. Because the model visits positions it
would actually reach (including its own mistakes), the engine's
corrections land exactly where they're most useful — a well-known
technique called DAgger (Dataset Aggregation).

The result is saved as a new checkpoint (`<base name>_finetuned.pt` by
default) — your original file is never overwritten, so you can always
compare the two with `benchmark.py`.

Useful flags:
```bash
python finetune.py --base-model models/chess_model_balanced.pt --num-games 80 --engine-depth 3
python finetune.py --base-model models/chess_model_balanced.pt --out my_v2.pt --epochs 5
```
Raise `--engine-depth` for a stronger (but slower) teacher, and
`--num-games` for more (but slower to collect) teaching positions.

---

## Making it stronger

The included demo models only ever saw 5 games — of course they're not
strong yet. To build a genuinely good player:

1. **Get real training data.** Download a free games archive from the
   [Lichess open database](https://database.lichess.org/) (millions of
   real games, filterable by rating) and drop the `.pgn` file(s) into
   `data/pgn/`.
2. **Train longer, on a bigger preset.** Try `--preset strong` with more
   `--epochs`. Bigger models need a GPU (Colab is free) to train in a
   reasonable amount of time.
3. **Keep playing it and saving games.** Every game you finish gets saved
   automatically, and `train.py` automatically folds your saved games
   back into the next training run.
4. **Upgrade the fallback engine's search depth** in `engine.py` calls
   (`depth=2` → `depth=3` or `4`) for a smarter non-neural opponent, at
   the cost of it thinking a bit longer per move.
5. **(Advanced, not included)** For AlphaZero-level strength you'd add
   Monte-Carlo Tree Search on top of the policy/value outputs and train
   via self-play instead of only human games. `config.py` already has an
   `mcts_simulations` placeholder waiting for that upgrade if you want to
   build it — or turn on the `deep_think` style, which already does this.

---

## Training a heavy model on Google Colab (free GPU)

Don't have a GPU on your own machine? `Train_On_Colab.ipynb` trains a
bigger, stronger model (the `strong` preset) using Colab's free GPU,
then downloads the finished checkpoint straight to your computer.

1. Zip your whole `chess-ai` project folder.
2. Open [Google Colab](https://colab.research.google.com/), upload
   `Train_On_Colab.ipynb`, and set **Runtime → Change runtime type → GPU**.
3. Run the cells from top to bottom — each one explains what it's doing,
   including how to pull real Lichess training data directly into Colab
   (rather than uploading a multi-gigabyte file from your own internet
   connection) and trim it down to a manageable size.
4. The last cell zips up your trained checkpoint and triggers a normal
   browser download — drop the result into your local `models/` folder.

---

## Where your data lives

Every game you play is saved as a small JSON file in `data/games/` — moves,
result, and timestamp, entirely on your own computer. Nothing is uploaded
anywhere. You can open any of these files in a text editor, or use
`records.py`'s `export_pgn()` to turn one into a standard PGN file that
opens in any chess program.

---

## Credits & licenses

- Chess rules, legal move generation, and PGN handling: [python-chess](https://python-chess.readthedocs.io/)
  (licensed GPL-3.0-or-later — if you plan to redistribute this project
  publicly, keep that license's terms in mind).
- Neural network building blocks: [Hugging Face Transformers](https://huggingface.co/docs/transformers).
- Fonts: [Fraunces](https://fonts.google.com/specimen/Fraunces), [Inter](https://fonts.google.com/specimen/Inter),
  and [IBM Plex Mono](https://fonts.google.com/specimen/IBM+Plex+Mono) via Google Fonts.

---

## Push this project to GitHub

```bash
# Step 1 — Start tracking this project (only once per project)
git init

# Step 2 — Tell Git your name and email (only once ever on this machine)
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

# Step 3 — Stage all your files (get them ready to save)
git add .

# Step 4 — Save a snapshot with a message describing what you did
git commit -m "First version of the chess AI project"

# Step 5 — Connect to your GitHub repo (replace the URL with yours)
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git

# Step 6 — Push your code up to GitHub (send it to the cloud)
git push -u origin main
```

For every change after that:
```bash
git add .
git commit -m "Describe what you changed here"
git push
```
