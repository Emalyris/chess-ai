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

- [What's new in version 2.0.0](#whats-new-in-version-200--faster-training-models-that-win-fast)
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
- [Training on Google Colab (GPU or TPU)](#training-on-google-colab-gpu-or-tpu)
- [Where your data lives](#where-your-data-lives)
- [Credits & licenses](#credits--licenses)
- [Push this project to GitHub](#push-this-project-to-github)

---

## What's new in version 2.0.0 — faster training, models that win fast

The practice engine was beating every model. Version 2.0.0 fixes the causes one by one.

### 1. The models saw only 1% of the games
`data/pgn/` holds about **413,000 master games**. The old `config.py` stopped after the first 5,000, in alphabetical file order.
Now **every** game is used.

### 2. Reading games was slow, every run
`data_cache.py` reads all games **once**, on all CPU cores, and saves them as numbers in `models/game_cache.pt` (about 145 MB).
After that, training loads the games in **under a second**.
Measured here on 2 CPU cores: 413,077 games in about 8.5 minutes, one time only.

### 3. Every move counted the same, even the loser's mistakes
A model copies what it reads, so we now grade the moves like a teacher:

| Move | Weight |
|---|---|
| Played by the **winner** | 1.0 × speed bonus |
| Played by the **loser** | 0.25 |
| In a **draw** | 0.3 |
| Speed bonus | `80 ÷ game length in plies`, kept between 0.6 and 2.0 (short wins count up to 2×) |
| Winner's last 10 plies before **checkmate** | × 2 extra |

A "ply" is one half-move (one player's turn). 16,361 of the games end in checkmate, so the model sees many real finishes.
All the numbers are in `WeightRules` in `data_cache.py`. Change them there.

### 4. Training was slower than it needed to be
`train.py` and `train_helpers.py` now use:
- **16-bit numbers** on a GPU or TPU (bf16 on A100/L4/TPU, fp16 on the free T4). This is about 2× faster and uses half the memory.
- **Fused attention** (`sdpa`) in `model.py`. The answer is the same, but faster. Old checkpoints load unchanged.
- **Length-grouped batches.** Games of similar length go in the same batch, so little time is lost on padding.
- **Warm-up and cosine learning rate.** The learning rate starts gently, then glides down.
- **`--time-budget` minutes.** Training stops and **saves** before a Colab session ends.
- **A held-out test.** 1% of games are never trained on. Each epoch prints the top-1 accuracy on them: an honest score.

### 5. The value head only learned to judge finished games
The "who is winning?" question is now asked at a **random** point in each game, not only at the end. MCTS (the `deep_think` style) needs good answers in the middle of a game.

### 6. The engine did not prefer a quick mate
`engine.py` gave every checkmate the same score, so a mate in 3 looked as good as a mate in 1.
Now a mate found sooner scores higher. The engine, and every model it teaches, takes the **fastest** mate.
The search also tries captures first, which makes it about 3.6× faster at depth 3 (measured: 1.1 s against 4.0 s on 12 positions).

### 7. New play style: Guarded
The model chooses the move, and a short engine look-ahead only says **no** to blunders:
1. If any move checkmates **now**, play it (all styles do this).
2. If the look-ahead sees a forced mate, play the **fastest** one.
3. Throw out moves more than 0.8 pawns worse than the best move.
4. When not losing, do not repeat positions, so it plays on for the win.
5. From the moves that are left, play the model's favourite.

### 8. Check and checkmate animations
- **Check:** the king's square glows and pulses red, the king shakes, and a brass "Check" plaque drops in.
- **Checkmate:** the king topples over, the board dims, and a card shows the winner and **how many moves** the win took.

They work on the play board, the review board, and the live tournament board (`static/board-effects.js` and `static/board-effects.css`). If your computer asks for reduced motion, they stay still.

### What was checked for 2.0.0
**Checked** (on a 2-core cloud computer, CPU only):
- The cache builds from all 413,077 games (8.4 minutes, 16,361 checkmates found).
- `train.py` trains `nano` from scratch (14.1% held-out top-1 after 3 minutes) and continues `chess_model_colab_strong.pt` (22.2% held-out top-1).
- `finetune.py` runs a full round. `benchmark.py --vs-engine` runs.
- `chess_model_strong.pt` against the engine in 2 games: `balanced` lost both; `guarded` won 1 (checkmate in 69 plies) and lost 1. Two games is far too few to judge strength. Use the Colab benchmark for a real number.
- The check and checkmate animations, in Chrome, on the play and review pages.

**NOT checked:**
- Training on a real GPU or TPU, and the speed there. The TPU path was not run at all.
- The Colab notebook itself, from start to end (each command in it was run here, one by one).
- The tournament page animation in a live tournament (the server sends the check data; the board code was tested on the play page).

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
| `data_cache.py` | Reads every PGN game once (on all CPU cores), gives each move a win-fast weight, saves `models/game_cache.pt` |
| `train_helpers.py` | Speed tools for training: 16-bit maths choice, length-grouped batches, learning-rate schedule, weighted loss |
| `lichess_filter.py` | Streams a Lichess monthly file and keeps only strong, decisive games |
| `static/board-effects.js` / `.css` | Check and checkmate animations, shared by the play, review and tournament boards |
| `finetune.py` | Standalone tool — fine-tunes an existing checkpoint using the practice engine as a live teacher |
| `Train_On_Colab.ipynb` | Fast Colab training (GPU or TPU): cache on Drive, time-budget training, fine-tuning, benchmark, download |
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

**Step A — build the game cache (one time only):**
```bash
python data_cache.py --workers 4
```
This step reads every `.pgn` file in `data/pgn/`, plus the games you saved by playing. It gives each move its win-fast weight, then saves `models/game_cache.pt`.
Run it again after you add new `.pgn` files. (`train.py` builds the cache by itself if it does not exist.)

**Step B — train:**
```bash
python train.py --preset strong --epochs 3 --time-budget 90
```

Useful flags:
```bash
python train.py --preset nano --epochs 1                                # small and fast
python train.py --resume models/chess_model_colab_strong.pt --lr 3e-4   # continue an existing model (keeps its size)
python train.py --batch-size 64                                         # use less memory
python train.py --compile                                               # GPU only: faster steps after a 1–2 minute warm-up
python train.py --out my_model.pt                                       # choose the checkpoint filename
```

**CAUTION:** training on 413,000 games on a laptop CPU is slow. A test here on 2 CPU cores did about 170 steps per minute for `nano`. Use Colab for `balanced` and `strong` (see below).

**Add strong online games:** `lichess_filter.py` streams one month of Lichess games and keeps only strong, decisive games. The Colab notebook has a ready-made cell for it.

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
| `deep_think` | Looks ahead with MCTS (slower) |
| `guarded` | The model chooses; a short engine look-ahead vetoes blunders, takes the fastest mate, and avoids draws by repetition |

Every style plays a mate in one when it sees one (`take_mate_in_one` in `config.py`).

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
python benchmark.py --vs-engine                              # each model plays only the engine (much faster)
python benchmark.py --vs-engine --style guarded              # test the Guarded style
python benchmark.py --vs-engine --models chess_model_strong.pt my_model.pt
python benchmark.py --games-per-pairing 6 --max-plies 200    # more, longer games (slower, more reliable)
python benchmark.py --engine-depth 3                         # a stronger engine opponent
python benchmark.py --no-engine                              # only compare your own trained models
```
The table also shows **Plies/win** (half-moves per win; lower = finishes faster) and **Mates** (wins by checkmate).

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
separate from `data/pgn/`: `data_cache.py` already reads `data/games/` directly
when building its training set, so if these exports also landed in
`data/pgn/`, every game would be counted twice. Copy files across
manually if you ever want to deliberately weight certain games more.

---

## Fine-tuning a model against the practice engine

```bash
python finetune.py --base-model models/chess_model_strong.pt --rounds 3
```

This uses a method called **DAgger**. Each round has three steps:
1. **Play.** The model plays games. Half of them are against the engine (the opponent it must beat), half against itself. Every position it reaches is written down, mistakes included.
2. **Mark.** The engine finds the best move in every one of those positions. This runs on **all CPU cores** at the same time.
3. **Learn.** The model trains to agree with the engine. Positions where the engine found a **forced checkmate** count 3×, so the model learns to finish games.

The next round plays with the improved model, finds its **new** mistakes, and adds them to the pile.
The old version played only against itself, in one round. It could learn one trick and repeat it: the old `my_finetuned_model.pt` plays Qh5 99% of the time after 1.e4 e5.

The result is saved as `<base name>_finetuned.pt`. Your original file is never overwritten.

Useful flags:
```bash
python finetune.py --base-model models/chess_model_strong.pt --games-per-round 80 --engine-depth 3
python finetune.py --base-model models/chess_model_strong.pt --play-style guarded --out my_v2.pt
python finetune.py --base-model models/chess_model_strong.pt --workers 8     # more CPU cores = faster marking
```

---

## Making it stronger

1. **Use the full data.** Build the cache (`python data_cache.py`), then train. All 413,000 games are used now.
2. **Add strong online games.** Use `lichess_filter.py` (or Step 4 of the Colab notebook) to add 2200+ rated, decisive Lichess games.
3. **Train on a GPU.** Use the `strong` preset, or continue `chess_model_colab_strong.pt`, on Colab.
4. **Fine-tune against the engine** with `finetune.py --rounds 3` or more.
5. **Play with the `guarded` style** to add a blunder check on top of the model.
6. **Next big step (not built yet):** the model reads only the list of moves, not the board. It must work out where every piece is from the moves alone, which costs a lot of training. A model that also reads the board (piece positions as extra input) usually learns much faster. This needs a new model design, so old checkpoints would not load in it.

---

## Training on Google Colab (GPU or TPU)

`Train_On_Colab.ipynb` does the whole job in the shortest time:
1. It detects the GPU or TPU and picks the batch size.
2. It clones this repository (set `BRANCH` in Step 1).
3. It saves the game cache and each trained model to **Google Drive**. Later sessions skip the cache step.
4. It can add strong Lichess games (optional).
5. It trains with a time budget, fine-tunes against the engine, and benchmarks the old model against the new ones in the `balanced` and `guarded` styles.
6. It downloads the trained models as one zip.

Open [Google Colab](https://colab.research.google.com/), select **File → Open notebook → GitHub**, and paste the repository URL. Or upload `Train_On_Colab.ipynb`.

**TPU note:** the TPU path uses `torch_xla` and pads every batch to one fixed length. It was **not** tested on a real TPU. If it fails, change the runtime to a GPU. The same notebook then works without changes.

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
