// ─────────────────────────────────────────────────────────────
// WHAT THIS FILE DOES:
// Powers the review page. Loads the list of saved games, and once you
// pick one, fetches every position in that game (as FEN snapshots from
// the server) and lets you step through them with buttons, a slider,
// or auto-play — a simple read-only board, no clicking pieces here.
// ─────────────────────────────────────────────────────────────

const PIECE_GLYPHS = {
  K: "\u2654", Q: "\u2655", R: "\u2656", B: "\u2657", N: "\u2658", P: "\u2659",
  k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F",
};

const boardEl = document.getElementById("board");
const statusEl = document.getElementById("review-status");
const gamesListEl = document.getElementById("games-list");
const scoresheetEl = document.getElementById("review-scoresheet");
const plySlider = document.getElementById("ply-slider");
const autoplayBtn = document.getElementById("autoplay-review-btn");

let currentSteps = null;
let currentGame = null; // names of White and Black, for the checkmate card
let currentPly = 0;
let autoplayTimer = null;

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request to ${path} failed`);
  return body;
}

// ── Board drawing (read-only — no clicking, no highlights) ─

function parseFen(fen) {
  return fen.split(" ")[0].split("/").map((row) => {
    const squares = [];
    for (const ch of row) {
      if (/\d/.test(ch)) { for (let i = 0; i < Number(ch); i++) squares.push(null); }
      else squares.push(ch);
    }
    return squares;
  });
}

function renderBoard(fen) {
  const grid = parseFen(fen);
  boardEl.innerHTML = "";
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const piece = grid[row][col];
      const isLight = (row + col) % 2 === 0;
      const squareEl = document.createElement("div");
      squareEl.className = `square ${isLight ? "light" : "dark"}`;
      squareEl.dataset.square = "abcdefgh"[col] + (8 - row); // lets board-effects.js find the king

      if (piece) {
        const isWhitePiece = piece === piece.toUpperCase();
        const pieceSpan = document.createElement("span");
        pieceSpan.className = `piece ${isWhitePiece ? "piece-white" : "piece-black"}`;
        pieceSpan.textContent = PIECE_GLYPHS[piece];
        squareEl.appendChild(pieceSpan);
      }
      if (col === 0) {
        const rankLabel = document.createElement("span");
        rankLabel.className = "coord-label rank-label";
        rankLabel.textContent = 8 - row;
        squareEl.appendChild(rankLabel);
      }
      if (row === 7) {
        const fileLabel = document.createElement("span");
        fileLabel.className = "coord-label file-label";
        fileLabel.textContent = "abcdefgh"[col];
        squareEl.appendChild(fileLabel);
      }
      boardEl.appendChild(squareEl);
    }
  }
}

// ── Loading games ───────────────────────────────────────────

async function loadGamesList() {
  const games = await api("/api/history");
  gamesListEl.innerHTML = "";
  if (games.length === 0) {
    gamesListEl.innerHTML = `<li class="empty-hint">No saved games yet — play one on the Play page first.</li>`;
    return;
  }
  for (const game of games) {
    const li = document.createElement("li");
    const when = new Date(game.saved_at).toLocaleString();
    li.innerHTML = `<a href="#" data-game-id="${game.game_id}">${when} — ${game.white} vs ${game.black} (${game.result}), ${game.moves_uci.length} moves</a>`;
    li.querySelector("a").addEventListener("click", (event) => {
      event.preventDefault();
      loadGame(game.game_id);
    });
    gamesListEl.appendChild(li);
  }
}

async function loadGame(gameId) {
  stopAutoplay();
  const detail = await api(`/api/games/${gameId}`);
  currentSteps = detail.steps;
  currentGame = detail;
  currentPly = 0;
  plySlider.max = currentSteps.length - 1;
  plySlider.value = 0;
  renderScoresheet();
  goToPly(0);
  statusEl.textContent = `${detail.white} vs ${detail.black} — result: ${detail.result}`;
}

// ── Stepping through moves ──────────────────────────────────

function goToPly(ply) {
  if (!currentSteps) return;
  currentPly = Math.max(0, Math.min(ply, currentSteps.length - 1));
  plySlider.value = currentPly;
  const step = currentSteps[currentPly];
  const wrapEl = boardEl.parentElement;
  BoardFX.clear(wrapEl);
  renderBoard(step.fen);
  // Black to move after a mate means White delivered it, and the other way round.
  const winnerName = step.fen.split(" ")[1] === "w" ? currentGame.black : currentGame.white;
  BoardFX.show(wrapEl, step.fen, step.is_checkmate ? "mate" : step.is_check ? "check" : "none", { winnerName });
  highlightCurrentMove();

  if (step.san) {
    let note = `Move ${currentPly}: ${step.san}`;
    if (step.captured_piece) note += ` (captured a ${step.captured_piece})`;
    if (step.is_checkmate) note += " — checkmate!";
    else if (step.is_check) note += " — check!";
    statusEl.textContent = note;
  }
}

function highlightCurrentMove() {
  scoresheetEl.querySelectorAll(".move-link").forEach((el) => el.classList.remove("current-move"));
  const activeEl = scoresheetEl.querySelector(`.move-link[data-ply="${currentPly}"]`);
  if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  if (activeEl) activeEl.classList.add("current-move");
}

function renderScoresheet() {
  scoresheetEl.innerHTML = "";
  // steps[0] is the starting position (no move yet), so real moves start at steps[1].
  for (let i = 1; i < currentSteps.length; i += 2) {
    const li = document.createElement("li");
    const moveNumber = Math.floor((i - 1) / 2) + 1;
    const whiteMove = currentSteps[i];
    const blackMove = currentSteps[i + 1];
    li.innerHTML = `
      <span class="move-number">${moveNumber}.</span>
      <span class="move-link" data-ply="${i}">${whiteMove ? whiteMove.san : ""}</span>
      <span class="move-link" data-ply="${i + 1}">${blackMove ? blackMove.san : ""}</span>`;
    scoresheetEl.appendChild(li);
  }
  scoresheetEl.querySelectorAll(".move-link").forEach((el) => {
    el.addEventListener("click", () => goToPly(Number(el.dataset.ply)));
  });
}

// ── Controls ─────────────────────────────────────────────────

document.getElementById("first-btn").addEventListener("click", () => { stopAutoplay(); goToPly(0); });
document.getElementById("prev-btn").addEventListener("click", () => { stopAutoplay(); goToPly(currentPly - 1); });
document.getElementById("next-btn").addEventListener("click", () => { stopAutoplay(); goToPly(currentPly + 1); });
document.getElementById("last-btn").addEventListener("click", () => { stopAutoplay(); goToPly(currentSteps ? currentSteps.length - 1 : 0); });
plySlider.addEventListener("input", () => { stopAutoplay(); goToPly(Number(plySlider.value)); });

function stopAutoplay() {
  if (autoplayTimer) {
    clearInterval(autoplayTimer);
    autoplayTimer = null;
    autoplayBtn.textContent = "Auto-Play";
  }
}

autoplayBtn.addEventListener("click", () => {
  if (autoplayTimer) {
    stopAutoplay();
    return;
  }
  if (!currentSteps) return;
  autoplayBtn.textContent = "Pause";
  autoplayTimer = setInterval(() => {
    if (currentPly >= currentSteps.length - 1) {
      stopAutoplay();
      return;
    }
    goToPly(currentPly + 1);
  }, 900);
});

// ── Boot up ──────────────────────────────────────────────────

loadGamesList();
