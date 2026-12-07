// ─────────────────────────────────────────────────────────────
// WHAT THIS FILE DOES:
// This is the "brain" of the web page. It talks to the Flask server
// (app.py) to start games and send moves, and it updates the board,
// scoresheet, and pop-ups whenever something happens.
//
// The key idea: BOTH White and Black are just "players" that can each
// independently be a human or an AI. That single idea is what makes
// "play against the computer" and "watch two AIs play each other" work
// through the exact same code path.
// ─────────────────────────────────────────────────────────────

const state = {
  gameId: null,
  whitePlayer: "human",
  blackPlayer: "engine",
  playStyle: "balanced",
  flipped: false,
  currentFen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  turn: "white",
  toMoveIsHuman: true,
  toMoveLabel: "You",
  isGameOver: false,
  selectedSquare: null,
  legalDestinations: {},
  autoPlay: true,
  aiTurnInFlight: false, // guards against two AI-move chains running at once
  kingAlert: "none",     // "check" / "mate" / "none" — keeps the king's glow after the board redraws
};

const PIECE_GLYPHS = {
  K: "\u2654", Q: "\u2655", R: "\u2656", B: "\u2657", N: "\u2658", P: "\u2659",
  k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F",
};

// ── Optional: use downloaded piece icons instead of the built-in unicode
// glyphs above. To turn this on:
//   1. Download a free piece set — e.g. Lichess's open-source sets
//      (github.com/lichess-org/lila/tree/master/public/piece) or the
//      Wikimedia "cburnett" SVG set (CC-BY-SA) — and save the 12 images
//      into static/pieces/ using exactly these filenames.
//   2. Flip USE_IMAGE_PIECES to true below.
const USE_IMAGE_PIECES = false;
const PIECE_IMAGE_FILES = {
  K: "wK.svg", Q: "wQ.svg", R: "wR.svg", B: "wB.svg", N: "wN.svg", P: "wP.svg",
  k: "bK.svg", q: "bQ.svg", r: "bR.svg", b: "bB.svg", n: "bN.svg", p: "bP.svg",
};

const TOAST_ICONS = { capture: "\u2694\uFE0F", promotion: "\u265B", check: "\u26A0\uFE0F", checkmate: "\u{1F451}", info: "\u2139\uFE0F" };
const SVG_NS = "http://www.w3.org/2000/svg";

const boardEl = document.getElementById("board");
const boardWrapEl = boardEl.parentElement; // check/checkmate effects (board-effects.js) sit on this
const arrowLayerEl = document.getElementById("arrow-layer");
const statusEl = document.getElementById("status-line");
const scoresheetEl = document.getElementById("scoresheet");
const candidateListEl = document.getElementById("candidate-list");
const historyListEl = document.getElementById("history-list");
const trayTopEl = document.getElementById("tray-top");
const trayBottomEl = document.getElementById("tray-bottom");
const toastStackEl = document.getElementById("toast-stack");
const promotionModalEl = document.getElementById("promotion-modal");
const autoplayBtn = document.getElementById("autoplay-btn");
const stepBtn = document.getElementById("step-btn");
const thinkingToggle = document.getElementById("thinking-toggle");

setupArrowDefs();

// ── Talking to the server ──────────────────────────────────

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request to ${path} failed`);
  return body;
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// ── FEN parsing & board drawing ─────────────────────────────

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

function squareNameAt(rowIndex, colIndex) {
  const file = "abcdefgh"[state.flipped ? 7 - colIndex : colIndex];
  const rank = state.flipped ? rowIndex + 1 : 8 - rowIndex;
  return `${file}${rank}`;
}

function renderBoard() {
  const grid = parseFen(state.currentFen);
  boardEl.innerHTML = "";

  for (let rowIndex = 0; rowIndex < 8; rowIndex++) {
    for (let colIndex = 0; colIndex < 8; colIndex++) {
      const displayRow = state.flipped ? 7 - rowIndex : rowIndex;
      const displayCol = state.flipped ? 7 - colIndex : colIndex;
      const piece = grid[displayRow][displayCol];
      const name = squareNameAt(displayRow, displayCol);

      const isLight = (rowIndex + colIndex) % 2 === 0;
      const squareEl = document.createElement("div");
      squareEl.className = `square ${isLight ? "light" : "dark"}`;
      squareEl.dataset.square = name;

      if (piece) {
        const isWhitePiece = piece === piece.toUpperCase();
        if (USE_IMAGE_PIECES) {
          const pieceImg = document.createElement("img");
          pieceImg.className = "piece-img";
          pieceImg.src = `pieces/${PIECE_IMAGE_FILES[piece]}`;
          pieceImg.alt = piece;
          squareEl.appendChild(pieceImg);
        } else {
          const pieceSpan = document.createElement("span");
          pieceSpan.className = `piece ${isWhitePiece ? "piece-white" : "piece-black"}`;
          pieceSpan.textContent = PIECE_GLYPHS[piece];
          squareEl.appendChild(pieceSpan);
        }
      }
      if (name === state.selectedSquare) squareEl.classList.add("selected");
      if (name in state.legalDestinations) {
        const marker = document.createElement("span");
        marker.className = grid[displayRow][displayCol] ? "ring" : "dot";
        squareEl.appendChild(marker);
      }
      if (colIndex === 0) {
        const rankLabel = document.createElement("span");
        rankLabel.className = "coord-label rank-label";
        rankLabel.textContent = state.flipped ? rowIndex + 1 : 8 - rowIndex;
        squareEl.appendChild(rankLabel);
      }
      if (rowIndex === 7) {
        const fileLabel = document.createElement("span");
        fileLabel.className = "coord-label file-label";
        fileLabel.textContent = "abcdefgh"[state.flipped ? 7 - colIndex : colIndex];
        squareEl.appendChild(fileLabel);
      }

      squareEl.addEventListener("click", () => onSquareClick(name));
      boardEl.appendChild(squareEl);
    }
  }
  boardEl.classList.toggle("inactive", !state.gameId || state.isGameOver);
  // Re-apply the king's red glow (no animation) — the squares were just rebuilt.
  BoardFX.show(boardWrapEl, state.currentFen, state.kingAlert, { animate: false });
  clearArrows(); // squares just got rebuilt, so any old arrow coordinates are stale
}

// ── Clicking the board ──────────────────────────────────────

async function onSquareClick(squareName) {
  if (!state.gameId || state.isGameOver || !state.toMoveIsHuman) return;

  if (squareName in state.legalDestinations) {
    const needsPromotion = state.legalDestinations[squareName];
    const from = state.selectedSquare;
    clearSelection();
    renderBoard();
    if (needsPromotion) openPromotionModal(from, squareName);
    else await sendHumanMove(from + squareName);
    return;
  }

  const grid = parseFen(state.currentFen);
  const colIndex = "abcdefgh".indexOf(squareName[0]);
  const rowIndex = 8 - Number(squareName[1]);
  const piece = grid[rowIndex][colIndex];
  const pieceIsWhite = piece && piece === piece.toUpperCase();
  const pieceMatchesSideToMove = piece && ((state.turn === "white") === pieceIsWhite);

  clearSelection();
  if (pieceMatchesSideToMove) {
    state.selectedSquare = squareName;
    const destinations = await api(`/api/legal_moves?game_id=${state.gameId}&square=${squareName}`);
    state.legalDestinations = {};
    for (const dest of destinations) state.legalDestinations[dest.to] = dest.is_promotion;
  }
  renderBoard();
}

function clearSelection() {
  state.selectedSquare = null;
  state.legalDestinations = {};
}

// ── Promotion pop-up ────────────────────────────────────────

let pendingPromotionMove = null;

function openPromotionModal(from, to) {
  pendingPromotionMove = from + to;
  promotionModalEl.hidden = false;
}

document.getElementById("promotion-choices").addEventListener("click", async (event) => {
  const button = event.target.closest(".promo-choice");
  if (!button || !pendingPromotionMove) return;
  const move = pendingPromotionMove + button.dataset.piece;
  pendingPromotionMove = null;
  promotionModalEl.hidden = true;
  await sendHumanMove(move);
});

// ── Human move -> apply -> maybe let the AI(s) take over ────

async function sendHumanMove(uci) {
  try {
    const result = await api("/api/move", { method: "POST", body: JSON.stringify({ game_id: state.gameId, uci }) });
    applyGameState(result);
    maybeAdvanceAiTurn();
  } catch (err) {
    showToast(err.message, "check");
  }
}

function applyGameState(result) {
  state.currentFen = result.fen;
  state.turn = result.turn;
  state.isGameOver = result.is_game_over;
  state.toMoveIsHuman = result.to_move_is_human;
  state.toMoveLabel = result.to_move_label;
  // The LAST move decides whether the king is in check right now.
  const lastEvent = result.last_events[result.last_events.length - 1];
  state.kingAlert = lastEvent && lastEvent.is_checkmate ? "mate" : lastEvent && lastEvent.is_check ? "check" : "none";
  BoardFX.clear(boardWrapEl);
  clearSelection();
  renderBoard();
  if (lastEvent) BoardFX.show(boardWrapEl, state.currentFen, state.kingAlert, { winnerName: lastEvent.mover });
  renderScoresheet(result.move_history_san);
  renderTrays(result.captured_by_white, result.captured_by_black);
  updateAutoplayControls();

  for (const event of result.last_events) announceEvent(event);

  if (result.is_game_over) {
    statusEl.className = "status-line";
    statusEl.textContent = `Game over — result: ${result.result}`;
    loadHistory();
  } else if (state.toMoveIsHuman) {
    statusEl.className = "status-line";
    statusEl.textContent = "Your move — click a piece to see where it can go.";
  }
}

// ── The AI's turn: a little human-like pacing + optional "thinking" arrows ──

function updateAutoplayControls() {
  const spectatorMode = state.whitePlayer !== "human" && state.blackPlayer !== "human";
  autoplayBtn.hidden = !spectatorMode || !state.gameId || state.isGameOver;
  stepBtn.hidden = !spectatorMode || state.autoPlay || !state.gameId || state.isGameOver;
}

async function maybeAdvanceAiTurn() {
  if (!state.gameId || state.isGameOver || state.toMoveIsHuman || state.aiTurnInFlight) return;

  const spectatorMode = state.whitePlayer !== "human" && state.blackPlayer !== "human";
  if (spectatorMode && !state.autoPlay) {
    statusEl.className = "status-line";
    statusEl.textContent = `Paused — ${state.toMoveLabel} would play next. Click "Play Next AI Move" to continue.`;
    updateAutoplayControls();
    return;
  }

  await runOneAiTurn();
}

async function runOneAiTurn() {
  state.aiTurnInFlight = true;
  statusEl.className = "status-line thinking";
  statusEl.textContent = `${state.toMoveLabel} is thinking`;

  try {
    if (thinkingToggle.checked) {
      const thoughts = await api("/api/model_thoughts", {
        method: "POST", body: JSON.stringify({ game_id: state.gameId, top_n: 3 }),
      });
      drawThoughtArrows(thoughts);
    }
    // A short, randomized pause — the model already knows its move instantly,
    // this just stops replies from feeling like a robot slapping pieces down.
    await wait(700 + Math.random() * 900);

    const result = await api("/api/ai_move", { method: "POST", body: JSON.stringify({ game_id: state.gameId }) });
    clearArrows();
    applyGameState(result);
  } catch (err) {
    showToast(err.message, "check");
  } finally {
    state.aiTurnInFlight = false;
  }

  maybeAdvanceAiTurn(); // chain into the next move if it's still an AI's turn (AI vs AI)
}

autoplayBtn.addEventListener("click", () => {
  state.autoPlay = !state.autoPlay;
  autoplayBtn.textContent = state.autoPlay ? "Pause Auto-Play" : "Resume Auto-Play";
  updateAutoplayControls();
  if (state.autoPlay) maybeAdvanceAiTurn();
});

stepBtn.addEventListener("click", () => {
  if (!state.aiTurnInFlight) runOneAiTurn();
});

// ── Animated "thinking" arrows ──────────────────────────────

function setupArrowDefs() {
  const defs = document.createElementNS(SVG_NS, "defs");
  defs.innerHTML = `
    <marker id="arrowhead-white" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" class="arrow-head-white" />
    </marker>
    <marker id="arrowhead-black" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" class="arrow-head-black" />
    </marker>`;
  arrowLayerEl.appendChild(defs);
}

function clearArrows() {
  // Keep the <defs> block (first child), remove only the arrow lines.
  while (arrowLayerEl.children.length > 1) arrowLayerEl.removeChild(arrowLayerEl.lastChild);
}

function drawThoughtArrows(thoughts) {
  clearArrows();
  if (!thoughts || thoughts.length === 0) return;

  // Thoughts are always for whoever is about to move — color them by that
  // side so White's and Black's arrows never look the same.
  const side = state.turn === "white" ? "white" : "black";
  arrowLayerEl.classList.remove("side-white", "side-black");
  arrowLayerEl.classList.add(`side-${side}`);

  const boardRect = boardEl.getBoundingClientRect();
  arrowLayerEl.setAttribute("viewBox", `0 0 ${boardRect.width} ${boardRect.height}`);
  arrowLayerEl.setAttribute("width", boardRect.width);
  arrowLayerEl.setAttribute("height", boardRect.height);

  thoughts.forEach((thought, index) => {
    const fromEl = boardEl.querySelector(`[data-square="${thought.from}"]`);
    const toEl = boardEl.querySelector(`[data-square="${thought.to}"]`);
    if (!fromEl || !toEl) return;
    const fromRect = fromEl.getBoundingClientRect();
    const toRect = toEl.getBoundingClientRect();

    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", fromRect.left - boardRect.left + fromRect.width / 2);
    line.setAttribute("y1", fromRect.top - boardRect.top + fromRect.height / 2);
    line.setAttribute("x2", toRect.left - boardRect.left + toRect.width / 2);
    line.setAttribute("y2", toRect.top - boardRect.top + toRect.height / 2);
    line.setAttribute("class", `thought-arrow rank-${Math.min(index, 4)}`);
    line.setAttribute("marker-end", `url(#arrowhead-${side})`);
    line.style.animationDelay = `${index * 0.1}s`;
    arrowLayerEl.appendChild(line);
  });
}

// ── Move effects -> pop-ups ─────────────────────────────────

function announceEvent(event) {
  const who = event.mover;
  if (event.captured_piece) showToast(`${who} played ${event.san} — captured a ${event.captured_piece}!`, "capture");
  if (event.is_promotion) showToast(`${who} promoted to a ${event.promoted_to}!`, "promotion");
  if (event.is_checkmate) showToast(`${event.san} — checkmate! ${who} wins.`, "checkmate");
  else if (event.is_check) showToast(`${who} played ${event.san} — check!`, "check");
}

function showToast(message, kind) {
  const toastEl = document.createElement("div");
  toastEl.className = `toast ${kind}`;
  toastEl.innerHTML = `<span class="toast-icon">${TOAST_ICONS[kind] || TOAST_ICONS.info}</span><span>${message}</span>`;
  toastStackEl.appendChild(toastEl);
  setTimeout(() => {
    toastEl.classList.add("leaving");
    setTimeout(() => toastEl.remove(), 300);
  }, 3600);
}

// ── Scoresheet & captured-piece trays ───────────────────────

function renderScoresheet(sanMoves) {
  scoresheetEl.innerHTML = "";
  for (let i = 0; i < sanMoves.length; i += 2) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="move-number">${i / 2 + 1}.</span><span>${sanMoves[i] ?? ""}</span><span>${sanMoves[i + 1] ?? ""}</span>`;
    scoresheetEl.appendChild(li);
  }
  scoresheetEl.scrollTop = scoresheetEl.scrollHeight;
}

function renderTrays(capturedByWhite, capturedByBlack) {
  const glyphFor = (name, isWhite) => {
    const letter = { pawn: "p", knight: "n", bishop: "b", rook: "r", queen: "q", king: "k" }[name];
    return PIECE_GLYPHS[isWhite ? letter.toUpperCase() : letter];
  };
  trayTopEl.textContent = capturedByWhite.map((p) => glyphFor(p, false)).join(" ");
  trayBottomEl.textContent = capturedByBlack.map((p) => glyphFor(p, true)).join(" ");
}

// ── Analyze panel (always uses the plain engine — a consistent "coach" regardless of who's playing) ──

document.getElementById("analyze-btn").addEventListener("click", async () => {
  if (!state.gameId) return;
  const suggestions = await api("/api/hint", { method: "POST", body: JSON.stringify({ game_id: state.gameId }) });
  candidateListEl.innerHTML = "";
  const maxScore = Math.max(...suggestions.map((s) => Math.abs(s.score)), 1);
  for (const suggestion of suggestions) {
    const row = document.createElement("li");
    row.className = "candidate-row";
    const widthPercent = Math.min(100, (Math.abs(suggestion.score) / maxScore) * 100);
    row.innerHTML = `
      <div class="label"><span>${suggestion.san}</span><span>${suggestion.score > 0 ? "+" : ""}${suggestion.score}</span></div>
      <div class="candidate-bar-track"><div class="candidate-bar-fill" style="width:${widthPercent}%"></div></div>`;
    candidateListEl.appendChild(row);
  }
});

// ── History panel ────────────────────────────────────────────

async function loadHistory() {
  const games = await api("/api/history");
  historyListEl.innerHTML = "";
  if (games.length === 0) {
    historyListEl.innerHTML = `<li class="empty-hint">No games saved yet — finish a game to see it here.</li>`;
    return;
  }
  for (const game of games) {
    const li = document.createElement("li");
    const when = new Date(game.saved_at).toLocaleString();
    li.textContent = `${when} — ${game.white} vs ${game.black} (${game.result}), ${game.moves_uci.length} moves`;
    historyListEl.appendChild(li);
  }
}
document.getElementById("refresh-history-btn").addEventListener("click", loadHistory);

// ── Top bar: player pickers & New Game ──────────────────────

async function populatePlayerSelects() {
  const options = await api("/api/models");
  for (const selectId of ["white-select", "black-select"]) {
    const select = document.getElementById(selectId);
    select.innerHTML = "";
    for (const option of options) {
      const optionEl = document.createElement("option");
      optionEl.value = option.id;
      optionEl.textContent = option.label;
      select.appendChild(optionEl);
    }
  }
  document.getElementById("white-select").value = "human";
  document.getElementById("black-select").value = "engine";
}

async function startNewGame() {
  const newGameBtn = document.getElementById("new-game-btn");
  state.whitePlayer = document.getElementById("white-select").value;
  state.blackPlayer = document.getElementById("black-select").value;
  state.playStyle = document.getElementById("style-select").value;
  state.autoPlay = true;
  autoplayBtn.textContent = "Pause Auto-Play";
  clearSelection();
  clearArrows();

  newGameBtn.disabled = true;
  newGameBtn.textContent = "Starting...";
  statusEl.className = "status-line";
  statusEl.textContent = "Starting new game...";
  try {
    const result = await api("/api/new_game", {
      method: "POST",
      body: JSON.stringify({ white_player: state.whitePlayer, black_player: state.blackPlayer, play_style: state.playStyle }),
    });
    state.gameId = result.game_id;
    state.isGameOver = false;
    applyGameState(result);
    showToast(`Game started — ${playerName(state.whitePlayer)} (White) vs ${playerName(state.blackPlayer)} (Black).`, "info");
    maybeAdvanceAiTurn();
  } catch (err) {
    showToast(err.message, "check");
  } finally {
    newGameBtn.disabled = false;
    newGameBtn.textContent = "New Game";
  }
}

function playerName(id) {
  if (id === "human") return "You";
  if (id === "engine") return "Practice Engine";
  return id.replace(".pt", "").replace("chess_model_", "").replace(/_/g, " ");
}

document.getElementById("new-game-btn").addEventListener("click", startNewGame);

document.getElementById("flip-btn").addEventListener("click", () => {
  state.flipped = !state.flipped;
  renderBoard();
});

document.getElementById("resign-btn").addEventListener("click", async () => {
  if (!state.gameId || state.isGameOver) return;
  if (!confirm("End this game now?")) return;
  await api("/api/resign", { method: "POST", body: JSON.stringify({ game_id: state.gameId }) });
  state.isGameOver = true;
  statusEl.className = "status-line";
  statusEl.textContent = "Game ended and saved.";
  updateAutoplayControls();
  loadHistory();
});

document.getElementById("shutdown-btn").addEventListener("click", async () => {
  if (!confirm("Shut down the local server? This ends the app until you run 'python app.py' again.")) return;
  try {
    await api("/api/shutdown", { method: "POST" });
  } catch (err) {
    // The server may drop the connection before replying as it shuts down — that's expected, not a failure.
  }
  document.body.innerHTML = `
    <div class="shutdown-screen">
      <h1>&#9819; Server stopped</h1>
      <p>The local Chess Mind server has been shut down. You can close this tab now.</p>
      <p>Run <code>python app.py</code> again any time to start a new session.</p>
    </div>`;
});

// ── Boot up ──────────────────────────────────────────────────

renderBoard();
populatePlayerSelects();
loadHistory();
