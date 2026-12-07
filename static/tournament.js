// ─────────────────────────────────────────────────────────────
// WHAT THIS FILE DOES:
// Powers the tournament page. Instead of submitting settings and
// waiting for one final answer, this opens a live stream (Server-Sent
// Events) to the server and updates the board, move ticker, and
// scoreboard the instant each event arrives — so you watch the games
// happen instead of just seeing a final report.
// ─────────────────────────────────────────────────────────────

const PIECE_GLYPHS = {
  K: "\u2654", Q: "\u2655", R: "\u2656", B: "\u2657", N: "\u2658", P: "\u2659",
  k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F",
};

const liveBoardEl = document.getElementById("live-board");
const liveGamePanel = document.getElementById("live-game-panel");
const liveGameHeading = document.getElementById("live-game-heading");
const moveTickerEl = document.getElementById("move-ticker");
const resultsPanel = document.getElementById("results-panel");
const resultsTable = document.getElementById("results-table");
const resultsChart = document.getElementById("results-chart");

let activeSource = null;

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request to ${path} failed`);
  return body;
}

async function loadPlayers() {
  const players = await api("/api/tournament/players");
  const list = document.getElementById("player-checklist");
  list.innerHTML = "";

  if (players.length < 2) {
    list.innerHTML = `<li class="empty-hint">You need at least 2 players — train a model (train.py) or add a checkpoint to models/.</li>`;
    return;
  }

  for (const player of players) {
    const li = document.createElement("li");
    li.innerHTML = `
      <label class="player-check">
        <input type="checkbox" value="${player.id}" checked />
        <span>${player.label}</span>
      </label>`;
    list.appendChild(li);
  }
}

function selectedPlayers() {
  return [...document.querySelectorAll("#player-checklist input:checked")].map((cb) => cb.value);
}

// ── Live board (read-only, same drawing approach as the review page) ──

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

function renderLiveBoard(fen) {
  const grid = parseFen(fen);
  liveBoardEl.innerHTML = "";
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
      liveBoardEl.appendChild(squareEl);
    }
  }
}

function addTickerLine(text, kind) {
  const li = document.createElement("li");
  li.className = `ticker-line ${kind || ""}`;
  li.textContent = text;
  moveTickerEl.prepend(li);
  // Keep the ticker from growing forever — only the recent lines matter.
  while (moveTickerEl.children.length > 40) moveTickerEl.removeChild(moveTickerEl.lastChild);
}

// ── Live scoreboard ──────────────────────────────────────────

function renderScoreboard(stats) {
  resultsPanel.hidden = false;
  const rows = stats.map((s, index) => `
    <tr>
      <td>${index === 0 && s.games > 0 ? "\u{1F451} " : ""}${s.label}</td>
      <td>${s.games}</td>
      <td>${s.wins}</td>
      <td>${s.draws}</td>
      <td>${s.losses}</td>
      <td>${s.score_percent}%</td>
    </tr>`).join("");
  resultsTable.innerHTML = `
    <tr><th>Player</th><th>Games</th><th>Wins</th><th>Draws</th><th>Losses</th><th>Score %</th></tr>
    ${rows}`;
}

// ── Running the tournament live ───────────────────────────────

function runTournament() {
  const players = selectedPlayers();
  if (players.length < 2) {
    alert("Pick at least 2 players first.");
    return;
  }

  if (activeSource) activeSource.close();

  const runBtn = document.getElementById("run-tournament-btn");
  const statusEl = document.getElementById("tournament-status");
  runBtn.disabled = true;
  statusEl.className = "status-line thinking";
  statusEl.textContent = "Connecting";

  liveGamePanel.hidden = false;
  moveTickerEl.innerHTML = "";
  resultsPanel.hidden = true;
  resultsChart.removeAttribute("src");

  const params = new URLSearchParams({
    players: players.join(","),
    games_per_pairing: document.getElementById("games-per-pairing").value,
    max_plies: document.getElementById("max-plies").value,
    style: document.getElementById("tournament-style").value,
  });

  const source = new EventSource(`/api/tournament/stream?${params.toString()}`);
  activeSource = source;

  source.addEventListener("tournament_start", (event) => {
    const data = JSON.parse(event.data);
    statusEl.className = "status-line";
    statusEl.textContent = `Running ${data.total_games} games between ${data.players.join(", ")}...`;
  });

  source.addEventListener("game_start", (event) => {
    const data = JSON.parse(event.data);
    liveGameHeading.textContent = `Game ${data.game_index} of ${data.total_games} — ${data.white} (White) vs ${data.black} (Black)`;
    BoardFX.clear(liveBoardEl.parentElement);
    renderLiveBoard("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    addTickerLine(`\u25B6 Game ${data.game_index}: ${data.white} vs ${data.black}`, "game-marker");
  });

  source.addEventListener("move", (event) => {
    const data = JSON.parse(event.data);
    const wrapEl = liveBoardEl.parentElement;
    BoardFX.clear(wrapEl);
    renderLiveBoard(data.fen);
    const kind = data.is_checkmate ? "mate" : data.is_check ? "check" : "none";
    BoardFX.show(wrapEl, data.fen, kind, { winnerName: data.mover, autoHideMs: 2600 });
    addTickerLine(`${data.mover}: ${data.san}`);
  });

  source.addEventListener("game_end", (event) => {
    const data = JSON.parse(event.data);
    const summary = data.result === "1/2-1/2" ? "Draw" : `${data.result === "1-0" ? data.white : data.black} wins`;
    addTickerLine(`\u25A0 ${summary} (${data.reason})`, "game-result");
  });

  source.addEventListener("stats_update", (event) => {
    renderScoreboard(JSON.parse(event.data).stats);
  });

  source.addEventListener("chart_ready", (event) => {
    resultsChart.src = JSON.parse(event.data).chart_url;
    statusEl.textContent = "Done.";
    runBtn.disabled = false;
    source.close();
    activeSource = null;
  });

  source.onerror = () => {
    if (activeSource !== source) return; // already closed cleanly, ignore the resulting error event
    statusEl.textContent = "Connection to the server was lost.";
    runBtn.disabled = false;
    source.close();
    activeSource = null;
  };
}

document.getElementById("run-tournament-btn").addEventListener("click", runTournament);

loadPlayers();
