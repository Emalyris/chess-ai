// ─────────────────────────────────────────────────────────────
// WHAT THIS FILE DOES:
// The "check" and "checkmate" animations, shared by all three boards
// (play, review, tournament), so they look the same everywhere.
//
//   CHECK     — the king's square glows red and pulses, the king gives
//               a small nervous shake, and a brass "Check" plaque drops
//               in over the board for a moment.
//   CHECKMATE — the king's square turns deep red, the king topples over
//               (like a player tipping their king to resign), the board
//               dims, and a card shows the winner and how many moves the
//               win took — the fewer moves, the sharper the win.
//
// The board files only call BoardFX.show(...) and BoardFX.clear(...).
// All the looks live in board-effects.css.
// ─────────────────────────────────────────────────────────────

const BoardFX = (() => {
  // Finds the square of the king of the side TO MOVE (the side in check)
  // by reading the FEN text, e.g. "e1". Returns null if no king is found.
  function kingSquareToMove(fen) {
    const [placement, sideToMove] = fen.split(" ");
    const kingLetter = sideToMove === "w" ? "K" : "k";
    const rows = placement.split("/");
    for (let rowIndex = 0; rowIndex < 8; rowIndex++) {
      let file = 0;
      for (const ch of rows[rowIndex]) {
        if (/\d/.test(ch)) { file += Number(ch); continue; }
        if (ch === kingLetter) return "abcdefgh"[file] + (8 - rowIndex);
        file += 1;
      }
    }
    return null;
  }

  // How many full moves the winner needed. After White mates, the FEN move
  // counter still shows that move; after Black mates, it has already gone up by one.
  function movesToWin(fen) {
    const parts = fen.split(" ");
    const fullMove = Number(parts[5] || 1);
    return parts[1] === "w" ? fullMove - 1 : fullMove;
  }

  // Removes every effect from a board (call before drawing a new position).
  function clear(wrapEl) {
    if (!wrapEl) return;
    wrapEl.querySelectorAll(".fx-plaque, .fx-mate-card").forEach((el) => el.remove());
    wrapEl.classList.remove("fx-dimmed");
    wrapEl.querySelectorAll(".fx-check, .fx-mated").forEach((el) => el.classList.remove("fx-check", "fx-mated", "fx-animate"));
  }

  // Marks the king's square. `animate` = false only re-applies the glow
  // (for example after the board is redrawn when you click a piece).
  function markKing(wrapEl, fen, kind, animate) {
    const square = kingSquareToMove(fen);
    const squareEl = square && wrapEl.querySelector(`[data-square="${square}"]`);
    if (!squareEl) return;
    squareEl.classList.add(kind === "mate" ? "fx-mated" : "fx-check");
    if (animate) squareEl.classList.add("fx-animate");
  }

  function dropPlaque(wrapEl, text) {
    const plaque = document.createElement("div");
    plaque.className = "fx-plaque";
    plaque.textContent = text;
    wrapEl.appendChild(plaque);
    setTimeout(() => plaque.remove(), 1600);
  }

  // Builds the winner card. `options.autoHideMs` hides it again (used by the tournament).
  function showMateCard(wrapEl, fen, winnerName, options) {
    const loserIsWhite = fen.split(" ")[1] === "w";
    const moves = movesToWin(fen);
    const card = document.createElement("div");
    card.className = "fx-mate-card";
    card.setAttribute("role", "status");
    card.innerHTML = `
      <div class="fx-crown-wrap"><span class="fx-rays" aria-hidden="true"></span><span class="fx-crown" aria-hidden="true">${loserIsWhite ? "♛" : "♕"}</span></div>
      <h3 class="fx-mate-title">Checkmate</h3>
      <p class="fx-mate-winner"></p>
      <p class="fx-mate-moves">in ${moves} move${moves === 1 ? "" : "s"}</p>
      <button type="button" class="fx-mate-close">Show board</button>`;
    // textContent (not innerHTML) so a model's file name can never inject HTML.
    card.querySelector(".fx-mate-winner").textContent = `${winnerName || (loserIsWhite ? "Black" : "White")} wins`;
    card.querySelector(".fx-mate-close").addEventListener("click", () => {
      card.remove();
      wrapEl.classList.remove("fx-dimmed");
    });
    wrapEl.classList.add("fx-dimmed");
    wrapEl.appendChild(card);
    if (options && options.autoHideMs) {
      setTimeout(() => { card.remove(); wrapEl.classList.remove("fx-dimmed"); }, options.autoHideMs);
    }
  }

  // The one call the boards use.
  //   kind: "check" | "mate" | "none"
  //   options: { winnerName, animate (default true), card (default true), autoHideMs }
  function show(wrapEl, fen, kind, options = {}) {
    if (!wrapEl || kind === "none") return;
    const animate = options.animate !== false;
    markKing(wrapEl, fen, kind, animate);
    if (!animate) return;
    if (kind === "check") dropPlaque(wrapEl, "Check");
    if (kind === "mate" && options.card !== false) {
      // Let the king fall first, then bring in the card.
      setTimeout(() => showMateCard(wrapEl, fen, options.winnerName, options), 650);
    }
  }

  return { show, clear, kingSquareToMove, movesToWin };
})();
