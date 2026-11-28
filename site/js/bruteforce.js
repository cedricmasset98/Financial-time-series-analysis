// Hidden way in: typing "bruteforce.exe" in the access field opens a fake desktop and a
// BruteForce-style game in which the code is entered letter by letter.
//
// The game is only another way of typing the code: the letters chosen are passed to the same
// unlock() as the normal form, and nothing is checked before the whole code has been entered
// (checking letter by letter would let anyone find the code one letter at a time).

const SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ-_";   // "_" stands for a space
const ROW = 27, ROWS_SHOWN = 7, MAX_COLS = 40, TOLERANCE = 0.32;
// each new column scrolls 10 % faster than the previous one, up to 7 symbols a second
const BASE_SPEED = 3, SPEEDUP = 1.1, MAX_SPEED = 7;
const speedOf = (k) => Math.min(MAX_SPEED, BASE_SPEED * SPEEDUP ** k);

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Opens the game in `root`. tryCode(code) → Promise<boolean>. Resolves true when the site is
// unlocked, false when the player quits.
export function runBruteForce(root, tryCode) {
  return new Promise((resolve) => {
    let raf = null, game = null;
    root.hidden = false;
    root.innerHTML = `
      <div class="hk-screen" role="dialog" aria-label="Fake desktop">
        <div class="hk-desk">
          <button type="button" class="hk-ico" data-a="pc"><span class="hk-glyph" aria-hidden="true">▣</span>My computer</button>
          <button type="button" class="hk-ico" data-a="data"><span class="hk-glyph" aria-hidden="true">▤</span>market-data.bin</button>
          <button type="button" class="hk-ico" data-a="bin"><span class="hk-glyph" aria-hidden="true">▥</span>Recycle bin</button>
        </div>
        <div class="hk-layer"></div>
        <div class="hk-task"><button type="button" class="hk-start" data-a="quit">⏻ Log off</button><span class="hk-clock"></span></div>
      </div>`;
    const screen = root.querySelector(".hk-screen"), layer = root.querySelector(".hk-layer");
    const clock = () => { root.querySelector(".hk-clock").textContent = new Date().toTimeString().slice(0, 5); };
    clock();
    const clockTimer = setInterval(clock, 10000);

    const win = (title, body, top = 48) => {
      layer.innerHTML = `<div class="hk-win" style="top:${top}px"><div class="hk-bar"><span>${esc(title)}</span>
        <button type="button" class="hk-x" data-a="close" aria-label="Close">×</button></div>${body}</div>`;
    };
    const say = (text, top = 70) => win("System", `<p class="hk-msg">${esc(text)}</p>`, top);

    function close(ok) {
      stopGame();
      clearInterval(clockTimer);
      document.removeEventListener("keydown", onKey);
      root.innerHTML = "";
      root.hidden = true;
      resolve(ok);
    }

    screen.addEventListener("click", (e) => {
      const el = e.target.closest("[data-a]");
      if (!el) return;
      const a = el.dataset.a;
      if (a === "quit") return close(false);
      if (a === "close") { stopGame(); layer.innerHTML = ""; }
      if (a === "pc") win("My computer", `<button type="button" class="hk-row" data-a="c">◫ Local disk (C:)</button>
        <button type="button" class="hk-row" data-a="j">⇌ External device (J:)</button>`);
      if (a === "c") say("Nothing useful on this disk.");
      if (a === "data") say("market-data.bin is encrypted (AES-256). Find a way in.");
      if (a === "bin") say("The recycle bin is empty.");
      if (a === "j") win("External device (J:)", `<button type="button" class="hk-row" data-a="hc">⌁ HackConnect.exe</button>
        <button type="button" class="hk-row" data-a="bf">&gt;_ BruteForce.exe</button>`, 64);
      if (a === "hc") say("HackConnect.exe: no network found.", 90);
      if (a === "bf") startGame();
      if (a === "undo") undo();
      if (a === "run") run();
      if (a === "again") startGame();
    });

    // ------------------------------------------------------------------ the game

    function stopGame() {
      if (raf) cancelAnimationFrame(raf);
      raf = null; game = null;
    }

    function startGame() {
      stopGame();
      layer.innerHTML = `
        <div class="hk-bf">
          <div class="hk-head"><span>BruteForce.exe · market-data.bin</span><span><span class="hk-speed">speed ×1.0</span> · <span class="hk-count">0 characters</span></span></div>
          <div class="hk-cols"></div>
          <p class="hk-status">Tap, or press space, when your letter is between the lines. “_” is a space.</p>
          <div class="hk-btns">
            <button type="button" data-a="undo">Undo</button>
            <button type="button" data-a="run">Run</button>
            <button type="button" data-a="close">Quit</button>
          </div>
        </div>`;
      const bf = layer.querySelector(".hk-bf");
      game = { cols: [], last: performance.now(), miss: 0, busy: false, done: false, el: bf };
      addColumn();
      bf.addEventListener("pointerdown", (e) => { if (!e.target.closest("button")) lock(); });
      raf = requestAnimationFrame(tick);
    }

    function addColumn() {
      if (game.cols.length >= MAX_COLS) return;
      const d = document.createElement("div");
      d.className = "hk-col";
      const spans = [];
      for (let k = -4; k <= 4; k++) { const s = document.createElement("span"); d.appendChild(s); spans.push(s); }
      const frame = document.createElement("div");
      frame.className = "hk-frame";
      d.appendChild(frame);
      game.el.querySelector(".hk-cols").appendChild(d);
      const sp = speedOf(game.cols.length);
      game.cols.push({ d, spans, frame, ph: Math.random() * SYMBOLS.length, sp, locked: null });
      game.el.querySelector(".hk-speed").textContent = `speed ×${(sp / BASE_SPEED).toFixed(1)}`;
    }

    const active = () => game.cols[game.cols.length - 1];
    const status = (html) => { game.el.querySelector(".hk-status").innerHTML = html; };
    const count = () => {
      const n = game.cols.filter((c) => c.locked !== null).length;
      game.el.querySelector(".hk-count").textContent = `${n} character${n === 1 ? "" : "s"}`;
    };

    function inFrame(col) {
      const i0 = Math.floor(col.ph), fr = col.ph - i0;
      return fr < 0.5 ? { idx: i0, off: fr } : { idx: i0 + 1, off: fr - 1 };
    }

    function lock() {
      if (!game || game.busy || game.done) return;
      const col = active();
      if (!col || col.locked !== null) return;
      const { idx, off } = inFrame(col);
      if (Math.abs(off) > TOLERANCE) { game.miss = performance.now(); return; }
      const n = SYMBOLS.length;
      col.locked = ((idx % n) + n) % n;
      col.ph = idx;
      count();
      addColumn();
    }

    function undo() {
      if (!game || game.busy || game.done) return;
      const locked = game.cols.filter((c) => c.locked !== null);
      if (!locked.length) return;
      const last = game.cols.pop();       // the moving column
      last.d.remove();
      active().locked = null;             // the last locked one moves again
      game.el.querySelector(".hk-speed").textContent = `speed ×${(active().sp / BASE_SPEED).toFixed(1)}`;
      count();
    }

    async function run() {
      if (!game || game.busy || game.done) return;
      const code = game.cols.filter((c) => c.locked !== null).map((c) => SYMBOLS[c.locked]).join("").replace(/_/g, " ");
      if (!code.trim()) { status("Lock at least one character first."); return; }
      game.busy = true;
      active().d.remove(); game.cols.pop();
      status("Decrypting…");
      const ok = await tryCode(code).catch(() => false);
      if (!game) return;
      game.done = true;
      for (const c of game.cols) c.d.classList.add(ok ? "ok" : "ko");
      if (ok) {
        status('<b class="hk-granted">ACCESS GRANTED</b>');
        setTimeout(() => close(true), 1100);
      } else {
        status('<b class="hk-denied">ACCESS DENIED</b><br><button type="button" data-a="again">Restart</button>');
      }
    }

    function tick(now) {
      if (!game) return;
      const dt = Math.min(0.1, (now - game.last) / 1000), n = SYMBOLS.length;
      game.last = now;
      const missed = now - game.miss < 250;
      for (const col of game.cols) {
        const locked = col.locked !== null, isActive = col === active() && !game.done && !game.busy;
        if (!locked && !game.done && !game.busy) col.ph += col.sp * dt;
        const i0 = Math.floor(col.ph), fr = locked ? 0 : col.ph - i0;
        col.spans.forEach((s, j) => {
          const k = j - 4;
          s.textContent = SYMBOLS[(((i0 - k) % n) + n) % n];
          s.style.transform = `translateY(${(Math.floor(ROWS_SHOWN / 2) + k + fr) * ROW}px)`;
          s.className = locked && k === 0 ? "on" : "";
        });
        col.d.classList.toggle("active", isActive);
        col.d.classList.toggle("miss", isActive && missed);
        col.d.classList.toggle("locked", locked);
        if (isActive) { const f = inFrame(col); col.d.dataset.cur = SYMBOLS[((f.idx % n) + n) % n]; col.d.dataset.off = f.off.toFixed(3); }
      }
      raf = requestAnimationFrame(tick);
    }

    function onKey(e) {
      if (e.key === "Escape") { e.preventDefault(); return game ? (stopGame(), layer.innerHTML = "") : close(false); }
      if (!game) return;
      if (e.code === "Space") { e.preventDefault(); lock(); }
      else if (e.key === "Enter") { e.preventDefault(); run(); }
      else if (e.key === "Backspace") { e.preventDefault(); undo(); }
    }
    document.addEventListener("keydown", onKey);
    root.querySelector(".hk-ico").focus();
  });
}
