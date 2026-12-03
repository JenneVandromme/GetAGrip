// Pop-out terminal: one console session (shell or program) in its own window. The session itself lives in the
// server, so this is just a second view; closing the window "pops it back in" to its tab in the main UI.
const $ = (id) => document.getElementById(id);
const id = new URLSearchParams(location.search).get("id");  // e.g. "t3"; this page is served by ui/termd.py
let term, fit, st = null, ready = false;

const THEME = { background: "#020b12", foreground: "#cdefff", cursor: "#00e5ff", cursorAccent: "#020b12",
  selectionBackground: "rgba(0,229,255,0.3)", black: "#06121a", red: "#ff3b4e", green: "#39ffa0", yellow: "#ffb020",
  blue: "#3aa8ff", magenta: "#c08cff", cyan: "#00e5ff", white: "#cdefff", brightBlack: "#5a8aa0",
  brightRed: "#ff7d89", brightGreen: "#7dffc4", brightYellow: "#ffd27a", brightBlue: "#7cc4ff",
  brightMagenta: "#d8b4ff", brightCyan: "#5ff6ff", brightWhite: "#ffffff" };

async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "show bad";
  setTimeout(() => (t.className = ""), 2500);
}

// keystrokes, batched and in order (same as the main UI)
let buf = "", busy = false;
function send(d) {
  buf += d;
  if (busy) return;
  busy = true;
  (async () => {
    while (buf) { const data = buf; buf = ""; await api("/api/input", { id, data }).catch(() => {}); }
    busy = false;
  })();
}

function show(s) {
  st = s;
  document.title = `G.R.I.P. · ${s.title}`;
  $("title").textContent = s.title.toUpperCase() + (s.mode && s.mode !== "local" ? ` · ${s.mode.toUpperCase()}` : "");
  $("state").textContent = s.running ? "● running" : `exited (${s.code ?? "?"})`;
  $("state").className = "st" + (s.running ? " live" : "");
  $("pop-input").classList.toggle("hidden", !!s.pty);
}

function write(text) {  // program sessions are plain text: give the terminal proper line ends
  term.write(st && !st.pty ? text.replace(/\r?\n/g, "\r\n") : text);
}

function start() {
  term = new window.Terminal({ fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace', fontSize: 13,
    cursorBlink: true, theme: THEME, scrollback: 10000 });
  fit = new window.FitAddon.FitAddon();
  term.loadAddon(fit);
  term.open($("pane"));
  term.onData((d) => { if (st?.pty) send(d); });
  term.onResize(({ cols, rows }) => { if (st?.pty) api("/api/resize", { id, cols, rows }).catch(() => {}); });
  new ResizeObserver(() => { try { fit.fit(); } catch { /* */ } }).observe($("pane"));

  const es = new EventSource(`/api/events?popout=${encodeURIComponent(id)}`);  // termd marks us as the pop-out
  es.addEventListener("hello", (e) => {
    const h = JSON.parse(e.data);
    const s = h.sessions.find((x) => x.id === id);
    term.reset();
    if (!s) { $("state").textContent = "session no longer exists"; return; }
    show(s);
    if (s.cols && s.rows) term.resize(s.cols, s.rows);  // replay at the size it was written at, then reflow to ours
    if (s.log) write(s.log);
    ready = true;
    fit.fit();
    if (s.pty) api("/api/resize", { id, cols: term.cols, rows: term.rows }).catch(() => {});
    term.scrollToBottom();
    term.focus();
  });
  es.addEventListener("out", (e) => { const m = JSON.parse(e.data); if (m.id === id && ready) write(m.data); });
  es.addEventListener("session", (e) => { const s = JSON.parse(e.data); if (s.id === id) show(s); });
  es.addEventListener("closed", (e) => { if (JSON.parse(e.data).id === id) window.close(); });
  es.addEventListener("recall", (e) => { if (JSON.parse(e.data).id === id) window.close(); });  // ⇲ in the main UI
  es.onerror = () => { $("state").textContent = "terminal service lost · retrying"; };
}

$("back").addEventListener("click", () => window.close());
$("stoparm").addEventListener("click", () => api("/api/stop_arm", {})
  .then(() => toast("STOP sent to the arm program")).catch((e) => toast(e.message)));
$("pop-input").addEventListener("submit", (e) => {
  e.preventDefault();
  api("/api/input", { id, text: $("line").value }).catch((err) => toast(err.message));
  $("line").value = "";
});

start();
