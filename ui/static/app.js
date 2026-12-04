// G.R.I.P. control UI. Talks to ui/server.py: GET /api/*, POST /api/run|stop|stdin|ip, SSE /api/events.
import * as THREE from "/vendor/three/three.module.min.js";
import { OrbitControls } from "/vendor/three/OrbitControls.js";
import { createAudioEngine } from "/audio.js";

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem("grip." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("grip." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

const state = {
  programs: [], prog: null, variant: 0, mode: store.get("mode", "sim"),
  proc: { running: false }, limits: null, extra: store.get("extra", {}), lastPose: null,
  simObj: store.get("simObj", "onderleggertje"), clickMode: store.get("clickMode", "spawn"),
};

// ------------------------------------------------------------------------------------------- boot
const BOOT = ["INITIALIZING G.R.I.P. CORE", "LINKING MUJOCO DIGITAL TWIN", "CALIBRATING FAIRINO FR3 KINEMATICS",
  "HALBERD GRIPPER INTERFACE", "HAND-TRACKING SUBSYSTEMS", "SAFETY INTERLOCKS ARMED", "ALL SYSTEMS NOMINAL"];
async function boot() {
  const log = $("boot-log");
  if (location.search.includes("noboot") || store.get("booted", 0) > Date.now() - 600_000) { $("boot").classList.add("done"); return; }
  for (const line of BOOT) {
    log.textContent += `> ${line} `;
    await new Promise((r) => setTimeout(r, 110));
    log.textContent += line === BOOT.at(-1) ? "\n" : ".... OK\n";
  }
  await new Promise((r) => setTimeout(r, 250));
  $("boot").classList.add("done");
  store.set("booted", Date.now());
}

// ------------------------------------------------------------------------------------------- toast
let toastTimer;
function toast(msg, bad = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "show" + (bad ? " bad" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = bad ? "bad" : ""), 3200);
}

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// --------------------------------------------------------------------------------------- header
function tickClock() {
  const d = new Date();
  $("clock-time").textContent = d.toLocaleTimeString([], { hour12: false });
  $("clock-date").textContent = d.toLocaleDateString([], { weekday: "short", day: "2-digit", month: "short" }).toUpperCase();
  if (state.proc.running) {
    const s = Math.floor(Date.now() / 1000 - state.proc.t0);
    $("active-text").textContent = `ACTIVE · ${state.proc.title.toUpperCase()} · ${state.proc.mode.toUpperCase()} · ` +
      `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }
}

async function loadInfo() {
  const i = await api("/api/info");
  if (i.termd_url) termdUrl = i.termd_url;
  const chips = [["OS", i.os], ["PY", i.python], ["BRANCH", `${i.branch}@${i.commit}${i.dirty ? "*" : ""}`],
    ["TWIN", i.model === "ok" ? "ONLINE" : "OFFLINE"]];
  $("sys-chips").innerHTML = chips.map(([k, v]) =>
    `<span class="chip ${k === "TWIN" && v !== "ONLINE" ? "warn" : ""}">${k} <b>${esc(v)}</b></span>`).join("");
}

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------------------------- programs
function tags(p, v) {
  const t = [];
  if (p.robot) t.push(`<span class="tag arm">ARM</span>`);
  if (p.camera) t.push(`<span class="tag cam">CAM</span>`);
  if (p.input) t.push(`<span class="tag input">INPUT</span>`);
  if (v ? (v.moves ?? p.moves) : p.moves) t.push(`<span class="tag moves">MOVES</span>`);
  return t.join("");
}

function renderPrograms() {
  const byCat = {};
  state.programs.forEach((p) => (byCat[p.category] ||= []).push(p));
  $("prog-count").textContent = state.programs.length;
  $("prog-list").innerHTML = Object.entries(byCat).map(([cat, ps]) =>
    `<div class="cat">${esc(cat.toUpperCase())}</div>` + ps.map((p) =>
      `<button class="prog" data-id="${p.id}"><div class="p-title">${esc(p.title)}</div><div class="p-tags">${tags(p)}</div></button>`).join("")
  ).join("");
  document.querySelectorAll(".prog").forEach((b) => b.addEventListener("click", () => select(b.dataset.id)));
}

function select(id) {
  const p = state.programs.find((x) => x.id === id) || state.programs[0];
  if (!p) return;
  state.prog = p;
  state.variant = Math.min(store.get("variant." + p.id, 0), p.variants.length - 1);
  store.set("prog", p.id);
  document.querySelectorAll(".prog").forEach((b) => b.classList.toggle("sel", b.dataset.id === p.id));
  $("pd-title").textContent = p.title;
  $("pd-about").textContent = p.about || "";
  $("pd-extra").value = state.extra[p.id] || "";
  $("pd-extra").placeholder = p.placeholder || "extra command-line arguments";
  $("pd-pose-row").classList.toggle("hidden", !p.pose_arg);
  renderVariants();
  refreshStatus();
}

function renderVariants() {
  const p = state.prog;
  $("pd-variants").innerHTML = p.variants.map((v, i) =>
    `<button data-i="${i}" class="${i === state.variant ? "on" : ""} ${(v.moves ?? p.moves) ? "moves" : ""}">${esc(v.label)}</button>`).join("");
  $("pd-variants").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    state.variant = +b.dataset.i;
    store.set("variant." + p.id, state.variant);
    renderVariants();
  }));
  $("pd-tags").innerHTML = tags(p, p.variants[state.variant]);
  updateCmd();
}

function currentCmd() {
  const p = state.prog;
  if (!p) return "";
  const v = p.variants[state.variant];
  const pose = $("pd-pose").value.trim() || "demo";
  const args = v.args.map((a) => a.replace("{pose}", pose));
  if (p.robot) args.push(...(state.mode === "sim" ? ["--sim"] : ["--ip", $("ip").value.trim()]));
  const extra = $("pd-extra").value.trim();
  return ["python", p.module ? `-m ${p.module}` : p.script, ...args, extra].filter(Boolean).join(" ");
}
function updateCmd() {
  $("pd-cmd").textContent = currentCmd();
  const real = state.mode === "real" && state.prog?.robot;
  $("run").classList.toggle("real", !!real);
  $("run").querySelector("span").textContent = real ? "ENGAGE ROBOT" : "ENGAGE";
}

// ----------------------------------------------------------------------------------------- mode
function setMode(m) {
  state.mode = m;
  store.set("mode", m);
  document.querySelectorAll("#mode-switch button").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("sim-hud")?.classList.toggle("hidden", m !== "sim");
  updateCmd();
}

// ------------------------------------------------------------------------------------------ run
const robotSession = () => Object.values(sessions).find((x) => x.st.kind === "program" && x.st.running && x.st.robot);

async function run() {
  const p = state.prog;
  if (!p) return;
  if (p.robot && robotSession()) { toast(`'${robotSession().st.title}' is driving the arm: stop it first`, true); return; }
  const v = p.variants[state.variant];
  if (p.robot && state.mode === "real") {
    const ok = await confirmReal(`${p.title} · ${v.label} on the REAL Fairino at ${$("ip").value.trim()}.` +
      ((v.moves ?? p.moves) ? " This protocol MOVES the arm." : " This protocol may switch modes / drag mode."));
    if (!ok) return;
  }
  try {
    const r = await api("/api/run", { program: p.id, variant: state.variant, mode: state.mode, ip: $("ip").value.trim(),
      extra: $("pd-extra").value, pose: $("pd-pose").value });
    pendingFocus = r.id;
    if (sessions[r.id]) activate(r.id);
  } catch (e) { toast(e.message, true); }
}

function confirmReal(text) {
  return new Promise((resolve) => {
    $("modal-text").textContent = text;
    $("chk-estop").checked = $("chk-area").checked = false;
    $("modal-ok").disabled = true;
    $("modal").classList.remove("hidden");
    const upd = () => ($("modal-ok").disabled = !($("chk-estop").checked && $("chk-area").checked));
    $("chk-estop").onchange = $("chk-area").onchange = upd;
    const done = (v) => { $("modal").classList.add("hidden"); resolve(v); };
    $("modal-ok").onclick = () => done(true);
    $("modal-cancel").onclick = () => done(false);
  });
}

async function stop() {  // STOP / Esc: the arm program first, else the active program tab
  const r = robotSession();
  const a = sessions[activeId];
  const target = r || (a && a.st.kind === "program" && a.st.running ? a : null);
  if (!target) return;
  await api("/api/stop", { id: target.st.id }).catch((e) => toast(e.message, true));
  toast(`STOP sent to ${target.st.title}: cleaning up`, true);
}

function refreshStatus() {
  const r = robotSession();
  state.proc = r ? { running: true, ...r.st } : { running: false };
  const a = $("active");
  a.className = "active" + (r ? " live" : " idle") + (r && r.st.mode === "real" ? " real" : "");
  const running = Object.values(sessions).filter((x) => x.st.running);
  if (!r) $("active-text").textContent = running.length ? `STANDBY · ${running.length} session${running.length > 1 ? "s" : ""} running` : "STANDBY";
  const activeProg = sessions[activeId]?.st.kind === "program" && sessions[activeId].st.running;
  $("stop").disabled = !(r || activeProg);
  $("run").disabled = !!(state.prog?.robot && r);
  const runningProgs = new Set(running.filter((x) => x.st.kind === "program").map((x) => x.st.program));
  document.querySelectorAll(".prog").forEach((b) => b.classList.toggle("running", runningProgs.has(b.dataset.id)));
  tickClock();
}

// ------------------------------------------------------------------------------------ console tabs
const sessions = {};  // id -> { st, tab, pane, log?, cur, overwrite, term?, fit? }
let activeId = null, pendingFocus = null;
const MAX_LINES = 4000;
const XTERM_THEME = { background: "#020b12", foreground: "#cdefff", cursor: "#00e5ff", cursorAccent: "#020b12",
  selectionBackground: "rgba(0,229,255,0.3)", black: "#06121a", red: "#ff3b4e", green: "#39ffa0", yellow: "#ffb020",
  blue: "#3aa8ff", magenta: "#c08cff", cyan: "#00e5ff", white: "#cdefff", brightBlack: "#5a8aa0",
  brightRed: "#ff7d89", brightGreen: "#7dffc4", brightYellow: "#ffd27a", brightBlue: "#7cc4ff",
  brightMagenta: "#d8b4ff", brightCyan: "#5ff6ff", brightWhite: "#ffffff" };

function classify(text, kind) {
  if (kind !== "out") return kind;
  if (/Traceback|Error|ERROR|!!|WARNING|refused|FAULT|NOT moving|Would NOT|failed/.test(text)) return "err";
  if (/\bOK\b|ready|Done\.|Back in manual|handshake!|auto-confirmed/.test(text)) return "ok";
  if (/\| INFO +\|/.test(text)) return "info";
  return "";
}

function ensureSession(st) {
  let x = sessions[st.id];
  if (!x) {
    x = sessions[st.id] = { st, cur: null, overwrite: false };
    x.tab = document.createElement("button");
    x.tab.className = "tab";
    x.tab.innerHTML = `<span class="tdot"></span><span class="tname"></span>` +
      `<span class="tpop" title="pop out into its own window">⧉</span><span class="tclose" title="close">×</span>`;
    x.tab.addEventListener("click", (e) => {
      if (e.target.classList.contains("tclose")) { e.stopPropagation(); closeSession(st.id); }
      else if (e.target.classList.contains("tpop")) { e.stopPropagation(); x.popped ? popIn(st.id) : popOut(st.id); }
      else activate(st.id);
    });
    $("tabs").appendChild(x.tab);
    x.pane = document.createElement("div");
    x.pane.className = "pane";
    $("panes").appendChild(x.pane);
    const note = document.createElement("div");
    note.className = "popnote";
    note.innerHTML = `<div class="pn-icon">⧉</div><div>This terminal is <b>popped out</b> into its own window.<br>` +
      `It keeps running there, even while the UI server is stopped.</div><div class="pn-actions"><button class="mini pn-show">SHOW WINDOW</button>` +
      `<button class="mini pn-back">⇲ POP BACK IN</button></div>`;
    note.querySelector(".pn-back").addEventListener("click", () => popIn(st.id));
    note.querySelector(".pn-show").addEventListener("click", () => popOut(st.id));
    x.pane.appendChild(note);
    if (st.pty && window.Terminal) {
      x.term = new window.Terminal({ fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace', fontSize: 12.5,
        cursorBlink: true, theme: XTERM_THEME, scrollback: 5000, allowProposedApi: false });
      x.fit = new window.FitAddon.FitAddon();
      x.term.loadAddon(x.fit);
      x.term.open(x.pane);
      if (st.cols && st.rows) x.term.resize(st.cols, st.rows);  // replay history at the size it was written at
      x.term.onData((d) => queueInput(st.id, d));
      // while popped out the pop-out owns the size: never resize the PTY from here then
      x.term.onResize(({ cols, rows }) => { if (!x.popped) api("/api/resize", { id: st.id, cols, rows }).catch(() => {}); });
      new ResizeObserver(() => { if (x.pane.offsetParent && !x.popped) try { x.fit.fit(); } catch { /* hidden */ } }).observe(x.pane);
    } else {
      x.log = document.createElement("div");
      x.log.className = "log";
      x.pane.appendChild(x.log);
    }
  }
  x.st = st;
  x.tab.classList.toggle("shell", st.kind === "shell");
  if ("popped" in st) setPopped(st.id, st.popped);
  x.tab.querySelector(".tname").textContent = st.kind === "shell" ? `⌁ ${st.title}` : `${st.title}${st.mode && st.mode !== "local" ? " · " + st.mode.toUpperCase() : ""}`;
  x.tab.classList.toggle("running", st.running);
  x.tab.classList.toggle("real", st.running && st.mode === "real");
  x.tab.title = st.cmd || st.title;
  if (activeId === null || pendingFocus === st.id) { pendingFocus = null; activate(st.id); }
  return x;
}

function activate(id) {
  activeId = id;
  for (const [k, x] of Object.entries(sessions)) {
    const on = String(k) === String(id);
    x.tab.classList.toggle("on", on);
    x.pane.classList.toggle("on", on);
    if (on && x.term && !x.popped) refit(x, true);
  }
  const x = sessions[id];
  $("stdin-form").classList.toggle("hidden", !x || !!x.term);
  refreshStatus();
}

// ---------------------------------------------------------------------------------- pop-out windows
// A popped-out terminal is the same server session shown in term.html; this tab shows a placeholder meanwhile
// (one terminal size: the pop-out owns it). Closing the pop-out window (or ⇲) puts it back in its tab.
// Shell tabs live in ui/termd.py (outlives this UI server). A pop-out window is loaded from termd itself, so it
// keeps working while the UI server is down; termd tells us (via the server) which shells are popped out.
const popWins = {};
let termdUrl = "http://127.0.0.1:8766";
function setPopped(id, on) {
  const x = sessions[id];
  if (!x || !!x.popped === !!on) return;
  x.popped = !!on;
  x.pane.classList.toggle("popped", x.popped);
  x.tab.classList.toggle("popped", x.popped);
  if (!x.popped && x.term) refit(x, true);  // back home: reflow to our size, the app redraws (SIGWINCH)
}
// Fit a terminal to its pane, tell the PTY, keep the view at the bottom; again once the layout has settled.
function refit(x, focus = false) {
  if (!x?.term || x.popped) return;
  const go = () => {
    if (!x.pane.offsetParent) return;
    try { x.fit.fit(); } catch { return; }
    api("/api/resize", { id: x.st.id, cols: x.term.cols, rows: x.term.rows }).catch(() => {});
    x.term.scrollToBottom();
  };
  go();
  setTimeout(go, 120);
  setTimeout(() => { go(); if (focus && String(activeId) === String(x.st.id)) x.term.focus(); }, 350);
}

function popOut(id) {
  const w = popWins[id] && !popWins[id].closed ? popWins[id]
    : window.open(`${termdUrl}/term.html?id=${encodeURIComponent(id)}`, `grip-term-${id}`, "popup=yes,width=980,height=640");
  if (!w) return toast("the browser blocked the pop-up window: allow pop-ups for this page", true);
  popWins[id] = w;
  w.focus();
  setPopped(id, true);
}
function popIn(id) {
  api("/api/recall", { id }).catch(() => {});  // the pop-out closes itself (works in normal browsers) ...
  try {  // ... and we close it too: we opened it. After a reload of this page, find it again by its window name.
    const w = popWins[id] && !popWins[id].closed ? popWins[id] : window.open("", `grip-term-${id}`);
    w?.close();
  } catch { /* */ }
  delete popWins[id];
  setTimeout(() => setPopped(id, false), 400);  // in case the window was already gone
}

async function closeSession(id) {
  const x = sessions[id];
  if (x?.st.running && x.st.kind === "program" && !confirm(`${x.st.title} is still running. Stop it and close the tab?`)) return;
  api("/api/close", { id }).catch((e) => toast(e.message, true));
}

function removeSession(id) {
  const x = sessions[id];
  if (!x) return;
  x.term?.dispose();
  x.tab.remove();
  x.pane.remove();
  delete sessions[id];
  if (String(activeId) === String(id)) { activeId = null; const ids = Object.keys(sessions); if (ids.length) activate(ids.at(-1)); }
  refreshStatus();
}

function newLine(x) {
  x.cur = document.createElement("div");
  x.log.appendChild(x.cur);
  while (x.log.childElementCount > MAX_LINES) x.log.firstChild.remove();
}

function output(id, text, kind = "out") {
  const x = sessions[id];
  if (!x) return;
  if (x.term) { x.term.write(text); return; }
  const el = x.log;
  const stick = el.scrollTop + el.clientHeight >= el.scrollHeight - 30;
  if (!x.cur) newLine(x);
  for (const part of text.split(/(\r\n|\n|\r)/)) {
    if (part === "\n" || part === "\r\n") { newLine(x); x.overwrite = false; }
    else if (part === "\r") x.overwrite = true;
    else if (part) {
      if (x.overwrite) { x.cur.textContent = ""; x.overwrite = false; }
      const s = document.createElement("span");
      const c = classify(x.cur.textContent + part, kind);
      if (c) s.className = c;
      s.textContent = part;
      x.cur.appendChild(s);
    }
  }
  if (stick) el.scrollTop = el.scrollHeight;
}

// keystrokes for a PTY: batched, strictly in order
const inq = {};
function queueInput(id, d) {
  const q = (inq[id] ||= { buf: "", busy: false });
  q.buf += d;
  if (q.busy) return;
  q.busy = true;
  (async () => {
    while (q.buf) {
      const data = q.buf;
      q.buf = "";
      await api("/api/input", { id, data }).catch(() => {});
    }
    q.busy = false;
  })();
}

async function sendInput(text) {
  const x = sessions[activeId];
  if (!x) return toast("no console tab open", true);
  if (x.term) return queueInput(x.st.id, text + "\r");
  try { await api("/api/input", { id: x.st.id, text }); } catch (e) { toast(e.message, true); }
}

async function newShell() {
  const p = $("panes").getBoundingClientRect();
  const cols = Math.max(40, Math.floor((p.width - 20) / 7.6)), rows = Math.max(8, Math.floor((p.height - 10) / 17));
  try { const r = await api("/api/shell", { cols, rows }); pendingFocus = r.id; if (sessions[r.id]) activate(r.id); }
  catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------------------------ telemetry
const STATES = { 1: "STOPPED", 2: "MOVING", 3: "PAUSED", 4: "DRAG" };
const fmt = (v, d = 1) => (v == null ? "---" : (+v).toFixed(d));

function buildJoints(limits) {
  $("joints").innerHTML = limits.map((_, i) =>
    `<div class="joint" id="j${i}"><span class="jn">J${i + 1}</span><div class="jbar"><span class="zero"></span><i></i></div><span class="jv">---</span></div>`).join("");
  limits.forEach(([lo, hi], i) => {
    const z = $(`j${i}`).querySelector(".zero");
    z.style.left = `${((0 - lo) / (hi - lo)) * 100}%`;
  });
}

function onPose(f) {
  state.lastPose = f;
  const b = $("src-badge");
  b.className = "src " + f.src;
  b.textContent = { idle: "IDLE · NO TELEMETRY", sim: "LIVE · SIMULATION", real: "LIVE · REAL ROBOT" }[f.src] || f.src;
  $("hz").textContent = `${fmt(f.hz)} Hz`;
  $("ctl-mode").textContent = f.mode == null ? "--" : f.mode === 0 ? "AUTOMATIC" : "MANUAL";
  $("ctl-state").textContent = f.state == null ? "--" : STATES[f.state] || f.state;
  const fault = f.fault && (f.fault[0] || f.fault[1]);
  $("ctl-fault").textContent = f.fault ? `(${f.fault.join(", ")})` : "--";
  $("ctl-fault").classList.toggle("bad", !!fault);
  if (f.tcp) ["x", "y", "z"].forEach((k, i) => ($(`tcp-${k}`).textContent = `${fmt(f.tcp[i], 1)} mm`));
  if (state.limits) f.q.forEach((q, i) => {
    const [lo, hi] = state.limits[i];
    const el = $(`j${i}`);
    el.querySelector("i").style.left = `${Math.min(100, Math.max(0, ((q - lo) / (hi - lo)) * 100))}%`;
    el.querySelector(".jv").textContent = `${q.toFixed(1)}°`;
    el.classList.toggle("near", q < lo + 10 || q > hi - 10);
  });
  $("f-left").style.width = `${f.fingers?.left ?? 0}%`;
  $("f-right").style.width = `${f.fingers?.right ?? 0}%`;
  if ($("sl-left") && !document.activeElement?.id?.startsWith("sl-")) {
    $("sl-left").value = Math.round(f.fingers?.left ?? 0);
    $("sl-right").value = Math.round(f.fingers?.right ?? 0);
  }
  updateGripperTelemetry(f.gripper_sensors, f.grasped);
  if ($("obj-count")) $("obj-count").textContent = Object.keys(f.objects || {}).length;
  scene3d.update(f);
}

// ----------------------------------------------------------------------------- bus cockpit & sensors
const audio = createAudioEngine(store);
const PHASE_ORDER = ["wait_start", "scan_table", "set_table", "interactive", "cleanup", "done"];
const sparkHistory = { pres: [], tof: [] };

function updateGripperTelemetry(sensors, grasped) {
  const gb = $("grasp-badge");
  if (gb) {
    gb.textContent = grasped ? "GRASPED" : "OPEN";
    gb.classList.toggle("held", !!grasped);
  }
  if (!sensors || typeof sensors !== "object") return;
  const tof = sensors.tof;
  const pres = sensors.pressure;
  if ($("s-tof")) $("s-tof").textContent = (tof != null && tof >= 0) ? `${Math.round(tof)} mm` : "--";
  if ($("s-pres")) $("s-pres").textContent = pres != null ? `${Number(pres).toFixed(2)} V` : "--";
  if (pres != null) { sparkHistory.pres.push(Number(pres)); if (sparkHistory.pres.length > 60) sparkHistory.pres.shift(); }
  if (tof != null && tof >= 0) { sparkHistory.tof.push(Math.min(250, Number(tof))); if (sparkHistory.tof.length > 60) sparkHistory.tof.shift(); }
  drawSparkline();
}

function drawSparkline() {
  const cv = $("sensor-spark");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const drawSeries = (arr, lo, hi, color) => {
    if (arr.length < 2) return;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    arr.forEach((v, i) => {
      const x = (i / Math.max(arr.length - 1, 1)) * w;
      const y = h - 3 - ((Math.min(hi, Math.max(lo, v)) - lo) / Math.max(hi - lo, 1e-6)) * (h - 6);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawSeries(sparkHistory.pres, 0.0, 3.6, "#39ffa0");
  drawSeries(sparkHistory.tof, 0.0, 250.0, "#00e5ff");
}

function onBus(b) {
  if (!b) return;
  $("np-bus")?.classList.toggle("up", !!b.bus_online);
  $("np-vis")?.classList.toggle("up", !!b.nodes?.perception);
  $("np-grp")?.classList.toggle("up", !!b.nodes?.gripper);
  const phase = b.phase || "idle";
  const idx = PHASE_ORDER.indexOf(phase);
  document.querySelectorAll("#phase-steps span").forEach((el, i) => {
    el.classList.toggle("active", el.dataset.p === phase);
    el.classList.toggle("done", idx >= 0 && i < idx);
  });
  if ($("phase-prompt")) {
    $("phase-prompt").textContent = b.prompt || (b.bus_online ? `PHASE · ${phase.toUpperCase()}` : "STANDBY · IPC BUS IDLE");
  }
  const gb = $("phase-gesture");
  if (gb) {
    if (b.gesture?.pose) {
      gb.textContent = String(b.gesture.pose).toUpperCase().replace("_", " ");
      gb.classList.remove("hidden");
    } else {
      gb.classList.add("hidden");
    }
  }
  if (b.gripper) updateGripperTelemetry(b.gripper.sensors, b.gripper.grasped);
  audio.onBusState(b);
}

function onLink(l) {
  const el = $("link");
  el.className = "link " + (l.reachable ? "up" : "down");
  el.textContent = l.reachable ? `● ONLINE ${l.ms} ms` : "○ OFFLINE";
  el.title = `${l.ip}:20003 ${l.reachable ? "reachable" : "not reachable"}`;
}

function connectEvents() {
  const es = new EventSource("/api/events");
  es.addEventListener("hello", (e) => {
    const h = JSON.parse(e.data);
    Object.keys(sessions).forEach(removeSession);
    for (const st of h.sessions) { ensureSession(st); if (st.log) output(st.id, st.log); }
    $("restart").classList.remove("changed");
    $("restart").textContent = "⟳ SERVER";
    onLink(h.link);
    if (h.bus) onBus(h.bus);
    refreshStatus();
  });
  es.addEventListener("bus", (e) => onBus(JSON.parse(e.data)));
  es.addEventListener("session", (e) => { ensureSession(JSON.parse(e.data)); refreshStatus(); });
  es.addEventListener("out", (e) => { const m = JSON.parse(e.data); output(m.id, m.data, m.kind); });
  es.addEventListener("closed", (e) => removeSession(JSON.parse(e.data).id));
  es.addEventListener("popped", (e) => { const d = JSON.parse(e.data); setPopped(d.id, d.on); });
  es.addEventListener("resize", (e) => {  // a pop-out resized the PTY: our hidden copy takes the same size
    const d = JSON.parse(e.data), x = sessions[d.id];
    if (x?.term && x.popped && (x.term.cols !== d.cols || x.term.rows !== d.rows)) x.term.resize(d.cols, d.rows);
  });
  es.addEventListener("shells", (e) => {  // terminal service (re)connected: sync the shell tabs
    const list = JSON.parse(e.data), ids = new Set(list.map((x) => x.id));
    Object.values(sessions).filter((x) => x.st.kind === "shell" && !ids.has(x.st.id)).forEach((x) => removeSession(x.st.id));
    for (const st of list) { const fresh = !sessions[st.id]; ensureSession(st); if (fresh && st.log) output(st.id, st.log); }
    refreshStatus();
  });
  es.addEventListener("pose", (e) => onPose(JSON.parse(e.data)));
  es.addEventListener("link", (e) => onLink(JSON.parse(e.data)));
  es.addEventListener("programs", (e) => {  // ui/programs.py edited: new list, keep the selection
    state.programs = JSON.parse(e.data);
    renderPrograms();
    select(state.prog?.id);
    refreshStatus();
    toast("protocol list updated");
  });
  es.addEventListener("reload", () => setTimeout(() => location.reload(), 300));  // UI files edited
  es.addEventListener("server_changed", () => {
    const b = $("restart");
    if (!b.classList.contains("changed")) { b.classList.add("changed"); b.textContent = "⟳ SERVER CODE CHANGED · RESTART"; }
  });
  es.onerror = () => { $("active-text").textContent = "LINK TO SERVER LOST · retrying"; };
}

// ------------------------------------------------------------------------------------- 3D scene
const scene3d = (() => {
  const canvas = $("three");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x02070d, 3, 7);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 50);
  camera.up.set(0, 0, 1);
  const HOME_CAM = new THREE.Vector3(0.95, -1.25, 0.72), HOME_TGT = new THREE.Vector3(-0.08, -0.22, 0.22);
  camera.position.copy(HOME_CAM);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(HOME_TGT);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  scene.add(new THREE.AmbientLight(0x88ccff, 0.55));
  const key = new THREE.DirectionalLight(0xbff6ff, 1.2);
  key.position.set(2, -2, 3);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xffb020, 0.35);
  rim.position.set(-2, 2, 1);
  scene.add(rim);

  // floor: grid + rings + radial ticks
  const floor = new THREE.Group();
  scene.add(floor);
  const grid = new THREE.GridHelper(3, 30, 0x00e5ff, 0x00e5ff);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true;
  grid.material.opacity = 0.09;
  floor.add(grid);
  const ringMat = (o) => new THREE.LineBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: o });
  const rings = [];
  for (const [r, o, dash] of [[0.25, 0.6, 0], [0.5, 0.35, 1], [0.85, 0.22, 0], [1.03, 0.4, 1]]) {
    const pts = [];
    const n = 160;
    for (let i = 0; i <= n; i++) {
      if (dash && i % 8 > 4) { pts.push(null); continue; }
      const a = (i / n) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0.001));
    }
    const segs = [];
    for (let i = 0; i < pts.length - 1; i++) if (pts[i] && pts[i + 1]) segs.push(pts[i], pts[i + 1]);
    const ring = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segs), ringMat(o));
    floor.add(ring);
    rings.push(ring);
  }
  const ticks = [];
  for (let i = 0; i < 72; i++) {
    const a = (i / 72) * Math.PI * 2, l = i % 6 === 0 ? 0.07 : 0.03;
    ticks.push(new THREE.Vector3(Math.cos(a) * 1.08, Math.sin(a) * 1.08, 0.001),
      new THREE.Vector3(Math.cos(a) * (1.08 + l), Math.sin(a) * (1.08 + l), 0.001));
  }
  floor.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ticks), ringMat(0.5)));
  // reach envelope (FR3 ~ 0.62 m)
  const reach = new THREE.Mesh(new THREE.SphereGeometry(0.62, 48, 24, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0x00e5ff, wireframe: true, transparent: true, opacity: 0.025 }));
  reach.rotation.x = Math.PI / 2;
  scene.add(reach);
  // scanning plane
  const scan = new THREE.Mesh(new THREE.RingGeometry(0.6, 0.615, 96),
    new THREE.MeshBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.25, side: THREE.DoubleSide, depthWrite: false }));
  scene.add(scan);

  // robot
  const robot = new THREE.Group();
  scene.add(robot);
  const bodies = [];
  const fingers = [];
  let holo = true;
  const mats = {
    holo: new THREE.MeshPhongMaterial({ color: 0x0a9fc0, emissive: 0x03344a, specular: 0x88f6ff, shininess: 60,
      transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false }),
    solid: new THREE.MeshStandardMaterial({ color: 0xc9d6de, metalness: 0.55, roughness: 0.35 }),
    edge: new THREE.LineBasicMaterial({ color: 0x5ff6ff, transparent: true, opacity: 0.6 }),
    grip: new THREE.MeshPhongMaterial({ color: 0xffb020, emissive: 0x4a2a00, transparent: true, opacity: 0.6 }),
    gripEdge: new THREE.LineBasicMaterial({ color: 0xffd27a, transparent: true, opacity: 0.9 }),
  };
  const meshParts = [];

  // TCP marker + trail
  const tcp = new THREE.Group();
  const tcpDot = new THREE.Mesh(new THREE.SphereGeometry(0.012, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffb020 }));
  const tcpRing = new THREE.Mesh(new THREE.RingGeometry(0.025, 0.03, 32),
    new THREE.MeshBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
  tcp.add(tcpDot, tcpRing);
  scene.add(tcp);
  const dropGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const drop = new THREE.Line(dropGeo, new THREE.LineDashedMaterial({ color: 0xffb020, dashSize: 0.015, gapSize: 0.01, transparent: true, opacity: 0.6 }));
  scene.add(drop);
  const shadowDot = new THREE.Mesh(new THREE.RingGeometry(0.015, 0.022, 32), new THREE.MeshBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.5 }));
  scene.add(shadowDot);
  const TRAIL = 240;
  const trailPos = new Float32Array(TRAIL * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPos, 3));
  trailGeo.setDrawRange(0, 0);
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.55 }));
  scene.add(trail);
  let trailN = 0, showTrail = store.get("trail", true), showTargets = store.get("targets", true), tableZ = -0.0703;
  trail.visible = showTrail;
  const targetGroup = new THREE.Group();
  targetGroup.visible = showTargets;
  scene.add(targetGroup);
  const hoverRing = new THREE.Mesh(
    new THREE.RingGeometry(0.024, 0.030, 32),
    new THREE.MeshBasicMaterial({ color: 0x39ffa0, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
  );
  hoverRing.visible = false;
  scene.add(hoverRing);

  function buildTargets(targets) {
    targetGroup.clear();
    if (!targets?.length) return;
    const mat = new THREE.LineDashedMaterial({ color: 0x39ffa0, dashSize: 0.015, gapSize: 0.012, transparent: true, opacity: 0.4 });
    for (const t of targets) {
      const [len, wid] = t.size;
      const pts = [];
      if (t.shape === "cylinder") {
        const r = len / 2, n = 48;
        for (let i = 0; i <= n; i++) {
          const a = (i / n) * Math.PI * 2;
          pts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0));
        }
      } else {
        const hx = len / 2, hy = wid / 2;
        pts.push(new THREE.Vector3(-hx, -hy, 0), new THREE.Vector3(hx, -hy, 0),
          new THREE.Vector3(hx, hy, 0), new THREE.Vector3(-hx, hy, 0), new THREE.Vector3(-hx, -hy, 0));
      }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
      line.computeLineDistances();
      line.position.set(t.x, t.y, tableZ + (t.label === "paper_plate" ? 0.003 : 0.0015));
      if (t.yaw != null) line.rotation.z = t.yaw;
      targetGroup.add(line);
    }
  }

  const raycaster = new THREE.Raycaster();
  function raycastTable(clientX, clientY) {
    const r = canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -tableZ);
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(plane, hit)) return null;
    if (Math.hypot(hit.x, hit.y) > 0.95) return null;
    return [hit.x, hit.y];
  }

  function resize() {
    const r = canvas.parentElement.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / Math.max(r.height, 1);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas.parentElement);

  function primitive(g, T) {
    const s = g.size;
    let geo;
    if (g.type === T.box) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    else if (g.type === T.sphere) geo = new THREE.SphereGeometry(s[0], 20, 14);
    else if (g.type === T.cylinder) { geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24); geo.rotateX(Math.PI / 2); }
    else if (g.type === T.capsule) { geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 6, 16); geo.rotateX(Math.PI / 2); }
    return geo;
  }

  async function load() {
    const m = await api("/api/model");
    if (m.error) {
      $("model-error").textContent = `3D twin offline: ${m.error}. With internet run: python scripts/fetch_assets.py`;
      $("model-error").classList.remove("hidden");
      return null;
    }
    m.bodies.forEach(() => { const g = new THREE.Group(); robot.add(g); bodies.push(g); });
    const bodyIndex = Object.fromEntries(m.bodies.map((b, i) => [b, i]));
    const meshCache = {};
    for (const g of m.geoms) {
      let geo;
      if (g.type === m.types.mesh) {
        if (!meshCache[g.mesh]) {
          const buf = await (await fetch(`/api/mesh/${g.mesh}`)).arrayBuffer();
          const [nv, nf] = new Uint32Array(buf, 0, 2);
          const pos = new Float32Array(buf, 8, nv * 3);
          const idx = new Uint32Array(buf, 8 + nv * 12, nf * 3);
          const bg = new THREE.BufferGeometry();
          bg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
          bg.setIndex(new THREE.BufferAttribute(idx, 1));
          bg.computeVertexNormals();
          meshCache[g.mesh] = bg;
        }
        geo = meshCache[g.mesh];
      } else geo = primitive(g, m.types);
      if (!geo) continue;
      const isGrip = /finger|gripper/.test(g.name);
      const mesh = new THREE.Mesh(geo, isGrip ? mats.grip : mats.holo);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28), isGrip ? mats.gripEdge : mats.edge);
      const part = new THREE.Group();
      part.add(mesh, edges);
      part.position.fromArray(g.pos);
      part.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      bodies[bodyIndex[g.body]]?.add(part);
      if (!isGrip) meshParts.push(mesh);
    }
    if (m.tool) buildGripper(m.tool);
    if (m.table_z != null && m.table_z < -0.005) {  // floor/rings at the taught table height, pedestal under the base
      floor.position.z = m.table_z;
      reach.position.z = 0;
      const h = -m.table_z;
      const ped = new THREE.CylinderGeometry(0.09, 0.1, h, 32);
      ped.rotateX(Math.PI / 2);
      const pm = new THREE.Mesh(ped, mats.holo);
      pm.position.z = m.table_z + h / 2;
      const pe = new THREE.LineSegments(new THREE.EdgesGeometry(ped, 20), mats.edge);
      pe.position.copy(pm.position);
      scene.add(pm, pe);
      tableZ = m.table_z;
    }
    if (m.targets) buildTargets(m.targets);
    return m;
  }

  // Halberd parallelogram gripper, in the TCP frame (z = tool axis, out of the flange). Fingers follow the
  // real linkage (tasks/finger_compensation.py): tip out = L(cos phi_c - cos phi), reach = L(sin phi - sin phi_c).
  // TCP = open fingertips (touch pose is taught with open fingers on the table). Fingers close along TCP -x
  // (left -> right finger), verified on the robot 2026-12-03 15:20.
  let fingerGeo = { link: 0.03, phi_open: 157.6, phi_closed: 65.4 };
  const FINGER_LEN = 0.065, FINGER_T = 0.006;
  function tipAt(pct) {
    const rad = THREE.MathUtils.degToRad;
    const phi = rad(fingerGeo.phi_open + (fingerGeo.phi_closed - fingerGeo.phi_open) * pct / 100);
    const phc = rad(fingerGeo.phi_closed), ph0 = rad(fingerGeo.phi_open);
    const out = fingerGeo.link * (Math.cos(phc) - Math.cos(phi));
    const reach = fingerGeo.link * (Math.sin(phi) - Math.sin(ph0));  // 0 when open, ~+16 mm when closed
    return [out, reach];
  }
  function buildGripper(tool) {
    if (tool.finger) fingerGeo = tool.finger;
    const g = new THREE.Group();
    g.position.fromArray(tool.pos);
    g.quaternion.set(tool.quat[1], tool.quat[2], tool.quat[3], tool.quat[0]);
    bodies[tool.body]?.add(g);
    const add = (geo, pos, mat = mats.grip, edge = mats.gripEdge) => {
      const part = new THREE.Group();
      part.add(new THREE.Mesh(geo, mat), new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28), edge));
      part.position.set(...pos);
      g.add(part);
      return part;
    };
    const zf = tool.flange[2];  // flange: -0.21 m along the tool axis
    const zPalm = -FINGER_LEN - 0.012;
    const mount = new THREE.CylinderGeometry(0.032, 0.036, zPalm - zf - 0.01, 28);
    mount.rotateX(Math.PI / 2);
    add(mount, [0, 0, (zf + zPalm) / 2 - 0.005], mats.holo, mats.edge);
    add(new THREE.BoxGeometry(0.11, 0.045, 0.018), [0, 0, zPalm]);
    for (const [side, key] of [[1, "left"], [-1, "right"]]) {  // left at +x, right at -x
      const part = add(new THREE.BoxGeometry(FINGER_T * 2, 0.026, FINGER_LEN), [0, 0, 0]);
      const tip = new THREE.Mesh(new THREE.SphereGeometry(0.004, 12, 8),
        new THREE.MeshBasicMaterial({ color: key === "right" ? 0x39ffa0 : 0xffd27a }));
      tip.position.z = FINGER_LEN / 2;
      part.add(tip);
      fingers.push({ part, side, key });
    }
    setFingers({ left: 0, right: 0 });
  }
  function setFingers(pcts) {
    for (const fg of fingers) {
      const [out, reach] = tipAt(pcts?.[fg.key] ?? 0);
      fg.part.position.set(fg.side * (out + FINGER_T), 0, reach - FINGER_LEN / 2);
    }
  }

  // Table objects (napkin rectangle, bord/onderlegger flat circles, tapered cup cylinder)
  const sceneObjects = new THREE.Group();
  scene.add(sceneObjects);
  const objMeshes = new Map();
  function ensureSceneObject(id, spec) {
    let entry = objMeshes.get(id);
    const sig = JSON.stringify([spec.shape, spec.dims, spec.color]);
    if (entry && entry.sig === sig) return entry.group;
    if (entry) sceneObjects.remove(entry.group);
    let geo;
    const d = spec.dims || {};
    if (spec.shape === "box") {
      const l = d.length ?? 0.197, w = d.width ?? 0.103, h = d.height ?? 0.004;
      geo = new THREE.BoxGeometry(l, w, h);
      geo.translate(0, 0, h / 2);  // local z=0 sits at the object's bottom
    } else if (spec.shape === "cylinder") {
      const rTop = (d.top_diameter ?? d.diameter ?? 0.07) / 2;
      const rBot = (d.bottom_diameter ?? d.diameter ?? 0.047) / 2;
      const h = d.height ?? 0.11;
      geo = new THREE.CylinderGeometry(rTop, rBot, h, 36);
      geo.rotateX(Math.PI / 2);    // align cylinder axis with Z-up
      geo.translate(0, 0, h / 2);  // local z=0 sits at the object's bottom
    } else {
      const r = (d.diameter ?? 0.18) / 2, h = d.height ?? 0.004;
      geo = new THREE.CylinderGeometry(r, r, h, 44);
      geo.rotateX(Math.PI / 2);
      geo.translate(0, 0, h / 2);
    }
    const color = spec.color ?? 0xe8f4f8;
    const mat = new THREE.MeshStandardMaterial({
      color, roughness: 0.55, metalness: 0.08, transparent: true, opacity: 0.88,
    });
    const edge = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo, 25),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55 }),
    );
    const group = new THREE.Group();
    group.add(new THREE.Mesh(geo, mat), edge);
    if (spec.shape === "box") {
      const l = d.length ?? 0.197, h = d.height ?? 0.004;
      const axisGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-l * 0.38, 0, h + 0.0015), new THREE.Vector3(l * 0.38, 0, h + 0.0015)]);
      group.add(new THREE.Line(axisGeo, new THREE.LineBasicMaterial({ color: 0x00e5ff })));
    }
    sceneObjects.add(group);
    objMeshes.set(id, { group, sig });
    return group;
  }
  function setSceneObjects(objs) {
    if (!objs) return;
    const seen = new Set();
    for (const [id, spec] of Object.entries(objs)) {
      if (!spec || !spec.pos) continue;
      seen.add(id);
      const grp = ensureSceneObject(id, spec);
      grp.position.set(spec.pos[0], spec.pos[1], spec.pos[2]);
      if (spec.quat) {
        grp.quaternion.set(spec.quat[1], spec.quat[2], spec.quat[3], spec.quat[0]);
      } else {
        grp.rotation.set(0, 0, spec.yaw || 0);
      }
    }
    for (const [id, entry] of objMeshes.entries()) {
      if (!seen.has(id)) {
        sceneObjects.remove(entry.group);
        objMeshes.delete(id);
      }
    }
  }

  function update(f) {
    if (f.bodies?.length === bodies.length) {
      f.bodies.forEach((b, i) => {
        bodies[i].position.set(b[0], b[1], b[2]);
        bodies[i].quaternion.set(b[4], b[5], b[6], b[3]);
      });
    }
    const idle = f.src === "idle";
    mats.holo.opacity = idle ? 0.14 : 0.28;
    mats.edge.opacity = idle ? 0.3 : 0.65;
    mats.edge.color.set(f.src === "real" ? 0xff8f9a : 0x5ff6ff);
    mats.holo.color.set(f.src === "real" ? 0xc0303e : 0x0a9fc0);
    setFingers(f.fingers);
    setSceneObjects(f.objects);
    if (f.tcp) {
      const p = new THREE.Vector3(f.tcp[0] / 1000, f.tcp[1] / 1000, f.tcp[2] / 1000);
      tcp.position.copy(p);
      dropGeo.setFromPoints([p, new THREE.Vector3(p.x, p.y, tableZ)]);
      drop.computeLineDistances();
      shadowDot.position.set(p.x, p.y, tableZ + 0.002);
      if (!idle) {
        const last = trailN ? new THREE.Vector3().fromArray(trailPos, (trailN - 1) * 3) : null;
        if (!last || last.distanceTo(p) > 0.002) {
          if (trailN === TRAIL) { trailPos.copyWithin(0, 3); trailN--; }
          p.toArray(trailPos, trailN * 3);
          trailN++;
          trailGeo.attributes.position.needsUpdate = true;
          trailGeo.setDrawRange(0, trailN);
        }
      }
    }
  }

  const clock = new THREE.Clock();
  function animate() {
    const t = clock.getElapsedTime();
    rings[0].rotation.z = t * 0.4;
    rings[1].rotation.z = -t * 0.15;
    rings[3].rotation.z = t * 0.07;
    const h = (t * 0.18) % 1;  // scanner ring climbing the reach dome
    scan.position.z = h * 0.6;
    scan.scale.setScalar(Math.sqrt(Math.max(1 - h * h, 0.0001)));
    scan.material.opacity = 0.28 * (1 - h);
    tcpRing.lookAt(camera.position);
    tcpRing.scale.setScalar(1 + 0.25 * Math.sin(t * 4));
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }

  return {
    load, update, animate, resize, raycastTable, setSceneObjects,
    setHover(xy, isPoint = false) {
      if (!xy) { hoverRing.visible = false; return; }
      hoverRing.visible = true;
      hoverRing.position.set(xy[0], xy[1], tableZ + 0.003);
      hoverRing.material.color.set(isPoint ? 0xffb020 : 0x39ffa0);
    },
    resetView() { camera.position.copy(HOME_CAM); controls.target.copy(HOME_TGT); },
    toggleTrail() { showTrail = !showTrail; trail.visible = showTrail; store.set("trail", showTrail); return showTrail; },
    toggleTargets() { showTargets = !showTargets; targetGroup.visible = showTargets; store.set("targets", showTargets); return showTargets; },
    toggleSolid() { holo = !holo; meshParts.forEach((m) => (m.material = holo ? mats.holo : mats.solid)); return holo; },
    clearTrail() { trailN = 0; trailGeo.setDrawRange(0, 0); },
    look(cam, tgt) { camera.position.fromArray(cam); controls.target.fromArray(tgt); },  // also for tests
  };
})();

// ------------------------------------------------------------------------------------------ init
async function init() {
  boot();
  setInterval(tickClock, 1000);
  tickClock();
  scene3d.resize();
  scene3d.animate();
  const [programs, model] = await Promise.all([api("/api/programs"), scene3d.load().catch((e) => { toast(e.message, true); return null; })]);
  state.programs = programs;
  renderPrograms();
  select(store.get("prog", programs[0]?.id));
  state.limits = model?.limits || null;
  if (state.limits) buildJoints(state.limits);
  setMode(state.mode);
  $("ip").value = store.get("ip", "192.168.58.2");
  api("/api/ip", { ip: $("ip").value });
  api("/api/poses").then((ps) => ($("pose-list").innerHTML = ps.map((p) => `<option value="${esc(p)}">`).join("")));
  loadInfo().catch(() => {});
  connectEvents();

  document.querySelectorAll("#mode-switch button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("ip").addEventListener("change", () => { store.set("ip", $("ip").value.trim()); api("/api/ip", { ip: $("ip").value }); updateCmd(); });
  $("ip").addEventListener("input", updateCmd);
  $("pd-extra").addEventListener("input", () => { state.extra[state.prog.id] = $("pd-extra").value; store.set("extra", state.extra); updateCmd(); });
  $("pd-pose").addEventListener("input", updateCmd);
  $("run").addEventListener("click", run);
  $("stop").addEventListener("click", stop);
  $("clear").addEventListener("click", () => {
    const x = sessions[activeId];
    if (x?.term) x.term.clear(); else if (x) { x.log.innerHTML = ""; x.cur = null; }
  });
  $("new-shell").addEventListener("click", newShell);
  $("restart").addEventListener("click", async () => {
    try {
      await api("/api/restart", {});
      toast("server restarting with new code: your shells and programs keep running");
      $("restart").textContent = "⟳ RESTARTING ...";
    } catch (e) { toast(e.message, true); }
  });
  $("max").addEventListener("click", () => {
    document.body.classList.toggle("console-max");
    $("max").classList.toggle("on", document.body.classList.contains("console-max"));
    sessions[activeId]?.term?.focus();  // keep typing in the terminal, not on this button
    setTimeout(() => {
      scene3d.resize();
      const x = sessions[activeId];
      if (x?.term) refit(x, true); else x?.log?.scrollTo(0, x.log.scrollHeight);
    }, 60);
  });
  document.querySelectorAll("[data-send]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.gesture) api("/api/sim/objects", { action: "gesture", pose: b.dataset.gesture }).catch(() => {});
    if (sessions[activeId]) sendInput(b.dataset.send);
  }));
  $("stdin-form").addEventListener("submit", (e) => { e.preventDefault(); sendInput($("stdin").value); $("stdin").value = ""; });
  $("view-reset").addEventListener("click", () => scene3d.resetView());
  $("view-trail").classList.toggle("on", store.get("trail", true));
  $("view-trail").addEventListener("click", (e) => e.currentTarget.classList.toggle("on", scene3d.toggleTrail()));
  $("view-trail").addEventListener("dblclick", () => scene3d.clearTrail());
  $("view-targets").classList.toggle("on", store.get("targets", true));
  $("view-targets").addEventListener("click", (e) => e.currentTarget.classList.toggle("on", scene3d.toggleTargets()));
  $("view-solid").addEventListener("click", (e) => (e.currentTarget.textContent = scene3d.toggleSolid() ? "HOLO" : "SOLID"));

  // Mission Cockpit controls: 1-click stack launch, audio/voice toggle, presentation mode, direct gripper pad
  const syncAudioBtn = () => {
    const b = $("btn-audio");
    if (!b) return;
    b.classList.toggle("on", audio.enabled);
    b.textContent = audio.enabled ? "🔊 AUDIO" : "🔇 AUDIO";
  };
  syncAudioBtn();
  $("btn-audio")?.addEventListener("click", () => { audio.toggle(); syncAudioBtn(); });
  const togglePresent = () => {
    document.body.classList.toggle("present-mode");
    $("btn-present")?.classList.toggle("on", document.body.classList.contains("present-mode"));
    setTimeout(() => scene3d.resize(), 60);
  };
  $("btn-present")?.addEventListener("click", togglePresent);
  $("btn-stack")?.addEventListener("click", async () => {
    try {
      const r = await api("/api/stack/launch", { mode: state.mode });
      const msg = r.started?.length ? `started: ${r.started.join(", ")}` : "demo nodes already running";
      toast(msg);
      audio.play("phase");
    } catch (e) { toast(e.message, true); audio.play("warn"); }
  });
  const sendGrip = async (body, label) => {
    try {
      await api("/api/gripper/cmd", body);
      audio.play(body.op === "open" || body.op === "release_wiggle" ? "release" : "grasp");
      if (label) toast(`gripper: ${label}`);
    } catch (e) { toast(e.message, true); audio.play("warn"); }
  };
  document.querySelectorAll("[data-gop]").forEach((b) =>
    b.addEventListener("click", () => sendGrip({ op: b.dataset.gop }, b.textContent)));
  let slTimer;
  const onSlider = () => {
    clearTimeout(slTimer);
    slTimer = setTimeout(() => sendGrip({ op: "set_both", left: +$("sl-left").value, right: +$("sl-right").value }), 80);
  };
  $("sl-left")?.addEventListener("input", onSlider);
  $("sl-right")?.addEventListener("input", onSlider);

  const simAct = async (body, msg) => {
    try {
      const r = await api("/api/sim/objects", body);
      if (r.objects) {
        scene3d.setSceneObjects(r.objects);
        if ($("obj-count")) $("obj-count").textContent = Object.keys(r.objects).length;
      }
      if (msg) toast(msg);
    } catch (e) { toast(e.message, true); }
  };
  api("/api/sim/objects").then((r) => {
    if (r.objects) {
      scene3d.setSceneObjects(r.objects);
      if ($("obj-count")) $("obj-count").textContent = Object.keys(r.objects).length;
    }
  }).catch(() => {});

  const syncSimButtons = () => {
    document.querySelectorAll(".obj-btn").forEach((b) => b.classList.toggle("on", b.dataset.obj === state.simObj));
    document.querySelectorAll(".click-mode").forEach((b) => b.classList.toggle("on", b.dataset.cmode === state.clickMode));
    $("sim-xy").textContent = state.clickMode === "off" ? "click: off" : `click: ${state.clickMode}`;
    if (state.clickMode === "off") scene3d.setHover(null);
  };
  syncSimButtons();
  document.querySelectorAll(".obj-btn").forEach((b) => b.addEventListener("click", () => {
    state.simObj = b.dataset.obj; store.set("simObj", state.simObj); syncSimButtons();
  }));
  document.querySelectorAll(".click-mode").forEach((b) => b.addEventListener("click", () => {
    state.clickMode = b.dataset.cmode; store.set("clickMode", state.clickMode); syncSimButtons();
  }));
  $("sim-preset").addEventListener("click", () => simAct({ action: "preset" }, "spawned 4-object challenge set"));
  $("sim-scatter").addEventListener("click", () => simAct({ action: "scatter" }, "scattered 4 objects on table"));
  $("sim-clear").addEventListener("click", () => simAct({ action: "clear" }, "cleared simulated table"));

  const threeCanvas = $("three");
  let downXY = null;
  threeCanvas.addEventListener("pointermove", (e) => {
    if (state.mode !== "sim" || state.clickMode === "off") return;
    const hit = scene3d.raycastTable(e.clientX, e.clientY);
    scene3d.setHover(hit, state.clickMode === "point");
    $("sim-xy").textContent = hit ? `(${hit[0].toFixed(2)}, ${hit[1].toFixed(2)}) m` : `click: ${state.clickMode}`;
  });
  threeCanvas.addEventListener("pointerleave", () => scene3d.setHover(null));
  threeCanvas.addEventListener("pointerdown", (e) => { if (e.button === 0) downXY = [e.clientX, e.clientY]; });
  threeCanvas.addEventListener("pointerup", (e) => {
    if (e.button !== 0 || !downXY) return;
    const moved = Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]);
    downXY = null;
    if (moved > 5 || state.mode !== "sim" || state.clickMode === "off") return;
    const hit = scene3d.raycastTable(e.clientX, e.clientY);
    if (!hit) return;
    if (state.clickMode === "spawn") {
      const yawDeg = parseFloat($("sim-yaw").value) || 0;
      simAct({ action: "spawn", label: state.simObj, x: hit[0], y: hit[1], yaw_deg: yawDeg },
        `spawned ${state.simObj} at (${hit[0].toFixed(2)}, ${hit[1].toFixed(2)}) m`);
    } else if (state.clickMode === "point") {
      const cmd = `${hit[0].toFixed(3)} ${hit[1].toFixed(3)}`;
      api("/api/sim/objects", { action: "gesture", pose: "point", xy: [hit[0], hit[1]] }).catch(() => {});
      if (sessions[activeId]) sendInput(cmd);
      toast(`sent POINT (${cmd}) m`);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {  // inside a shell (e.g. claude) Esc belongs to the terminal; STOP button still works
      if (e.target.closest?.(".xterm")) return;
      if (!$("modal").classList.contains("hidden")) $("modal-cancel").click(); else stop();
    }
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !e.target.closest?.(".xterm")) { e.preventDefault(); run(); }
    if (e.key === "f" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.closest?.("input,textarea,.xterm")) { togglePresent(); }
  });
}
window.grip = { scene3d, sessions, get activeId() { return activeId; } };  // for tests / the console
init();
