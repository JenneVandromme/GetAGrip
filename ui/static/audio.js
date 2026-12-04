// 100% offline procedural WebAudio sci-fi SFX + browser speechSynthesis butler voice for G.R.I.P.
// Zero external audio files or network calls — works cleanly on offline venue routers.

const PHASE_LINES = {
  wait_start: "Ready when you are. Show me a thumbs up to begin.",
  scan_table: "Scanning table.",
  set_table: "Setting the table.",
  interactive: "Table is set. Point at any item to move it, or thumbs up to clean up.",
  cleanup: "Clearing the table and returning everything to start.",
  done: "All done. Pleasure serving you.",
  watch_settled: "Table is neatly arranged.",
};

export function createAudioEngine(store) {
  let ctx = null;
  let enabled = store.get("audio", false);
  let voice = store.get("voice", true);
  let lastPhase = null;
  let lastGestureTs = 0;

  function ensureCtx() {
    if (!enabled) return null;
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
    }
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  }

  function tone(freq, dur, type = "sine", gain = 0.08, delay = 0) {
    const c = ensureCtx();
    if (!c) return;
    const t0 = c.currentTime + delay;
    const osc = c.createOscillator();
    const g = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t0);
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(gain, t0 + 0.015);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    osc.connect(g);
    g.connect(c.destination);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  }

  function play(kind) {
    if (!enabled) return;
    if (kind === "click") {
      tone(660, 0.05, "triangle", 0.05);
    } else if (kind === "gesture_lock") {
      tone(523.25, 0.09, "sine", 0.07, 0);
      tone(783.99, 0.14, "sine", 0.08, 0.07);
    } else if (kind === "phase") {
      tone(440, 0.09, "triangle", 0.06, 0);
      tone(659.25, 0.12, "triangle", 0.07, 0.08);
    } else if (kind === "grasp") {
      tone(320, 0.08, "sawtooth", 0.04, 0);
      tone(480, 0.11, "triangle", 0.06, 0.06);
    } else if (kind === "release") {
      tone(540, 0.07, "sine", 0.06, 0);
      tone(360, 0.11, "sine", 0.05, 0.06);
    } else if (kind === "done") {
      tone(523.25, 0.10, "triangle", 0.07, 0);
      tone(659.25, 0.10, "triangle", 0.07, 0.09);
      tone(783.99, 0.18, "triangle", 0.08, 0.18);
    } else if (kind === "warn") {
      tone(220, 0.14, "sawtooth", 0.06, 0);
      tone(185, 0.18, "sawtooth", 0.06, 0.14);
    }
  }

  function speak(text) {
    if (!enabled || !voice || !text || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.08;
      u.pitch = 0.96;
      u.volume = 0.85;
      window.speechSynthesis.speak(u);
    } catch { /* headless / unsupported */ }
  }

  function onBusState(b) {
    if (!b) return;
    if (b.phase && b.phase !== lastPhase) {
      const prev = lastPhase;
      lastPhase = b.phase;
      if (prev !== null) {
        if (b.phase === "done") play("done");
        else if (b.phase.startsWith("watch_moving:")) play("grasp");
        else play("phase");
        const line = PHASE_LINES[b.phase]
          || (b.phase.startsWith("watch_moving:") ? `Moving ${b.phase.split(":")[1].replace("_", " ")}.` : null);
        if (line) speak(line);
      }
    }
    if (b.gesture && b.gesture.ts && b.gesture.ts !== lastGestureTs) {
      const had = lastGestureTs !== 0;
      lastGestureTs = b.gesture.ts;
      if (had) play("gesture_lock");
    }
  }

  return {
    get enabled() { return enabled; },
    get voice() { return voice; },
    toggle() {
      enabled = !enabled;
      store.set("audio", enabled);
      if (enabled) { ensureCtx(); play("gesture_lock"); speak("G R I P audio online."); }
      else if ("speechSynthesis" in window) try { window.speechSynthesis.cancel(); } catch { /* */ }
      return enabled;
    },
    toggleVoice() {
      voice = !voice;
      store.set("voice", voice);
      return voice;
    },
    play,
    speak,
    onBusState,
  };
}
