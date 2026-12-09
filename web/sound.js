/**
 * Procedural TETR.IO-inspired Web Audio Synthesizer.
 * Zero external audio assets; soft-compressed stereo mix with P1/P2 panning.
 */

// Ascending musical frequencies (Hz) for Combo x1..x16+ (bright pentatonic + octaves)
const COMBO_NOTES = [
  523.25, // C5  (x1)
  587.33, // D5  (x2)
  659.25, // E5  (x3)
  783.99, // G5  (x4)
  880.00, // A5  (x5)
  1046.50, // C6 (x6)
  1174.66, // D6 (x7)
  1318.51, // E6 (x8)
  1567.98, // G6 (x9)
  1760.00, // A6 (x10)
  2093.00, // C7 (x11)
  2349.32, // D7 (x12)
  2637.02, // E7 (x13)
];

class TetrioSound {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.noiseBuf = null;
    this.enabled = true;
    this.volume = 0.65;
  }

  _ensure() {
    if (!this.enabled) return null;
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.knee.value = 18;
      comp.ratio.value = 6;
      comp.attack.value = 0.003;
      comp.release.value = 0.14;

      this.master = this.ctx.createGain();
      this.master.gain.value = this.volume;
      this.master.connect(comp);
      comp.connect(this.ctx.destination);

      // Reusable 0.5s white noise buffer for percussive transients & surge whoosh
      const sr = this.ctx.sampleRate;
      this.noiseBuf = this.ctx.createBuffer(1, Math.floor(sr * 0.5), sr);
      const data = this.noiseBuf.getChannelData(0);
      for (let i = 0; i < data.length; i++) {
        data[i] = Math.random() * 2 - 1;
      }
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  unlock() {
    this._ensure();
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(this.enabled ? this.volume : 0, this.ctx.currentTime, 0.015);
    }
  }

  setVolume(val) {
    this.volume = Math.max(0, Math.min(1, Number(val) || 0));
    if (this.master && this.ctx && this.enabled) {
      this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.015);
    }
  }

  _panNode(ctx, pan) {
    if (typeof ctx.createStereoPanner === 'function') {
      const p = ctx.createStereoPanner();
      p.pan.value = Math.max(-0.85, Math.min(0.85, pan));
      p.connect(this.master);
      return p;
    }
    return this.master;
  }

  _tone(dest, { type = 'sine', freq = 440, freqEnd = null, start = 0, dur = 0.1, gain = 0.18, attack = 0.004, filterFreq = null }) {
    const ctx = this.ctx;
    const t0 = ctx.currentTime + start;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t0);
    if (freqEnd !== null) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), t0 + dur);
    }
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(gain, t0 + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

    if (filterFreq) {
      const flt = ctx.createBiquadFilter();
      flt.type = 'lowpass';
      flt.frequency.setValueAtTime(filterFreq, t0);
      osc.connect(flt);
      flt.connect(g);
    } else {
      osc.connect(g);
    }
    g.connect(dest);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  }

  _noise(dest, { start = 0, dur = 0.08, gain = 0.12, type = 'bandpass', freq = 1800, freqEnd = null, q = 1.2 }) {
    if (!this.noiseBuf) return;
    const ctx = this.ctx;
    const t0 = ctx.currentTime + start;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const flt = ctx.createBiquadFilter();
    flt.type = type;
    flt.Q.value = q;
    flt.frequency.setValueAtTime(freq, t0);
    if (freqEnd !== null) {
      flt.frequency.exponentialRampToValueAtTime(Math.max(60, freqEnd), t0 + dur);
    }
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(gain, t0 + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    src.connect(flt);
    flt.connect(g);
    g.connect(dest);
    src.start(t0);
    src.stop(t0 + dur + 0.02);
  }

  playHardDrop(pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    this._tone(out, { type: 'sine', freq: 165, freqEnd: 56, dur: 0.068, gain: 0.22, attack: 0.002 });
    this._noise(out, { dur: 0.032, gain: 0.08, type: 'highpass', freq: 2400 });
  }

  playHold(pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    this._tone(out, { type: 'triangle', freq: 380, freqEnd: 590, dur: 0.045, gain: 0.09, attack: 0.003 });
  }

  playClear(lines, spin, isPc, pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);

    if (isPc) {
      // Sparkling triumphant PC arpeggio
      [523.25, 659.25, 783.99, 1046.5, 1318.5, 1568.0].forEach((f, idx) => {
        this._tone(out, { type: 'triangle', freq: f, start: idx * 0.048, dur: 0.32, gain: 0.16 });
        this._tone(out, { type: 'sine', freq: f * 2, start: idx * 0.048, dur: 0.22, gain: 0.06 });
      });
      return;
    }

    if (spin === 'full' || spin === 'mini') {
      // Iconic crystalline metallic T-Spin / All-Spin impact
      const isFull = spin === 'full';
      const base = isFull ? 660 : 540;
      this._tone(out, { type: 'sine', freq: 145, freqEnd: 46, dur: 0.14, gain: isFull ? 0.30 : 0.18, attack: 0.002 });
      this._tone(out, { type: 'triangle', freq: base, freqEnd: base * 1.48, dur: 0.13, gain: isFull ? 0.20 : 0.13 });
      this._tone(out, { type: 'sine', freq: base * 1.5, start: 0.028, dur: 0.20, gain: isFull ? 0.18 : 0.11 });
      if (isFull && lines >= 2) {
        this._tone(out, { type: 'sawtooth', freq: base * 2, start: 0.045, dur: 0.22, gain: 0.09, filterFreq: 3400 });
      }
      this._noise(out, { dur: 0.065, gain: isFull ? 0.11 : 0.06, type: 'bandpass', freq: 3200, freqEnd: 1200 });
      return;
    }

    if (lines >= 4) {
      // Rich TETR.IO Quad power chord
      this._tone(out, { type: 'sine', freq: 150, freqEnd: 52, dur: 0.16, gain: 0.28, attack: 0.002 });
      [523.25, 783.99, 1046.5, 1318.5].forEach((f, i) => {
        this._tone(out, { type: 'triangle', freq: f, start: i * 0.018, dur: 0.26, gain: 0.14 });
      });
      this._noise(out, { dur: 0.08, gain: 0.09, type: 'bandpass', freq: 2600, freqEnd: 900 });
      return;
    }

    // Standard Single / Double / Triple clean chime
    const chords = {
      1: [440, 554.37],
      2: [493.88, 659.25],
      3: [587.33, 739.99, 880],
    };
    (chords[lines] || chords[1]).forEach((f, i) => {
      this._tone(out, { type: 'triangle', freq: f, start: i * 0.015, dur: 0.13, gain: 0.11 });
    });
  }

  playCombo(combo, pan = 0) {
    if (combo < 1) return;
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    const idx = Math.min(combo - 1, COMBO_NOTES.length - 1);
    const f = COMBO_NOTES[idx];
    const extra = combo >= 5 ? 0.05 : 0;
    this._tone(out, { type: 'sine', freq: f, start: 0.02, dur: 0.17 + extra, gain: 0.15 });
    this._tone(out, { type: 'triangle', freq: f * 1.5, start: 0.032, dur: 0.12 + extra, gain: 0.07 });
  }

  playB2BCharge(b2b, pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    const pitch = Math.min(1480, 620 + b2b * 58);
    this._tone(out, { type: 'sine', freq: pitch, freqEnd: pitch * 1.18, start: 0.05, dur: 0.18, gain: 0.09 });
    this._tone(out, { type: 'triangle', freq: pitch * 1.5, start: 0.07, dur: 0.15, gain: 0.05 });
  }

  playSurge(surgeAtk, pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    // Dramatic B2B SURGE release: sub drop + electric chord burst
    this._tone(out, { type: 'sine', freq: 135, freqEnd: 36, dur: 0.34, gain: 0.38, attack: 0.003 });
    this._noise(out, { dur: 0.24, gain: 0.16, type: 'bandpass', freq: 2400, freqEnd: 420, q: 0.9 });
    const chord = surgeAtk >= 8 ? [440, 554.37, 659.25, 880, 1108.73, 1318.51] : [440, 659.25, 880, 1108.73];
    chord.forEach((f, i) => {
      this._tone(out, {
        type: 'sawtooth',
        freq: f,
        start: 0.015 + i * 0.022,
        dur: 0.34,
        gain: 0.085,
        filterFreq: 3800,
      });
    });
  }

  playB2BBreak(pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    this._tone(out, { type: 'triangle', freq: 240, freqEnd: 115, dur: 0.14, gain: 0.13 });
  }

  playCancel(canceled, pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    const base = Math.min(1400, 740 + canceled * 45);
    this._tone(out, { type: 'sine', freq: base, freqEnd: base * 1.25, dur: 0.09, gain: 0.11 });
  }

  playTank(lines, pan = 0) {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    const power = Math.min(1.0, 0.35 + lines * 0.1);
    this._tone(out, { type: 'sine', freq: 95, freqEnd: 36, dur: 0.16, gain: 0.28 * power, attack: 0.003 });
    this._noise(out, { dur: 0.11, gain: 0.12 * power, type: 'lowpass', freq: 520 });
  }

  playSpikePunch(spikeTotal, pan = 0) {
    if (spikeTotal < 8) return;
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, pan);
    this._tone(out, { type: 'sine', freq: 110, freqEnd: 42, start: 0.01, dur: 0.20, gain: 0.22 });
    this._tone(out, { type: 'triangle', freq: 880, freqEnd: 1320, start: 0.02, dur: 0.16, gain: 0.09 });
  }

  playKO() {
    const ctx = this._ensure();
    if (!ctx) return;
    const out = this._panNode(ctx, 0);
    this._tone(out, { type: 'sine', freq: 140, freqEnd: 30, dur: 0.48, gain: 0.42, attack: 0.004 });
    this._noise(out, { dur: 0.32, gain: 0.22, type: 'lowpass', freq: 1400, freqEnd: 180 });
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      this._tone(out, { type: 'triangle', freq: f, start: 0.18 + i * 0.075, dur: 0.38, gain: 0.14 });
    });
  }

  playEvent(ev, pan = 0) {
    if (!ev || !this.enabled) return;
    if (ev.hold_used) this.playHold(pan);
    this.playHardDrop(pan);

    if (ev.lines > 0) {
      this.playClear(ev.lines, ev.spin, ev.is_pc, pan);
    }
    if ((ev.combo_after ?? ev.combo ?? -1) >= 1) {
      this.playCombo(ev.combo_after ?? ev.combo, pan);
    }
    if ((ev.surge_attack || 0) > 0) {
      this.playSurge(ev.surge_attack, pan);
    } else if (ev.b2b_broken && (ev.b2b_before || 0) >= 2) {
      this.playB2BBreak(pan);
    } else if ((ev.b2b_after ?? ev.b2b ?? 0) >= 4 && ev.lines > 0) {
      this.playB2BCharge(ev.b2b_after ?? ev.b2b, pan);
    }

    if ((ev.canceled || 0) > 0) {
      this.playCancel(ev.canceled, pan);
    }
    if ((ev.tanked || 0) > 0) {
      this.playTank(ev.tanked, pan);
    }
    if ((ev.spike_total || 0) >= 8) {
      this.playSpikePunch(ev.spike_total, pan);
    }
    if (ev.ko) {
      this.playKO();
    }
  }
}

export const sound = new TetrioSound();
