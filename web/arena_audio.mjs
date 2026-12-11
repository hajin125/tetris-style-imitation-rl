// Original, cached arcade percussion. No downloaded sound assets or live DSP loop.
const NOTES = [
  523.25, 587.33, 659.25, 783.99, 880, 1046.5, 1174.66, 1318.51, 1567.98, 1760,
  2093, 2349.32,
];
const DURATIONS = {
  drop: 0.22,
  hold: 0.13,
  rotate: 0.055,
  move: 0.03,
  clear: 0.4,
  quad: 0.58,
  spin: 0.62,
  combo: 0.32,
  charge: 0.35,
  pc: 0.85,
  count: 0.15,
  go: 0.48,
  ko: 0.85,
};

export function synthesize(kind, level = 1, sampleRate = 48000) {
  const duration = DURATIONS[kind];
  if (!duration) throw new Error("Unknown arena sound");
  const samples = new Float32Array(Math.ceil(duration * sampleRate));
  let seed = 1357911,
    low = 0;
  const tone = (t, freq, decay, gain, start = 0) =>
    t < start
      ? 0
      : gain *
        Math.sin(2 * Math.PI * freq * (t - start)) *
        Math.min(1, (t - start) / 0.003) *
        Math.exp(-decay * (t - start));
  const sweep = (t, from, to, dur, gain) => {
    const k = Math.log(to / from) / dur;
    return (
      gain *
      Math.sin((2 * Math.PI * from * Math.expm1(k * t)) / k) *
      Math.min(1, t / 0.002) *
      Math.exp((-t * 7) / dur)
    );
  };
  for (let i = 0; i < samples.length; i++) {
    const t = i / sampleRate;
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    const noise = (seed >>> 0) / 2147483648 - 1;
    low += 0.16 * (noise - low);
    const snap = (noise - low) * Math.exp(-t * 90) * Math.min(1, t / 0.001);
    let v = 0;
    if (kind === "drop") {
      v =
        sweep(t, 190, 43, 0.2, 0.92) +
        tone(t, 870, 65, 0.3) +
        snap * 0.48 +
        low * Math.exp(-t * 38) * 0.18;
    } else if (kind === "hold") {
      v =
        sweep(t, 420, 1300, 0.13, 0.3) +
        tone(t, 1046.5, 34, 0.15, 0.025) +
        snap * 0.08;
    } else if (kind === "rotate" || kind === "move") {
      v = tone(t, kind === "rotate" ? 980 : 520, 115, 0.16) + snap * 0.1;
    } else if (kind === "count") {
      v = tone(t, 660, 30, 0.42) + tone(t, 1320, 40, 0.15);
    } else if (kind === "combo") {
      const f = NOTES[Math.min(NOTES.length - 1, Math.max(0, level - 1))];
      v =
        tone(t, f, 16, 0.4) +
        tone(t, f * 1.5, 20, 0.19, 0.018) +
        tone(t, f * 2, 24, 0.1, 0.035);
    } else if (kind === "charge") {
      const f = 520 + Math.min(level, 12) * 55;
      v = sweep(t, f, f * 1.7, 0.35, 0.27) + tone(t, f * 2, 16, 0.12, 0.045);
    } else if (kind === "pc" || kind === "go" || kind === "ko") {
      v =
        sweep(t, kind === "ko" ? 210 : 140, 38, 0.5, 0.8) +
        low * Math.exp(-t * 14) * 0.18;
      const pitches =
        kind === "ko"
          ? [523.25, 392, 261.63]
          : [523.25, 659.25, 783.99, 1046.5, 1318.5];
      pitches.forEach((f, n) => {
        v += tone(t, f, 9, 0.25, 0.035 + n * 0.052);
      });
    } else {
      const power = kind === "spin" || kind === "quad";
      v =
        sweep(t, power ? 185 : 160, 42, 0.35, power ? 0.85 : 0.55) +
        snap * 0.38;
      const base =
        kind === "spin" ? 740 : kind === "quad" ? 523.25 : 392 + level * 70;
      [1, 1.5, 2, 2.51].forEach((ratio, n) => {
        v += tone(
          t,
          base * ratio,
          power ? 10 : 17,
          0.22 / (1 + n * 0.4),
          0.015 + n * 0.023,
        );
      });
      if (power) v += (noise - low) * Math.exp(-t * 22) * 0.12;
    }
    samples[i] =
      Math.tanh(v * 1.05) *
      0.92 *
      Math.min(1, t / 0.0015) *
      Math.min(1, (duration - t) / 0.02);
  }
  return samples;
}

export class ArenaAudio {
  constructor() {
    this.ctx = null;
    this.enabled = true;
    this.volume = 0.55;
    this.buffers = new Map();
    this.samples = new Map();
    this.voices = new Set();
    this.ready = Promise.resolve();
    // A worker precomputes PCM; first-use sound synthesis never stalls gameplay.
    if (typeof window !== "undefined" && typeof Worker !== "undefined") {
      this.ready = new Promise((resolve) => {
        try {
          const worker = new Worker("/arena_audio_worker.mjs", {
            type: "module",
          });
          worker.onmessage = ({ data }) => {
            if (data.done) {
              worker.terminate();
              resolve();
            } else this.samples.set(data.key, data.samples);
          };
          worker.onerror = () => {
            worker.terminate();
            resolve();
          };
          worker.postMessage("warm");
        } catch {
          resolve();
        }
      });
    }
  }
  unlock() {
    if (!this.enabled) return;
    if (!this.ctx) {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) return;
      this.ctx = new Context({ latencyHint: "interactive" });
      this.master = this.ctx.createGain();
      this.master.gain.value = this.volume;
      const limiter = this.ctx.createDynamicsCompressor();
      limiter.threshold.value = -10;
      limiter.knee.value = 10;
      limiter.ratio.value = 8;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.11;
      this.master.connect(limiter);
      limiter.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
  }
  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    this.setVolume(this.volume);
  }
  setVolume(volume) {
    this.volume = Math.max(0, Math.min(1, Number(volume) || 0));
    if (this.ctx)
      this.master.gain.setTargetAtTime(
        this.enabled ? this.volume : 0,
        this.ctx.currentTime,
        0.015,
      );
  }
  play(kind, level = 1, pan = 0, delay = 0) {
    if (!this.enabled || !this.volume) return;
    this.unlock();
    if (!this.ctx) return;
    const key = `${kind}/${level}`;
    if (!this.buffers.has(key)) {
      const samples = this.samples.get(key) || synthesize(kind, level, 48000);
      const buffer = this.ctx.createBuffer(1, samples.length, 48000);
      buffer.copyToChannel(samples, 0);
      this.buffers.set(key, buffer);
      if (this.buffers.size > 64)
        this.buffers.delete(this.buffers.keys().next().value);
    }
    if (this.voices.size >= 40) this.voices.values().next().value.stop();
    const source = this.ctx.createBufferSource();
    const gain = this.ctx.createGain();
    const stereo = this.ctx.createStereoPanner();
    stereo.pan.value = pan;
    gain.gain.value = pan > 0 ? 0.48 : 1;
    source.buffer = this.buffers.get(key);
    source.connect(gain);
    gain.connect(stereo);
    stereo.connect(this.master);
    this.voices.add(source);
    source.onended = () => {
      source.disconnect();
      gain.disconnect();
      stereo.disconnect();
      this.voices.delete(source);
    };
    source.start(this.ctx.currentTime + delay);
  }
  preview() {
    this.play("drop");
    this.play("spin", 2, 0, 0.35);
    this.play("combo", 4, 0, 0.7);
  }
}

export const sound = new ArenaAudio();
