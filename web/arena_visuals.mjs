export const COLORS = [
  "#35e0cf",
  "#eed944",
  "#bc64ee",
  "#a3d946",
  "#fb5269",
  "#6c83ee",
  "#ef9d46",
  "#707b86",
];
export const PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"];

export function nextPreview(player, hasStarted) {
  return hasStarted
    ? player.next.slice(0, 5)
    : [player.piece, ...player.next].slice(0, 5);
}

const tiles = new Map();
export function drawMino(ctx, x, y, size, color, ghost = false) {
  if (ghost) {
    ctx.fillStyle = "#ffffff08";
    ctx.fillRect(x + 2, y + 2, size - 4, size - 4);
    ctx.strokeStyle = "#ffffffac";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x + 1.5, y + 1.5, size - 3, size - 3);
    ctx.strokeStyle = "#ffffff43";
    ctx.strokeRect(x + 4, y + 4, size - 8, size - 8);
    return;
  }
  if (!tiles.has(color)) {
    const tile = document.createElement("canvas");
    tile.width = tile.height = 60;
    const c = tile.getContext("2d");
    c.fillStyle = color;
    c.fillRect(1, 1, 58, 58);
    c.fillStyle = "#ffffff58";
    c.beginPath();
    c.moveTo(2, 2);
    c.lineTo(58, 2);
    c.lineTo(51, 9);
    c.lineTo(9, 9);
    c.lineTo(9, 51);
    c.lineTo(2, 58);
    c.fill();
    c.fillStyle = "#00000055";
    c.beginPath();
    c.moveTo(58, 2);
    c.lineTo(58, 58);
    c.lineTo(2, 58);
    c.lineTo(9, 51);
    c.lineTo(51, 51);
    c.lineTo(51, 9);
    c.fill();
    const fill = c.createLinearGradient(0, 10, 0, 51);
    fill.addColorStop(0, "#ffffff12");
    fill.addColorStop(1, "#00000021");
    c.fillStyle = fill;
    c.fillRect(10, 10, 40, 40);
    c.strokeStyle = "#ffffff35";
    c.lineWidth = 1;
    c.strokeRect(11.5, 11.5, 37, 37);
    tiles.set(color, tile);
  }
  ctx.drawImage(tiles.get(color), x, y, size, size);
}

export class ArenaEffects {
  constructor(canvas, wrap) {
    this.canvas = canvas;
    this.wrap = wrap;
    canvas.width = 600;
    canvas.height = 1200;
    this.ctx = canvas.getContext("2d");
    this.mode = "full";
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)");
    this.reset();
  }
  reset() {
    this.particles = [];
    this.beams = [];
    this.rings = [];
    this.trails = [];
    this.shake = null;
    this.last = 0;
    this.hadContent = true;
    this.charge = 0;
  }
  emit(x, y, color, count, now, force = 1) {
    if (this.mode !== "full" || this.reduced.matches) return;
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2,
        speed = (65 + Math.random() * 190) * force;
      this.particles.push({
        x,
        y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 70,
        color,
        born: now,
        life: 300 + Math.random() * 420,
        size: 2 + Math.random() * 5,
        spin: Math.random() * 6,
      });
    }
    if (this.particles.length > 160)
      this.particles.splice(0, this.particles.length - 160);
  }
  drop(active, cells, piece, now) {
    if (this.mode === "off" || !cells?.length) return;
    const color = COLORS[piece];
    const x = cells.reduce((sum, c) => sum + c[0] * 30 + 15, 0) / cells.length;
    const y =
      cells.reduce((sum, c) => sum + (19 - c[1]) * 30 + 15, 0) / cells.length;
    const top = active?.length
      ? Math.max(0, Math.min(...active.map((c) => (19 - c[1]) * 30)))
      : Math.max(0, y - 80);
    for (const col of new Set(cells.map((c) => c[0])))
      this.trails.push({ x: col * 30, top, bottom: y + 15, color, born: now });
    this.trails = this.trails.slice(-24);
    this.rings.push({ x, y, color, born: now, power: 1 });
    this.rings = this.rings.slice(-8);
    this.emit(x, Math.min(598, y), color, 14, now);
    this.shake = { born: now, strength: 2 };
  }
  clear(event, now) {
    if (this.mode === "off" || !event.lines) return;
    const color = event.is_pc
      ? "#ffffff"
      : event.spin
        ? "#c784ff"
        : event.lines >= 4
          ? "#59ffdd"
          : COLORS[event.piece];
    for (const row of event.clear_rows || []) {
      if (row < 0 || row >= 20) continue;
      const y = (19 - row) * 30;
      this.beams.push({ y, color, born: now });
      for (let x = 15; x < 300; x += 45)
        this.emit(
          x,
          y + 15,
          color,
          event.spin || event.lines >= 4 ? 6 : 3,
          now,
          1.2,
        );
    }
    this.beams = this.beams.slice(-8);
    this.shake = {
      born: now,
      strength: Math.min(6, 2 + event.lines + (event.spin ? 1 : 0)),
    };
    this.rings.push({
      x: 150,
      y: 540,
      color,
      born: now,
      power: event.is_pc ? 3 : 2,
    });
    this.rings = this.rings.slice(-8);
  }
  render(now) {
    if (now - this.last < 1000 / 120) return;
    const dt = Math.min(0.035, (now - (this.last || now)) / 1000);
    this.last = now;
    const c = this.ctx;
    const full = this.mode === "full" && !this.reduced.matches;
    const live =
      this.mode !== "off" &&
      (this.particles.length ||
        this.beams.length ||
        this.rings.length ||
        this.trails.length ||
        (full && this.charge >= 4));
    if (!live && !this.hadContent) return;
    this.hadContent = Boolean(live);
    c.setTransform(2, 0, 0, 2, 0, 0);
    c.clearRect(0, 0, 300, 600);
    if (this.mode === "off") {
      this.wrap.style.transform = "";
      return;
    }
    c.save();
    c.globalCompositeOperation = "lighter";
    this.trails = this.trails.filter((p) => now - p.born < 170);
    for (const p of this.trails) {
      c.globalAlpha = 0.28 * (1 - (now - p.born) / 170);
      c.fillStyle = p.color;
      c.fillRect(p.x + 5, p.top, 20, Math.max(0, p.bottom - p.top));
    }
    this.beams = this.beams.filter((p) => now - p.born < 250);
    for (const p of this.beams) {
      const life = 1 - (now - p.born) / 250;
      c.globalAlpha = life * 0.85;
      c.fillStyle = p.color;
      c.fillRect(0, p.y + 15 - life * 14, 300, life * 28);
      c.fillStyle = "#fff";
      c.fillRect(0, p.y + 12, 300, 6 * life);
    }
    this.rings = this.rings.filter((p) => now - p.born < 350);
    if (full)
      for (const p of this.rings) {
        const age = (now - p.born) / 350;
        c.globalAlpha = (1 - age) * 0.55;
        c.strokeStyle = p.color;
        c.lineWidth = 2 * (1 - age);
        c.beginPath();
        c.ellipse(
          p.x,
          p.y,
          10 + age * 85 * p.power,
          3 + age * 20,
          0,
          0,
          2 * Math.PI,
        );
        c.stroke();
      }
    this.particles = this.particles.filter((p) => now - p.born < p.life);
    if (full)
      for (const p of this.particles) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vy += 230 * dt;
        c.globalAlpha = (1 - (now - p.born) / p.life) ** 1.3;
        c.fillStyle = p.color;
        c.strokeStyle = "#fff";
        c.save();
        c.translate(p.x, p.y);
        c.rotate(p.spin + now * 0.002);
        c.fillRect(-p.size / 2, -p.size / 2, p.size, p.size);
        if (p.size > 5) {
          c.lineWidth = 0.7;
          c.strokeRect(-p.size / 2, -p.size / 2, p.size, p.size);
        }
        c.restore();
      }
    if (full && this.charge >= 4) {
      c.strokeStyle = "#5fffd5";
      c.lineWidth = 1.5;
      for (let i = 0; i < 12; i++) {
        const y = (i * 53 + now * 0.065) % 600;
        c.globalAlpha = 0.3 + 0.3 * Math.sin(now * 0.004 + i);
        const x = i % 2 ? 297 : 3;
        c.strokeRect(x - 3, y, 6, 6);
      }
    }
    c.restore();
    const age = this.shake ? now - this.shake.born : 999;
    this.wrap.style.transform =
      full && age < 180
        ? `translateY(${(Math.sin(age * 0.1) * this.shake.strength * (1 - age / 180)).toFixed(2)}px)`
        : "";
  }
}
