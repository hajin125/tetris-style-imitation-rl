import { sound } from '/sound.js';

const $ = id => document.getElementById(id);

// Authentic TETR.IO-inspired piece palette: I, O, T, S, Z, J, L, Garbage(8)
const PIECE_COLORS = ['#31c7ef', '#f7d308', '#b95ce4', '#42c75a', '#f03848', '#4a78f0', '#f28826', '#6e7a8c'];
const NAMES = ['I', 'O', 'T', 'S', 'Z', 'J', 'L'];
const SHAPES = [
  [[0, 0], [1, 0], [2, 0], [3, 0]],
  [[0, 0], [1, 0], [0, 1], [1, 1]],
  [[0, 0], [1, 0], [2, 0], [1, 1]],
  [[0, 0], [1, 0], [1, 1], [2, 1]],
  [[0, 1], [1, 1], [1, 0], [2, 0]],
  [[0, 1], [0, 0], [1, 0], [2, 0]],
  [[2, 1], [0, 0], [1, 0], [2, 0]],
];

const COMBO_COLORS = [
  '#63d8ff', '#5ee6b5', '#8ef06e', '#ffe052', '#ffb03b',
  '#ff7a3b', '#ff4d6d', '#ff5ce1', '#d980ff', '#ffffff',
];

const percent = (value, digits = 1) => Number.isFinite(value) ? (value * 100).toFixed(digits) + '%' : '—';
const architectureLabel = value => String(value ?? '').split(':').pop().replace(/Policy$/, '');
const shortModelId = id => String(id ?? '').replace(/^runs\//, '');

function formatClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

async function api(path, body) {
  const response = await fetch(
    path,
    body === undefined
      ? {}
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
  );
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `요청 실패 (${response.status})`);
  return data;
}

function showError(error) {
  const el = $('error');
  el.textContent = error.message || String(error);
  el.hidden = false;
  pauseBattle();
  pauseSolo();
}
function clearError() {
  $('error').hidden = true;
}

/* ==================== TETR.IO MINO & BOARD FX RENDERER ==================== */

function drawTile(ctx, x, y, size, color, ghost = false, isGarbage = false) {
  if (ghost) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(x + 2.5, y + 2.5, size - 5, size - 5);
    ctx.fillStyle = color + '26';
    ctx.fillRect(x + 2.5, y + 2.5, size - 5, size - 5);
    return;
  }
  ctx.fillStyle = color;
  ctx.fillRect(x + 0.8, y + 0.8, size - 1.6, size - 1.6);

  // Top & left specular highlight
  ctx.fillStyle = isGarbage ? 'rgba(255,255,255,0.16)' : 'rgba(255,255,255,0.32)';
  ctx.fillRect(x + 1.5, y + 1.5, size - 3, Math.max(2.5, size * 0.14));
  ctx.fillRect(x + 1.5, y + 1.5, Math.max(2, size * 0.11), size - 3);

  // Bottom & right bevel shadow
  ctx.fillStyle = isGarbage ? 'rgba(0,0,0,0.42)' : 'rgba(0,0,0,0.30)';
  ctx.fillRect(x + 1.5, y + size - Math.max(2.5, size * 0.15) - 1, size - 3, Math.max(2.5, size * 0.15));
  ctx.fillRect(x + size - Math.max(2, size * 0.12) - 1, y + 1.5, Math.max(2, size * 0.12), size - 3);

  // Inner glossy center facet
  ctx.fillStyle = isGarbage ? 'rgba(20,26,34,0.22)' : 'rgba(255,255,255,0.08)';
  const pad = Math.max(4, size * 0.24);
  ctx.fillRect(x + pad, y + pad, size - pad * 2, size - pad * 2);
}

function drawMiniPiece(canvas, piece) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (piece === 7 || piece === undefined || piece === null || piece < 0 || piece > 6) return;
  const cells = SHAPES[piece];
  const minX = Math.min(...cells.map(c => c[0]));
  const maxX = Math.max(...cells.map(c => c[0]));
  const minY = Math.min(...cells.map(c => c[1]));
  const maxY = Math.max(...cells.map(c => c[1]));
  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const size = Math.min((canvas.width - 12) / 4, (canvas.height - 10) / 2.3, 17);
  const ox = (canvas.width - w * size) / 2 - minX * size;
  const oy = (canvas.height - h * size) / 2;
  for (const [cx, cy] of cells) {
    drawTile(ctx, ox + cx * size, oy + (maxY - cy) * size, size, PIECE_COLORS[piece], false, false);
  }
}

class BoardFX {
  constructor(canvas, shellEl, spikeEl, calloutEl) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.shell = shellEl;
    this.spikeEl = spikeEl;
    this.calloutEl = calloutEl;
    this.board = Array.from({ length: 40 }, () => Array(10).fill(0));
    this.ghost = null;
    this.danger = false;
    this.surgeCharged = false;

    this.trails = [];
    this.flashes = [];
    this.rowSweeps = [];
    this.particles = [];
    this.moveAnim = null;
    this.shakeX = 0;
    this.shakeY = 0;
    this.shakeVelX = 0;
    this.shakeVelY = 0;
    this.flashOverlay = 0;
    this.flashColor = '#ffffff';
  }

  setState(board, { ghost = null, danger = false, surgeCharged = false } = {}) {
    if (board) this.board = board;
    this.ghost = ghost;
    this.danger = danger;
    this.surgeCharged = surgeCharged;
    if (this.shell) {
      this.shell.classList.toggle('danger-aura', danger);
      this.shell.classList.toggle('surge-aura', surgeCharged && !danger);
    }
  }

  clearFX() {
    this.trails = [];
    this.flashes = [];
    this.rowSweeps = [];
    this.particles = [];
    this.moveAnim = null;
    this.shakeX = this.shakeY = 0;
    this.flashOverlay = 0;
    if (this.calloutEl) this.calloutEl.replaceChildren();
    if (this.spikeEl) this.spikeEl.replaceChildren();
  }

  _finishMoveAnim(now) {
    if (!this.moveAnim) return;
    const anim = this.moveAnim;
    this.moveAnim = null;
    this._fireImpactFX(anim.ev, now, anim.isHardDrop);
  }

  _fireImpactFX(ev, now, isHardDrop = true) {
    if (!ev) return;
    const size = this.canvas.width / 10;
    const pIdx = NAMES.indexOf(ev.piece);
    const color = PIECE_COLORS[pIdx] || '#ffffff';
    const isSpin = ev.spin === 'full' || ev.spin === 'mini';

    // 1. Landing cell glow (+ vertical light beam ONLY for genuine hard drops)
    if (Array.isArray(ev.cells) && ev.cells.length) {
      const colTop = {};
      for (const [cx, cy] of ev.cells) {
        if (colTop[cx] === undefined || cy < colTop[cx]) colTop[cx] = cy;
        this.flashes.push({ x: cx, y: cy, color: isSpin ? '#f2c7ff' : color, t0: now, dur: isSpin ? 190 : 140 });
      }
      if (isHardDrop) {
        for (const [cxStr, minY] of Object.entries(colTop)) {
          this.trails.push({ x: Number(cxStr), y: minY, color, t0: now, dur: 170 });
        }
      }
    }

    // Subtle lock recoil
    this.addShake(0, isHardDrop ? 3.2 : 2.2);

    // 2. Line clear row sweeps & sparks
    const rows = ev.cleared_rows || [];
    if (rows.length > 0) {
      const isSurge = (ev.surge_attack || 0) > 0;
      const sweepColor = ev.is_pc
        ? '#fff59d'
        : isSurge
          ? '#ffd154'
          : isSpin
            ? '#d980ff'
            : rows.length >= 4
              ? '#5ce6ff'
              : '#c9e8ff';
      for (const ry of rows) {
        if (ry >= 0 && ry < 20) {
          this.rowSweeps.push({ y: ry, color: sweepColor, t0: now, dur: isSurge || ev.is_pc ? 360 : 240 });
          const py = (19 - ry + 0.5) * size;
          const count = isSurge ? 22 : (isSpin || rows.length >= 4 ? 14 : 7);
          for (let i = 0; i < count; i++) {
            const px = Math.random() * this.canvas.width;
            const angle = (Math.random() - 0.5) * Math.PI * 1.4 - Math.PI * 0.5;
            const spd = 1.2 + Math.random() * (isSurge ? 5.8 : 3.6);
            this.particles.push({
              x: px,
              y: py,
              vx: Math.cos(angle) * spd,
              vy: Math.sin(angle) * spd,
              size: 2.2 + Math.random() * 3.8,
              color: i % 3 === 0 ? '#ffffff' : sweepColor,
              t0: now,
              dur: 380 + Math.random() * 280,
            });
          }
        }
      }
      if (isSpin) this.addShake((Math.random() - 0.5) * 8, 4.5);
      if (rows.length >= 4) this.addShake(0, 7.5);
    }

    // 3. Surge explosion & Perfect Clear flash
    if ((ev.surge_attack || 0) > 0) {
      this.flashOverlay = 0.55;
      this.flashColor = '#ffd04d';
      this.addShake((Math.random() - 0.5) * 16, 11);
      this._spawnCenterBurst('#ffcf4d', '#ffffff', 34, now);
    } else if (ev.is_pc) {
      this.flashOverlay = 0.6;
      this.flashColor = '#fff59d';
      this.addShake(0, 10);
      this._spawnCenterBurst('#fff59d', '#74e9ff', 40, now);
    }

    // 4. Garbage tanking impact
    if ((ev.tanked || 0) > 0) {
      const mag = Math.min(14, 3 + ev.tanked * 1.6);
      this.addShake((Math.random() - 0.5) * mag, -mag * 0.85);
      if (ev.tanked >= 4) {
        this.flashOverlay = 0.34;
        this.flashColor = '#ff3b5c';
      }
    }
  }

  triggerMoveFX(ev, speedScale = 1.0) {
    if (!ev) return;
    const now = performance.now();
    if (this.moveAnim) {
      this._finishMoveAnim(now);
    }

    const pIdx = NAMES.indexOf(ev.piece);
    const color = PIECE_COLORS[pIdx] || '#ffffff';
    const isSpin = ev.spin === 'full' || ev.spin === 'mini';
    const hasPath = Array.isArray(ev.move_path) && ev.move_path.length >= 2 && Array.isArray(ev.before_board);

    if (hasPath) {
      const scale = Math.max(0.25, Math.min(4.0, Number(speedScale) || 1.0));
      const path = ev.move_path;
      const lastAct = path[path.length - 1].action;
      const isHardDrop = lastAct === 'hard_drop';

      let dropCount = 0;
      for (const s of path) {
        if (s.action === 'drop') dropCount++;
      }
      const perDrop = dropCount > 0 ? Math.min(11, 72 / dropCount) : 10;

      const rawDurs = path.map((s, idx) => {
        const act = s.action;
        const nextAct = idx + 1 < path.length ? path[idx + 1].action : null;
        if (idx === path.length - 1) {
          if (act === 'hard_drop') return 14;
          if (isSpin) return 56;
          return 32;
        }
        if (isSpin && idx === path.length - 2 && nextAct === 'rot') {
          return 56; // crisp grid-aligned beat right before the spin snap
        }
        if (act === 'drop') return perDrop;
        return 14;
      });

      const scaledDurs = rawDurs.map(d => d / scale);
      const rawTotal = scaledDurs.reduce((a, b) => a + b, 0);
      const maxTotal = (isHardDrop ? 120 : (isSpin ? 230 : 185)) / scale;
      const compress = rawTotal > maxTotal ? maxTotal / rawTotal : 1.0;

      let cursor = 0;
      const steps = path.map((s, idx) => {
        const dur = scaledDurs[idx] * compress;
        const item = { ...s, start: cursor, end: cursor + dur };
        cursor += dur;
        return item;
      });

      this.moveAnim = {
        beforeBoard: ev.before_board,
        steps,
        totalDur: cursor,
        color,
        spin: ev.spin,
        isHardDrop,
        ev,
        t0: now,
      };
    } else {
      this._fireImpactFX(ev, now, !isSpin);
    }

    // 5. Left callout stack (Clear / Spin / Combo / Surge / Cancel)
    this._pushCallouts(ev);

    // 6. Floating TETR.IO SPIKE counter on board (authentic >= 5 threshold)
    const spikeVal = ev.spike_total || 0;
    const rawAtk = ev.raw_attack ?? ev.attack ?? 0;
    const displaySpike = Math.max(spikeVal, rawAtk);
    if (displaySpike >= 5) {
      this._showSpike(displaySpike, (ev.surge_attack || 0) > 0);
    }
  }

  _spawnCenterBurst(c1, c2, count, now) {
    const cx = this.canvas.width / 2;
    const cy = this.canvas.height * 0.52;
    for (let i = 0; i < count; i++) {
      const a = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.25;
      const spd = 2.0 + Math.random() * 6.5;
      this.particles.push({
        x: cx,
        y: cy,
        vx: Math.cos(a) * spd,
        vy: Math.sin(a) * spd,
        size: 3 + Math.random() * 4.5,
        color: i % 2 === 0 ? c1 : c2,
        t0: now,
        dur: 460 + Math.random() * 320,
      });
    }
  }

  addShake(dx, dy) {
    this.shakeX = Math.max(-14, Math.min(14, this.shakeX + dx));
    this.shakeY = Math.max(-14, Math.min(14, this.shakeY + dy));
  }

  _addCallout(text, cls, inlineColor = null) {
    if (!this.calloutEl) return;
    const el = document.createElement('div');
    el.className = `callout-item ${cls}`;
    el.textContent = text;
    if (inlineColor) el.style.color = inlineColor;
    this.calloutEl.prepend(el);
    while (this.calloutEl.children.length > 5) {
      this.calloutEl.lastElementChild.remove();
    }
    setTimeout(() => el.remove(), 1480);
  }

  _pushCallouts(ev) {
    if (ev.is_pc) {
      this._addCallout('PERFECT CLEAR!', 'callout-pc');
    } else if (ev.clear_label) {
      const cls = ev.spin ? 'callout-spin' : (ev.lines >= 4 ? 'callout-quad' : 'callout-clear');
      this._addCallout(ev.clear_label, cls);
    }
    const combo = ev.combo_after ?? ev.combo ?? -1;
    if (combo >= 1) {
      const col = COMBO_COLORS[Math.min(combo - 1, COMBO_COLORS.length - 1)];
      this._addCallout(`COMBO x${combo}`, 'callout-combo', col);
    }
    if ((ev.surge_attack || 0) > 0) {
      this._addCallout(`⚡ SURGE +${ev.surge_attack}`, 'callout-surge');
    } else if (ev.b2b_broken && (ev.b2b_before || 0) >= 2) {
      this._addCallout('B2B BREAK', 'callout-break');
    }
    if ((ev.canceled || 0) > 0) {
      this._addCallout(`🛡 CANCEL -${ev.canceled}`, 'callout-cancel');
    } else if (ev.combo_blocked) {
      this._addCallout('BLOCKED', 'callout-cancel');
    }
  }

  _showSpike(val, isSurge) {
    if (!this.spikeEl) return;
    this.spikeEl.replaceChildren();
    const el = document.createElement('div');
    el.className = 'spike-badge';
    let px = 40;
    let color = '#e4f6ff';
    let glow = 'rgba(92, 200, 255, 0.85)';
    let sub = isSurge ? 'SURGE' : 'SPIKE';
    if (val >= 18) {
      px = 68; color = '#fff0ff'; glow = 'rgba(255, 70, 210, 0.95)'; sub = isSurge ? 'SURGE OVERDRIVE' : 'MASSIVE SPIKE';
    } else if (val >= 12) {
      px = 58; color = '#ffe580'; glow = 'rgba(255, 130, 40, 0.95)'; sub = isSurge ? 'B2B SURGE' : 'BIG SPIKE';
    } else if (val >= 8) {
      px = 48; color = '#ffda6b'; glow = 'rgba(255, 195, 55, 0.88)'; sub = isSurge ? 'B2B SURGE' : 'SPIKE';
    }
    el.style.fontSize = `${px}px`;
    el.style.color = color;
    el.style.textShadow = `0 0 18px ${glow}, 0 2px 6px rgba(0,0,0,0.85)`;
    el.innerHTML = `${sub ? `<span class="spike-sub">${sub}</span>` : ''}${val}`;
    this.spikeEl.append(el);
    setTimeout(() => { if (el.parentElement) el.remove(); }, 1060);
  }

  render(now) {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    const size = W / 10;

    // Background + subtle TETR.IO grid
    ctx.fillStyle = '#05080e';
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = '#141e2b';
    ctx.lineWidth = 0.7;
    for (let x = 0; x <= 10; x++) {
      ctx.beginPath(); ctx.moveTo(x * size, 0); ctx.lineTo(x * size, H); ctx.stroke();
    }
    for (let y = 0; y <= 20; y++) {
      ctx.beginPath(); ctx.moveTo(0, y * size); ctx.lineTo(W, y * size); ctx.stroke();
    }

    // Danger red pulse tint when stacked near top
    if (this.danger) {
      const pulse = 0.08 + 0.06 * Math.sin(now * 0.01);
      const grad = ctx.createLinearGradient(0, 0, 0, H * 0.45);
      grad.addColorStop(0, `rgba(255, 45, 85, ${pulse * 2.2})`);
      grad.addColorStop(1, 'rgba(255, 45, 85, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H * 0.45);
    }

    // Hard-drop vertical light trails (under blocks)
    this.trails = this.trails.filter(tr => {
      const p = (now - tr.t0) / tr.dur;
      if (p >= 1) return false;
      const bottomPx = (20 - Math.max(0, tr.y)) * size;
      const grad = ctx.createLinearGradient(0, Math.max(0, bottomPx - size * 9), 0, bottomPx);
      grad.addColorStop(0, 'rgba(255,255,255,0)');
      grad.addColorStop(1, tr.color);
      ctx.save();
      ctx.globalAlpha = (1 - p) * 0.34;
      ctx.fillStyle = grad;
      ctx.fillRect(tr.x * size + 2, Math.max(0, bottomPx - size * 9), size - 4, Math.min(bottomPx, size * 9));
      ctx.restore();
      return true;
    });

    // Advance spin/tuck path animation if active
    if (this.moveAnim && (now - this.moveAnim.t0) >= this.moveAnim.totalDur) {
      this._finishMoveAnim(now);
    }
    const activeAnim = this.moveAnim;
    const renderBoard = activeAnim ? activeAnim.beforeBoard : this.board;

    // Occupied blocks (pre-clear board during spin/tuck phase so overhang & cleared rows stay intact)
    for (let y = 0; y < 20; y++) {
      const row = renderBoard[y];
      if (!row) continue;
      for (let x = 0; x < 10; x++) {
        const val = row[x];
        if (val) {
          const isGb = val === 8;
          drawTile(ctx, x * size, (19 - y) * size, size, PIECE_COLORS[val - 1] || '#6e7a8c', false, isGb);
        }
      }
    }

    // Animated spin / overhang-tuck piece overlay
    if (activeAnim) {
      this._renderMoveAnim(ctx, activeAnim, now, size);
    }

    // Optional ghost preview (used in Solo candidate inspect)
    if (!activeAnim && this.ghost && Array.isArray(this.ghost.cells)) {
      const gc = PIECE_COLORS[NAMES.indexOf(this.ghost.piece)] || '#ffffff';
      for (const [gx, gy] of this.ghost.cells) {
        if (gy >= 0 && gy < 20) {
          drawTile(ctx, gx * size, (19 - gy) * size, size, gc, true, false);
        }
      }
    }

    // Landing block highlight pop
    this.flashes = this.flashes.filter(fl => {
      const p = (now - fl.t0) / fl.dur;
      if (p >= 1) return false;
      if (fl.y >= 0 && fl.y < 20) {
        ctx.save();
        ctx.globalAlpha = (1 - p) * 0.65;
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(fl.x * size + 1, (19 - fl.y) * size + 1, size - 2, size - 2);
        ctx.restore();
      }
      return true;
    });

    // Line-clear horizontal glowing sweeps
    this.rowSweeps = this.rowSweeps.filter(sw => {
      const p = (now - sw.t0) / sw.dur;
      if (p >= 1) return false;
      const py = (19 - sw.y) * size;
      ctx.save();
      ctx.globalAlpha = (1 - p) * 0.85;
      ctx.fillStyle = sw.color;
      const h = size * (1 - p * 0.55);
      ctx.fillRect(0, py + (size - h) / 2, W, h);
      ctx.restore();
      return true;
    });

    // Flying sparks/particles
    this.particles = this.particles.filter(pt => {
      const p = (now - pt.t0) / pt.dur;
      if (p >= 1) return false;
      pt.x += pt.vx;
      pt.y += pt.vy;
      pt.vy += 0.12;
      ctx.save();
      ctx.globalAlpha = (1 - p);
      ctx.fillStyle = pt.color;
      const s = pt.size * (1 - p * 0.45);
      ctx.fillRect(pt.x - s / 2, pt.y - s / 2, s, s);
      ctx.restore();
      return true;
    });

    // Full-board surge/impact flash
    if (this.flashOverlay > 0.01) {
      ctx.save();
      ctx.globalAlpha = this.flashOverlay;
      ctx.fillStyle = this.flashColor;
      ctx.fillRect(0, 0, W, H);
      ctx.restore();
      this.flashOverlay *= 0.84;
    }

    // Damped board shake transform
    if (this.shell) {
      if (Math.abs(this.shakeX) > 0.15 || Math.abs(this.shakeY) > 0.15) {
        this.shell.style.transform = `translate(${this.shakeX.toFixed(1)}px, ${this.shakeY.toFixed(1)}px)`;
        this.shakeX *= 0.72;
        this.shakeY *= 0.72;
      } else if (this.shell.style.transform) {
        this.shakeX = this.shakeY = 0;
        this.shell.style.transform = '';
      }
    }
  }

  _renderMoveAnim(ctx, anim, now, size) {
    const el = Math.max(0, now - anim.t0);
    const steps = anim.steps;
    let idx = steps.length - 1;
    for (let i = 0; i < steps.length; i++) {
      if (el < steps[i].end) {
        idx = i;
        break;
      }
    }
    const step = steps[idx];
    const isFinal = idx === steps.length - 1;
    const isSpin = anim.spin === 'full' || anim.spin === 'mini';

    // 1. Authentic Jstris/TETR.IO Ghost piece directly below the active moving tetromino
    if (!isFinal && Array.isArray(step.cells)) {
      let dropDist = 0;
      while (dropDist < 40) {
        const nextD = dropDist + 1;
        let canDrop = true;
        for (const [cx, cy] of step.cells) {
          const ny = cy - nextD;
          if (ny < 0 || (ny < 40 && anim.beforeBoard[ny] && anim.beforeBoard[ny][cx])) {
            canDrop = false;
            break;
          }
        }
        if (!canDrop) break;
        dropDist = nextD;
      }
      if (dropDist > 0) {
        for (const [cx, cy] of step.cells) {
          const gy = cy - dropDist;
          if (gy >= 0 && gy < 20) {
            drawTile(ctx, cx * size, (19 - gy) * size, size, anim.color, true, false);
          }
        }
      }
    }

    // 2. Crisp 100% integer-grid solid active tetromino (no off-grid rotation/lerp)
    for (const [cx, cy] of step.cells) {
      if (cy >= 0 && cy < 20) {
        drawTile(ctx, cx * size, (19 - cy) * size, size, anim.color, false, false);
        if (isFinal && isSpin) {
          ctx.save();
          ctx.fillStyle = 'rgba(255, 255, 255, 0.28)';
          ctx.fillRect(cx * size + 1, (19 - cy) * size + 1, size - 2, size - 2);
          ctx.restore();
        }
      }
    }
  }
}

/* ==================== GLOBAL 1v1 ATTACK PROJECTILE FX ==================== */

class ArenaBeamFX {
  constructor(canvas, stageEl) {
    this.canvas = canvas;
    this.stage = stageEl;
    this.ctx = canvas.getContext('2d');
    this.beams = [];
    this.rings = [];
  }

  resize() {
    if (!this.stage) return;
    const r = this.stage.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      if (this.canvas.width !== Math.round(r.width) || this.canvas.height !== Math.round(r.height)) {
        this.canvas.width = Math.round(r.width);
        this.canvas.height = Math.round(r.height);
      }
    }
  }

  _relCenter(el) {
    const sr = this.stage.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    return { x: r.left - sr.left + r.width / 2, y: r.top - sr.top + r.height / 2 };
  }

  launchAttack(fromSide, amount, isSurge) {
    if (!amount || amount <= 0) return;
    this.resize();
    const srcEl = $(`p${fromSide}-shell`);
    const dstEl = $(`p${1 - fromSide}-gb-meter`);
    if (!srcEl || !dstEl) return;
    const p0 = this._relCenter(srcEl);
    const p2 = this._relCenter(dstEl);
    const now = performance.now();
    const orbs = Math.min(7, Math.max(1, Math.ceil(amount / 2)));
    for (let i = 0; i < orbs; i++) {
      const arcLift = (isSurge ? -110 : -65) - Math.random() * 55;
      this.beams.push({
        x0: p0.x + (Math.random() - 0.5) * 30,
        y0: p0.y + (Math.random() - 0.5) * 60,
        cx: (p0.x + p2.x) / 2,
        cy: Math.min(p0.y, p2.y) + arcLift,
        x1: p2.x,
        y1: p2.y + (Math.random() - 0.5) * 70,
        color: isSurge ? '#ffd147' : (fromSide === 0 ? '#5cc8ff' : '#ff5e7e'),
        glow: isSurge ? '#ff9900' : '#ff3b5c',
        radius: isSurge ? 7.5 : Math.min(7, 3.5 + amount * 0.35),
        t0: now + i * 32,
        dur: isSurge ? 380 : 310,
        isSurge,
        impactDone: false,
      });
    }
  }

  launchCancelBurst(side, canceled) {
    if (!canceled || canceled <= 0) return;
    this.resize();
    const el = $(`p${side}-gb-meter`);
    if (!el) return;
    const pt = this._relCenter(el);
    this.rings.push({
      x: pt.x, y: pt.y, color: '#69e8ff', t0: performance.now(), dur: 320, maxR: 28 + canceled * 3,
    });
  }

  clear() {
    this.beams = [];
    this.rings = [];
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  render(now) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    this.beams = this.beams.filter(b => {
      if (now < b.t0) return true;
      const p = (now - b.t0) / b.dur;
      if (p >= 1) {
        if (!b.impactDone) {
          b.impactDone = true;
          this.rings.push({
            x: b.x1,
            y: b.y1,
            color: b.isSurge ? '#ffd147' : '#ff4d6d',
            t0: now,
            dur: b.isSurge ? 360 : 230,
            maxR: b.isSurge ? 44 : 24,
          });
        }
        return false;
      }
      const u = 1 - p;
      const x = u * u * b.x0 + 2 * u * p * b.cx + p * p * b.x1;
      const y = u * u * b.y0 + 2 * u * p * b.cy + p * p * b.y1;

      // Comet tail
      const tp = Math.max(0, p - 0.14);
      const tu = 1 - tp;
      const tx = tu * tu * b.x0 + 2 * tu * tp * b.cx + tp * tp * b.x1;
      const ty = tu * tu * b.y0 + 2 * tu * tp * b.cy + tp * tp * b.y1;

      ctx.save();
      ctx.strokeStyle = b.color;
      ctx.lineWidth = b.radius * 1.15;
      ctx.lineCap = 'round';
      ctx.shadowColor = b.glow;
      ctx.shadowBlur = b.isSurge ? 18 : 12;
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(x, y);
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(x, y, b.radius * 0.65, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return true;
    });

    this.rings = this.rings.filter(r => {
      const p = (now - r.t0) / r.dur;
      if (p >= 1) return false;
      ctx.save();
      ctx.globalAlpha = 1 - p;
      ctx.strokeStyle = r.color;
      ctx.lineWidth = 3.2 * (1 - p);
      ctx.beginPath();
      ctx.arc(r.x, r.y, 4 + r.maxR * p, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      return true;
    });
  }
}

/* ==================== GLOBAL APP STATE ==================== */

let models = [];
let activeTab = 'battle';

// 1v1 Battle State
let battleId = null;
let battleState = null;
let battlePlaying = false;
let battleBusy = false;
let battleNextAt = 0;
let battlePrevTime = 0;

// Solo State
let gameId = null;
let soloState = null;
let soloPlaying = false;
let soloBusy = false;
let soloActiveCandidate = 0;
let soloPolicyId = null;
let soloPolicyEpoch = null;
let soloPolicyScore = null;
let soloLastStep = 0;

const p0FX = new BoardFX($('p0-board'), $('p0-shell'), $('p0-spike'), $('p0-callouts'));
const p1FX = new BoardFX($('p1-board'), $('p1-shell'), $('p1-spike'), $('p1-callouts'));
const soloFX = new BoardFX($('board'), $('solo-shell'), $('solo-spike'), $('solo-callouts'));
const arenaFX = new ArenaBeamFX($('fx-canvas'), $('arena-stage'));

/* ==================== SHARED UI CONTROLS ==================== */

function updateSoundBtn() {
  const btn = $('sound-toggle');
  btn.textContent = sound.enabled ? '🔊 ON' : '🔇 OFF';
  btn.classList.toggle('muted', !sound.enabled);
  btn.setAttribute('aria-pressed', String(sound.enabled));
}
$('sound-toggle').onclick = () => {
  sound.setEnabled(!sound.enabled);
  if (sound.enabled) sound.unlock();
  updateSoundBtn();
};
$('sound-volume').oninput = e => {
  sound.setVolume(Number(e.target.value) / 100);
};
document.addEventListener('pointerdown', () => sound.unlock(), { once: true });

function switchTab(tab) {
  activeTab = tab;
  const isBattle = tab === 'battle';
  $('battle-view').hidden = !isBattle;
  $('solo-view').hidden = isBattle;
  $('tab-battle').classList.toggle('active', isBattle);
  $('tab-solo').classList.toggle('active', !isBattle);
  $('tab-battle').setAttribute('aria-selected', String(isBattle));
  $('tab-solo').setAttribute('aria-selected', String(!isBattle));
  if (isBattle) {
    pauseSolo();
    arenaFX.resize();
    if (!battleId && models.length) startBattle();
  } else {
    pauseBattle();
    if (!gameId && models.length) newSoloGame();
  }
}
$('tab-battle').onclick = () => switchTab('battle');
$('tab-solo').onclick = () => switchTab('solo');

/* ==================== MODEL LIST & SMART DEFAULTS ==================== */

const HEURISTIC_CHOICES = [
  { id: 'heuristic_aggro', text: 'Heuristic · Aggro (공격형)' },
  { id: 'heuristic_spike', text: 'Heuristic · Spike (클린 4줄형)' },
  { id: 'heuristic_downstack', text: 'Heuristic · Downstack (생존형)' },
];

function fillSelectWithModels(selectEl, available, includeAllHeuristics = true, preferredIds = []) {
  const prev = selectEl.value;
  selectEl.replaceChildren();
  for (const row of available) {
    const opt = document.createElement('option');
    opt.value = row.id;
    opt.textContent = `${architectureLabel(row.model)} · ${shortModelId(row.id)}`;
    selectEl.append(opt);
  }
  if (includeAllHeuristics) {
    for (const h of HEURISTIC_CHOICES) {
      const opt = document.createElement('option');
      opt.value = h.id;
      opt.textContent = h.text;
      selectEl.append(opt);
    }
  } else {
    const opt = document.createElement('option');
    opt.value = 'heuristic';
    opt.textContent = '휴리스틱 · 비교 기준';
    selectEl.append(opt);
  }
  const values = [...selectEl.options].map(o => o.value);
  if (prev && values.includes(prev)) {
    selectEl.value = prev;
  } else {
    const match = preferredIds.find(id => values.includes(id));
    if (match) selectEl.value = match;
  }
}

async function refreshModels() {
  const result = await api('/api/models');
  models = result.models;
  $('device-badge').textContent = `로컬 (${String(result.device || 'cpu').toUpperCase()})`;
  const available = models.filter(r => r.available);

  fillSelectWithModels($('b-p1-model'), available, true, [
    'runs/rl_alien/rust_6ply_s2',
    'runs/rl_alien/numba_5ply_s2',
    'runs/stage2_bc_v4/bc_v4_hybrid_opp232k',
    'runs/stage2_bc_v3',
    'runs/stage2_bc_expanded',
  ]);
  fillSelectWithModels($('b-p2-model'), available, true, [
    'runs/rl_v4/v4_gail_dg_ppo_seed42',
    'runs/rl_v4/v4_dg_ppo_s0.45_d0.015_seed42',
    'runs/rl_v3/v3_dg_ppo_s0.45_d0.015_seed42',
    'runs/rl_v3/v3_gail_dg_ppo_seed42',
    'runs/5han/v29/archive_pretrain_seed42',
    'heuristic_spike',
  ]);
  fillSelectWithModels($('model'), available, false, [
    'runs/stage2_bc_v3',
    'runs/stage2_bc_expanded',
    'runs/stage2_bc',
  ]);
  renderSoloMetrics();
}

/* ==================== 1v1 BATTLE LOGIC ==================== */

function pauseBattle() {
  battlePlaying = false;
  $('b-play').textContent = '▶ 대전 시작';
  $('b-play').setAttribute('aria-pressed', 'false');
  if (battleState && !battleState.game_over) {
    $('b-status').textContent = '일시정지';
  }
}

function setBattleBusy(flag) {
  battleBusy = flag;
  ['b-new', 'b-swap', 'b-p1-model', 'b-p2-model', 'b-seed', 'b-limit', 'b-p1-pps', 'b-p2-pps', 'b-p1-temp', 'b-p2-temp']
    .forEach(id => $(id).disabled = flag);
  $('b-step').disabled = flag || !battleState || battleState.game_over;
  $('b-play').disabled = !battleState || battleState.game_over;
}

function updateB2BBox(prefix, b2b, surgeCharge) {
  const box = $(`${prefix}-b2b-box`);
  const title = $(`${prefix}-b2b-val`);
  const surge = $(`${prefix}-surge-val`);
  if (b2b > 0) {
    box.hidden = false;
    title.textContent = `B2B x${b2b}`;
    const charged = surgeCharge > 0;
    box.classList.toggle('charged', charged);
    surge.hidden = !charged;
    if (charged) surge.textContent = `⚡ SURGE +${surgeCharge}`;
  } else {
    box.hidden = true;
    box.classList.remove('charged');
  }
}

function appendCombatLog(ev) {
  if (!ev) return;
  const parts = [];
  if (ev.is_pc) parts.push('PERFECT CLEAR');
  else if (ev.clear_label && (ev.spin || ev.lines >= 4 || (ev.raw_attack || 0) >= 3)) parts.push(ev.clear_label);
  if ((ev.surge_attack || 0) > 0) parts.push(`⚡SURGE +${ev.surge_attack}`);
  if ((ev.combo_after || 0) >= 3) parts.push(`${ev.combo_after} COMBO`);
  if ((ev.raw_attack || 0) >= 4 && !ev.surge_attack) parts.push(`+${ev.raw_attack} ATK`);
  if ((ev.canceled || 0) >= 3) parts.push(`🛡-${ev.canceled}`);
  if ((ev.tanked || 0) >= 4) parts.push(`💥TANK ${ev.tanked}`);
  if (ev.ko) parts.push('🏆 KO!');
  if (!parts.length) return;

  const feed = $('combat-feed');
  const li = document.createElement('li');
  li.className = `p${ev.side}` + ((ev.surge_attack || 0) > 0 ? ' surge-log' : '');
  const who = ev.side === 0 ? 'P1' : 'P2';
  li.textContent = `${who} · ${parts.join(' · ')}`;
  feed.prepend(li);
  while (feed.children.length > 24) feed.lastElementChild.remove();
}

function renderBattleState(triggerEvent = false) {
  if (!battleState) return;
  const [p0, p1] = battleState.players;

  $('b-clock').textContent = formatClock(battleState.time_sec);
  $('b-mult').textContent = `x${Number(battleState.multiplier || 1).toFixed(2)}`;
  $('b-mult-pill').classList.toggle('hot', (battleState.multiplier || 1) > 1.01);

  const fxList = [p0FX, p1FX];
  [p0, p1].forEach((p, i) => {
    const idStr = shortModelId(p.label?.id || p.label?.name || `Player ${i + 1}`);
    $(`p${i}-name`).textContent = idStr;
    $(`p${i}-name`).title = idStr;
    $(`p${i}-apm-top`).textContent = p.apm.toFixed(1);
    $(`p${i}-apm`).textContent = p.apm.toFixed(1);
    $(`p${i}-app`).textContent = p.app.toFixed(2);
    $(`p${i}-vs`).textContent = p.vs.toFixed(1);
    $(`p${i}-pieces`).textContent = p.pieces;
    $(`p${i}-maxb2b`).textContent = p.max_b2b;
    $(`p${i}-surge`).textContent = p.surge_sent;

    // Hold & Next 5
    drawMiniPiece($(`p${i}-hold`), p.hold_piece);
    const nextRoot = $(`p${i}-next`);
    if (nextRoot.children.length !== 5) {
      nextRoot.replaceChildren(...Array.from({ length: 5 }, () => {
        const c = document.createElement('canvas');
        c.width = 76;
        c.height = 54;
        return c;
      }));
    }
    p.next_queue.slice(0, 5).forEach((piece, idx) => drawMiniPiece(nextRoot.children[idx], piece));

    // Garbage bar (ready=red bottom, delayed=orange above)
    const readyH = Math.min(20, p.ready_pending || 0);
    const delayedH = Math.min(20 - readyH, Math.max(0, (p.pending || 0) - readyH));
    $(`p${i}-gb-ready`).style.height = `${(readyH / 20) * 100}%`;
    $(`p${i}-gb-delayed`).style.height = `${(delayedH / 20) * 100}%`;
    const gbCnt = $(`p${i}-gb-count`);
    gbCnt.hidden = (p.pending || 0) <= 0;
    gbCnt.textContent = p.pending || 0;

    // B2B & Surge meter
    updateB2BBox(`p${i}`, p.b2b, p.surge_charge);

    // Hidden rows above row 20
    const hid = $(`p${i}-hidden`);
    hid.hidden = p.height <= 20;
    hid.textContent = `+${p.height - 20}행`;

    // Card aura states
    const danger = p.height >= 14 || p.ready_pending >= 4;
    const charged = p.surge_charge > 0;
    const card = $(`p${i}-card`);
    card.classList.toggle('danger', danger && !battleState.game_over);
    card.classList.toggle('surge-charged', charged && !danger && !battleState.game_over);
    card.classList.toggle('winner-glow', battleState.game_over && battleState.winner === i);

    fxList[i].setState(p.board, { danger: danger && !battleState.game_over, surgeCharged: charged });

    // KO / Victory Overlay
    const ov = $(`p${i}-overlay`);
    if (battleState.game_over) {
      ov.hidden = false;
      const isWin = battleState.winner === i;
      const isDraw = battleState.winner === null;
      const titleCls = isDraw ? 'draw' : (isWin ? 'win' : 'lose');
      const titleText = isDraw ? 'DRAW' : (isWin ? 'VICTORY' : 'TOP OUT');
      ov.innerHTML = `<div class="ko-title ${titleCls}">${titleText}</div>
        <div class="ko-sub">${p.apm.toFixed(1)} APM · ${p.app.toFixed(2)} APP · VS ${p.vs.toFixed(1)}<br>Max B2B ${p.max_b2b} · Surge ${p.surge_sent}</div>`;
    } else {
      ov.hidden = true;
    }
  });

  // Center raw attack tug-of-war bar
  $('tug-p0').textContent = p0.raw_attack;
  $('tug-p1').textContent = p1.raw_attack;
  const sumAtk = p0.raw_attack + p1.raw_attack;
  $('tug-fill').style.width = `${sumAtk > 0 ? (p0.raw_attack / sumAtk) * 100 : 50}%`;

  // Trigger VFX + SFX for the latest turn
  if (triggerEvent && battleState.last_event) {
    const ev = battleState.last_event;
    const fx = ev.side === 0 ? p0FX : p1FX;
    const speedScale = battlePlaying ? (Number($('b-speed').value) || 1.0) : 0.45;
    fx.triggerMoveFX(ev, speedScale);
    if ((ev.attack_sent || 0) > 0) {
      arenaFX.launchAttack(ev.side, ev.attack_sent, (ev.surge_attack || 0) > 0);
    }
    if ((ev.canceled || 0) > 0) {
      arenaFX.launchCancelBurst(ev.side, ev.canceled);
    }
    appendCombatLog(ev);
    sound.playEvent(ev, ev.side === 0 ? -0.35 : 0.35);
  }

  if (battleState.game_over) {
    pauseBattle();
    const w = battleState.winner;
    $('b-status').textContent = w === null ? '무승부 (피스 제한)' : `🏆 P${w + 1} 승리!`;
  } else {
    $('b-status').textContent = battlePlaying ? '1v1 대전 중' : '대기 중';
  }
}

async function startBattle() {
  if (battleBusy) return;
  pauseBattle();
  clearError();
  setBattleBusy(true);
  $('b-status').textContent = '모델 로드 중...';
  p0FX.clearFX();
  p1FX.clearFX();
  arenaFX.clear();
  $('combat-feed').replaceChildren();
  try {
    const result = await api('/api/battles', {
      p1_checkpoint: $('b-p1-model').value,
      p2_checkpoint: $('b-p2-model').value,
      p1_pps: Number($('b-p1-pps').value),
      p2_pps: Number($('b-p2-pps').value),
      p1_temp: Number($('b-p1-temp').value),
      p2_temp: Number($('b-p2-temp').value),
      seed: Number($('b-seed').value),
      max_pieces: Number($('b-limit').value),
    });
    battleId = result.battle_id;
    battleState = result.state;
    battlePrevTime = 0;
    renderBattleState(false);
  } catch (err) {
    showError(err);
  } finally {
    setBattleBusy(false);
  }
}

async function stepBattle() {
  if (battleBusy || !battleId || !battleState || battleState.game_over) return;
  battleBusy = true;
  try {
    const prevT = battleState.time_sec || 0;
    const result = await api(`/api/battles/${battleId}/step`, {});
    battleState = result.state;
    const dt = Math.max(0.03, (battleState.time_sec || 0) - prevT);
    battlePrevTime = dt;
    renderBattleState(true);
  } catch (err) {
    showError(err);
  } finally {
    battleBusy = false;
    $('b-step').disabled = !battleState || battleState.game_over;
    $('b-play').disabled = !battleState || battleState.game_over;
  }
}

$('b-new').onclick = startBattle;
$('b-p1-model').onchange = startBattle;
$('b-p2-model').onchange = startBattle;
$('b-rand-seed').onclick = () => {
  $('b-seed').value = Math.floor(Math.random() * 100000);
  startBattle();
};
$('b-swap').onclick = () => {
  const m1 = $('b-p1-model').value;
  $('b-p1-model').value = $('b-p2-model').value;
  $('b-p2-model').value = m1;
  const p1 = $('b-p1-pps').value;
  $('b-p1-pps').value = $('b-p2-pps').value;
  $('b-p2-pps').value = p1;
  const t1 = $('b-p1-temp').value;
  $('b-p1-temp').value = $('b-p2-temp').value;
  $('b-p2-temp').value = t1;
  startBattle();
};
$('b-step').onclick = () => {
  sound.unlock();
  pauseBattle();
  stepBattle();
};
$('b-play').onclick = () => {
  sound.unlock();
  if (battlePlaying) {
    pauseBattle();
    return;
  }
  if (!battleState || battleState.game_over) return;
  battlePlaying = true;
  battleNextAt = performance.now();
  $('b-play').textContent = 'Ⅱ 일시정지';
  $('b-play').setAttribute('aria-pressed', 'true');
  $('b-status').textContent = '1v1 대전 중';
};

/* ==================== SOLO ANALYSIS VIEW ==================== */

function pauseSolo() {
  soloPlaying = false;
  $('play').textContent = '▶ 재생';
  $('play').setAttribute('aria-pressed', 'false');
}

function setSoloBusy(value) {
  soloBusy = value;
  ['reset', 'model', 'seed', 'limit'].forEach(id => $(id).disabled = value);
  $('step').disabled = value || !soloState || soloState.game_over;
  $('play').disabled = !soloState || soloState.game_over;
}

function drawSoloCandidates() {
  const root = $('candidates');
  root.replaceChildren();
  if (!soloState || !soloState.candidates.length) {
    root.textContent = '게임이 종료되었습니다.';
    return;
  }
  soloState.candidates.forEach((candidate, index) => {
    const button = document.createElement('button');
    button.className = 'candidate' + (index === soloActiveCandidate ? ' active' : '');
    button.setAttribute('aria-pressed', String(index === soloActiveCandidate));
    const rank = document.createElement('span');
    rank.className = 'rank';
    rank.textContent = String(index + 1).padStart(2, '0');
    const chip = document.createElement('span');
    chip.className = 'piece-chip';
    chip.textContent = candidate.piece;
    chip.style.setProperty('--piece', PIECE_COLORS[NAMES.indexOf(candidate.piece)]);
    const text = document.createElement('span');
    text.className = 'candidate-text';
    text.textContent = `${candidate.piece} · ${candidate.hold_used ? '홀드 사용' : '현재 피스'}`;
    const sub = document.createElement('small');
    sub.textContent = `${candidate.physical_x + 1}열 · ${candidate.rotation * 90}° · ${candidate.lines}라인 · 공격 ${candidate.attack}`;
    text.append(sub);
    const probability = document.createElement('span');
    probability.className = 'probability';
    probability.textContent = Number.isFinite(candidate.probability) ? percent(candidate.probability) : '점수 기반';
    button.append(rank, chip, text, probability);
    button.onclick = () => {
      soloActiveCandidate = index;
      drawSoloCandidates();
      soloFX.setState(soloState.board, {
        ghost: soloState.candidates[index],
        danger: soloState.height >= 14,
        surgeCharged: (soloState.surge_charge || 0) > 0,
      });
    };
    root.append(button);
  });
}

function renderSoloState(triggerEvent = false) {
  if (!soloState) return;
  soloFX.setState(soloState.board, {
    ghost: soloState.candidates[soloActiveCandidate] || null,
    danger: soloState.height >= 14,
    surgeCharged: (soloState.surge_charge || 0) > 0,
  });
  drawMiniPiece($('hold'), soloState.hold_piece);
  $('queue').replaceChildren(...soloState.next_queue.map(piece => {
    const canvas = document.createElement('canvas');
    canvas.width = 76;
    canvas.height = 58;
    canvas.setAttribute('aria-label', NAMES[piece]);
    drawMiniPiece(canvas, piece);
    return canvas;
  }));
  ['pieces', 'lines', 'attack'].forEach(id => $(id).textContent = soloState[id]);
  $('app').textContent = soloState.attack_per_piece.toFixed(2);
  $('game-count').textContent = `${soloState.pieces} / ${soloState.piece_limit}`;
  updateB2BBox('solo', soloState.b2b || 0, soloState.surge_charge || 0);

  const term = { piece_limit: '피스 제한에 도달했습니다', blocked_spawn: '피스를 소환할 수 없습니다', lock_out: '보드 상단에서 종료되었습니다' };
  $('game-overlay').hidden = !soloState.game_over;
  $('game-overlay').textContent = term[soloState.termination] || '';
  $('status').textContent = soloState.game_over ? '게임 종료' : soloPlaying ? 'AI 플레이 중' : '일시정지';
  $('hidden-rows').hidden = soloState.height <= 20;
  $('hidden-rows').textContent = `상단 ${soloState.height - 20}행`;
  const last = soloState.last_move;
  $('last-action').textContent = last
    ? `${last.piece} · ${last.hold_used ? '홀드 · ' : ''}${last.clear_label ? `${last.clear_label} · ` : `${last.lines}라인 · `}공격 ${last.attack}`
    : '아직 배치하지 않았습니다';
  drawSoloCandidates();

  if (triggerEvent && last) {
    const speedScale = soloPlaying ? Math.max(0.25, (Number($('speed').value) || 3.5) / 3.5) : 0.45;
    soloFX.triggerMoveFX(last, speedScale);
    sound.playEvent(last, 0);
  }
  if (soloState.game_over) pauseSolo();
}

function renderSoloMetrics() {
  const model = models.find(row => row.id === soloPolicyId) || models.find(row => row.id === $('model').value);
  $('validation').textContent = percent(soloPolicyScore ?? model?.validation_top1, 2);
  $('test').textContent = percent(model?.test_top1, 2);
  const statuses = {
    training: '학습 진행 중', early_stopping: '조기 종료', target_epochs: '목표 epoch 완료',
    interrupted: '학습 중단', ensemble_selection: 'validation 앙상블',
  };
  const stage = `${model?.epoch ?? 0} / ${model?.target_epochs ?? '—'} · ${statuses[model?.status] || '저장된 실험'}`;
  $('training-status').textContent = model ? stage : '휴리스틱은 학습 정확도를 표시하지 않습니다.';

  const history = model?.history || [];
  const width = 310, height = 130, left = 27, top = 6, bottom = 110;
  const maxEpoch = Math.max(1, model?.target_epochs || (history.length ? history[history.length - 1].epoch : 1));
  const x = e => left + (width - left - 8) * e / maxEpoch;
  const y = a => bottom - (bottom - top) * a;
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="학습과 validation 정확도">`;
  for (const level of [0, 0.5, 1]) {
    svg += `<line x1="${left}" y1="${y(level)}" x2="${width}" y2="${y(level)}" stroke="#243143"/><text x="0" y="${y(level) + 3}" fill="#768ba4" font-size="8">${Math.round(level * 100)}%</text>`;
  }
  for (const [key, color] of [['train_top1', '#6679ad'], ['validation_top1', '#63b4ff']]) {
    const pts = history.filter(row => Number.isFinite(row[key]));
    if (pts.length) {
      svg += `<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts.map(row => `${x(row.epoch)},${y(row[key])}`).join(' ')}"/>`;
    }
  }
  svg += `<text x="${left}" y="127" fill="#768ba4" font-size="8">0</text><text x="${width - 38}" y="127" fill="#768ba4" font-size="8">${maxEpoch}</text></svg>`;
  $('curve').innerHTML = svg;

  $('experiments').replaceChildren(...models.map(row => {
    const tr = document.createElement('tr');
    for (const value of [
      shortModelId(row.id),
      architectureLabel(row.model),
      `${row.epoch} / ${row.target_epochs}`,
      percent(row.validation_top1, 2),
      percent(row.test_top1, 2),
      statuses[row.status] || '완료',
    ]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.append(td);
    }
    if (row.training) tr.lastChild.className = 'running';
    return tr;
  }));
}

async function newSoloGame() {
  if (soloBusy) return;
  pauseSolo();
  clearError();
  setSoloBusy(true);
  soloFX.clearFX();
  $('status').textContent = '새 게임을 준비하는 중';
  try {
    const result = await api('/api/games', {
      checkpoint: $('model').value,
      seed: Number($('seed').value),
      max_pieces: Number($('limit').value),
    });
    gameId = result.game_id;
    soloPolicyId = result.model.id;
    soloPolicyEpoch = result.model.checkpoint_epoch ?? null;
    soloPolicyScore = result.model.checkpoint_top1 ?? null;
    soloState = result.state;
    soloActiveCandidate = 0;
    $('policy-label').textContent = `${architectureLabel(result.model.model)} · ${shortModelId(result.model.id)}`;
    renderSoloState(false);
    renderSoloMetrics();
  } catch (err) {
    showError(err);
  } finally {
    setSoloBusy(false);
  }
}

async function advanceSolo() {
  if (soloBusy || !gameId || !soloState || soloState.game_over) return;
  setSoloBusy(true);
  try {
    const result = await api(`/api/games/${gameId}/step`, {});
    soloState = result.state;
    soloActiveCandidate = 0;
    renderSoloState(true);
  } catch (err) {
    showError(err);
  } finally {
    setSoloBusy(false);
  }
}

$('reset').onclick = newSoloGame;
$('model').onchange = newSoloGame;
$('step').onclick = () => { sound.unlock(); pauseSolo(); advanceSolo(); };
$('play').onclick = () => {
  sound.unlock();
  if (soloPlaying) { pauseSolo(); renderSoloState(false); return; }
  if (!soloState || soloState.game_over) return;
  soloPlaying = true;
  $('play').textContent = 'Ⅱ 일시정지';
  $('play').setAttribute('aria-pressed', 'true');
  $('status').textContent = 'AI 플레이 중';
};

/* ==================== KEYBOARD SHORTCUTS & 60FPS MAIN LOOP ==================== */

document.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
  if (e.code === 'Space') {
    e.preventDefault();
    (activeTab === 'battle' ? $('b-play') : $('play')).click();
  } else if (e.code === 'ArrowRight') {
    e.preventDefault();
    (activeTab === 'battle' ? $('b-step') : $('step')).click();
  } else if (e.key === 'r' || e.key === 'R') {
    (activeTab === 'battle' ? $('b-new') : $('reset')).click();
  }
});

window.addEventListener('resize', () => arenaFX.resize());

function mainLoop(now) {
  if (activeTab === 'battle') {
    p0FX.render(now);
    p1FX.render(now);
    arenaFX.render(now);
    if (battlePlaying && !battleBusy && battleState && !battleState.game_over && now >= battleNextAt) {
      const rate = Number($('b-speed').value) || 1.0;
      const stepDelayMs = Math.max(16, (Math.max(0.06, battlePrevTime || 0.14) * 1000) / rate);
      battleNextAt = now + stepDelayMs;
      stepBattle();
    }
  } else {
    soloFX.render(now);
    if (soloPlaying && !soloBusy && now - soloLastStep >= 1000 / (Number($('speed').value) || 3.5)) {
      soloLastStep = now;
      advanceSolo();
    }
  }
  requestAnimationFrame(mainLoop);
}
requestAnimationFrame(mainLoop);

/* ==================== BOOT ==================== */
updateSoundBtn();
try {
  await refreshModels();
  await startBattle();
} catch (err) {
  showError(err);
}
setInterval(() => refreshModels().catch(() => {}), 10000);
