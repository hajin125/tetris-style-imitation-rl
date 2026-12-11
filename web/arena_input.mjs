// Local input prediction. The Python engine remains authoritative for combat,
// scoring, garbage and bag state; every acknowledgement reconciles this view.
// Shapes and SRS+ kicks come from that engine, not a second hand-maintained set.
export class LocalInput {
  constructor(rules, player, handling) {
    this.rules = rules;
    this.restore(player, handling);
  }

  restore(player, handling) {
    this.player = structuredClone(player);
    this.m = this.player.motion;
    this.keys = new Set(this.m.keys);
    this.h = {
      das: handling.das_ms * 0.06,
      arr: handling.arr_ms * 0.06,
      sdf: handling.sdf,
    };
    this.remainder = 0;
  }

  get yInt() {
    return Math.floor(this.m.y + 1e-8);
  }
  valid(x = this.m.x, y = this.yInt, rot = this.m.rot) {
    const blocks = this.rules.blocks[this.player.piece]?.[rot];
    return Boolean(
      blocks &&
        blocks.every(([dx, dy]) => {
          const bx = x + dx,
            by = Math.floor(y + 1e-8) + dy;
          return (
            bx >= 0 &&
            bx < 10 &&
            by >= 0 &&
            by < 40 &&
            !this.player.board[by][bx]
          );
        }),
    );
  }

  resetLock(rotation = false) {
    this.m.lockresets = Math.min(31, this.m.lockresets + 1);
    if (rotation) this.m.rotresets = Math.min(63, this.m.rotresets + 1);
    if (this.m.lockresets < 15) this.m.locking = 0;
  }

  is20g() {
    return (
      this.keys.has("softDrop") &&
      (this.h.sdf === 41 || this.m.gravity * this.h.sdf >= 20)
    );
  }

  slam() {
    while (this.valid(this.m.x, this.m.y - 1)) {
      this.m.y--;
      if (this.yInt < this.m.lowest_y) {
        this.m.lowest_y = this.yInt;
        this.m.lockresets = this.m.rotresets = 0;
      }
    }
  }

  shift(direction) {
    if (this.player.topped_out || !this.valid(this.m.x + direction)) return;
    this.m.x += direction;
    this.resetLock();
    if (this.is20g()) this.slam();
  }

  rotate(diff) {
    const target = (this.m.rot + diff) % 4;
    const kicks =
      this.rules.kicks[this.player.piece]?.[this.m.rot]?.[target] || [];
    for (let i = 0; i < kicks.length; i++) {
      const [dx, dy] = kicks[i];
      const y = this.yInt + dy;
      if (!this.valid(this.m.x + dx, y, target)) continue;
      this.m.x += dx;
      if (i) this.m.y = this.m.total_rotations > 30 ? this.m.y + dy : y + 0.9;
      this.m.rot = target;
      this.resetLock(true);
      this.m.total_rotations++;
      break;
    }
  }

  spawn(piece = this.m.queue.shift(), holding = false) {
    if (piece === undefined) {
      this.player.topped_out = true;
      return;
    }
    this.player.piece = piece;
    [this.m.x, this.m.y] = this.rules.spawns[piece];
    this.m.rot = 0;
    this.m.locking =
      this.m.lockresets =
      this.m.rotresets =
      this.m.total_rotations =
        0;
    this.m.lowest_y = this.yInt;
    if (this.m.last_clear) while (!this.valid() && this.m.y < 36) this.m.y++;
    this.player.topped_out = !this.valid();
    this.m.y += 0.04;
    if (!holding) this.player.can_hold = true;
    this.player.next = this.m.queue.slice(0, 5);
    if (!this.player.topped_out && this.is20g()) this.slam();
  }

  lock() {
    if (this.player.topped_out) return;
    const cells = this.rules.blocks[this.player.piece][this.m.rot].map(
      ([x, y]) => [x + this.m.x, y + this.yInt],
    );
    for (const [x, y] of cells) this.player.board[y][x] = this.player.piece + 1;
    const remaining = this.player.board.filter((row) =>
      row.some((cell) => !cell),
    );
    const cleared = 40 - remaining.length;
    while (remaining.length < 40) remaining.push(Array(10).fill(0));
    this.player.board = remaining;
    this.player.pieces++;
    this.player.lines += cleared;
    this.m.last_clear = cleared > 0;
    this.player.topped_out = !cleared && cells.every(([, y]) => y >= 20);
    if (!this.player.topped_out) this.spawn();
  }

  input({ key, type }) {
    if (this.player.topped_out) return;
    if (type === "keyup") {
      this.keys.delete(key);
      if (key === "moveLeft" || key === "moveRight") {
        const d = key === "moveLeft" ? -1 : 1;
        Object.assign(this.m.shifts[d], { held: false, das: 0 });
        if (this.m.shifts[-d].held) this.m.last_shift = -d;
      }
      return;
    }
    if (this.keys.has(key)) return;
    this.keys.add(key);
    if (key === "moveLeft" || key === "moveRight") {
      const d = key === "moveLeft" ? -1 : 1;
      this.m.last_shift = d;
      Object.assign(this.m.shifts[d], { held: true, das: 0, arr: this.h.arr });
      this.shift(d);
    } else if (key === "rotateCW") this.rotate(1);
    else if (key === "rotateCCW") this.rotate(3);
    else if (key === "rotate180") this.rotate(2);
    else if (key === "hardDrop") {
      this.slam();
      this.lock();
    } else if (key === "hold" && this.player.can_hold) {
      const previous = this.player.hold;
      this.player.hold = this.player.piece;
      this.player.can_hold = false;
      this.spawn(previous === 7 ? undefined : previous, true);
    }
  }

  step() {
    if (this.player.topped_out) return;
    const shift = this.m.shifts[this.m.last_shift];
    if (shift.held) {
      const dt = Math.max(0, 1 - Math.max(0, this.h.das - shift.das));
      shift.das = Math.min(this.h.das, shift.das + 1);
      if (shift.das >= this.h.das) {
        shift.arr += dt;
        const count =
          this.h.arr === 0 ? 10 : Math.floor(shift.arr / this.h.arr);
        shift.arr -= this.h.arr * count;
        for (let i = 0; i < count; i++) this.shift(this.m.last_shift);
      }
    }
    let distance = this.m.gravity;
    if (this.keys.has("softDrop"))
      distance =
        this.h.sdf === 41
          ? 400
          : Math.max(distance * this.h.sdf, 0.05 * this.h.sdf);
    if (this.m.lockresets >= 15 && !this.valid(this.m.x, this.m.y - 1))
      distance = 20;
    if (this.m.rotresets > 30) distance += 0.5 * (this.m.rotresets - 30);
    while (distance > 1e-9) {
      const amount = Math.min(1, distance);
      let y = Math.round((this.m.y - amount) * 1e6) / 1e6;
      if (Math.abs(y - Math.round(y)) < 1e-9) y -= 0.000001;
      if (!this.valid(this.m.x, y) || !this.valid(this.m.x, this.m.y - 1)) {
        this.m.locking++;
        if (this.m.locking > 30 || this.m.lockresets >= 15) this.lock();
        break;
      }
      this.m.y = y;
      if (this.yInt < this.m.lowest_y) {
        this.m.lowest_y = this.yInt;
        this.m.lockresets = this.m.rotresets = 0;
      }
      distance -= amount;
    }
  }

  advance(milliseconds) {
    this.remainder += Math.max(0, milliseconds) * 0.06;
    const frames = Math.floor(this.remainder + 1e-8);
    this.remainder = Math.max(0, this.remainder - frames);
    for (let i = 0; i < frames; i++) this.step();
  }

  view() {
    const p = this.player;
    p.active = [];
    p.ghost = [];
    if (!p.topped_out) {
      let ghost = this.yInt;
      while (this.valid(this.m.x, ghost - 1)) ghost--;
      for (const [x, y] of this.rules.blocks[p.piece][this.m.rot]) {
        p.active.push([this.m.x + x, this.yInt + y]);
        p.ghost.push([this.m.x + x, ghost + y]);
      }
    }
    return p;
  }
}

export class InputPrediction {
  constructor(rules, player, handling, now = 0) {
    this.local = new LocalInput(rules, player, handling);
    this.pending = [];
    this.time = this.received = now;
  }
  advance(now) {
    // Bound speculative play during a stalled connection; combat is never guessed.
    const until = Math.min(now, this.received + 150);
    this.local.advance(Math.max(0, until - this.time));
    this.time = Math.max(this.time, until);
  }
  input(event, seq, now) {
    this.advance(now);
    this.pending.push({ event, seq, at: now });
    this.local.input(event);
  }
  reconcile(player, handling, ack, now, latency = 0) {
    this.local.restore(player, handling);
    this.pending = this.pending.filter((item) => item.seq > ack);
    this.received = now;
    this.time = now - Math.min(40, Math.max(0, latency));
    for (const item of this.pending) {
      this.advance(Math.max(this.time, item.at));
      this.local.input(item.event);
    }
    this.advance(now);
  }
  view() {
    return this.local.view();
  }
}
