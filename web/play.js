import { sound } from "/arena_audio.mjs";
import {
  COLORS,
  PIECE_NAMES,
  nextPreview,
  drawMino,
  ArenaEffects,
} from "/arena_visuals.mjs";
import { InputPrediction } from "/arena_input.mjs";

const $ = (id) => document.getElementById(id);
const DEFAULTS = {
  keys: {
    moveLeft: "ArrowLeft",
    moveRight: "ArrowRight",
    softDrop: "ArrowDown",
    hardDrop: "Space",
    rotateCW: "ArrowUp",
    rotateCCW: "KeyZ",
    rotate180: "KeyA",
    hold: "KeyC",
    pause: "Escape",
    restart: "KeyR",
  },
  handling: { das_ms: 100, arr_ms: 16, sdf: 20 },
  ai_pps: 2,
  sound: true,
  volume: 55,
  effects: "full",
};
const LABELS = {
  moveLeft: "왼쪽 이동",
  moveRight: "오른쪽 이동",
  softDrop: "소프트드롭",
  hardDrop: "하드드롭",
  rotateCW: "시계 방향 회전",
  rotateCCW: "반시계 방향 회전",
  rotate180: "180° 회전",
  hold: "홀드",
  pause: "일시정지",
  restart: "새 경기",
};
const STORAGE = "5han-human-arena-settings-v1";
const PREVIEWS = [
  [
    [0, 1],
    [1, 1],
    [2, 1],
    [3, 1],
  ],
  [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ],
  [
    [0, 1],
    [1, 1],
    [2, 1],
    [1, 2],
  ],
  [
    [0, 1],
    [1, 1],
    [1, 2],
    [2, 2],
  ],
  [
    [0, 2],
    [1, 2],
    [1, 1],
    [2, 1],
  ],
  [
    [0, 2],
    [0, 1],
    [1, 1],
    [2, 1],
  ],
  [
    [2, 2],
    [0, 1],
    [1, 1],
    [2, 1],
  ],
];
let settings = structuredClone(DEFAULTS);
try {
  const saved = JSON.parse(localStorage.getItem(STORAGE));
  if (saved && typeof saved === "object") {
    const codes = Object.values(saved.keys || {});
    if (
      Object.keys(DEFAULTS.keys).every(
        (key) => typeof saved.keys?.[key] === "string",
      ) &&
      codes.length === 10 &&
      new Set(codes).size === 10
    )
      settings.keys = saved.keys;
    for (const [key, min, max] of [
      ["das_ms", 0, 500],
      ["arr_ms", 0, 100],
      ["sdf", 1, 41],
    ]) {
      const value = saved.handling?.[key];
      if (Number.isFinite(value) && value >= min && value <= max)
        settings.handling[key] = value;
    }
    if (
      Number.isFinite(saved.ai_pps) &&
      saved.ai_pps >= 0.25 &&
      saved.ai_pps <= 10
    )
      settings.ai_pps = saved.ai_pps;
    if (typeof saved.sound === "boolean") settings.sound = saved.sound;
    if (
      Number.isFinite(saved.volume) &&
      saved.volume >= 0 &&
      saved.volume <= 100
    )
      settings.volume = saved.volume;
    if (["full", "light", "off"].includes(saved.effects))
      settings.effects = saved.effects;
  }
} catch {
  /* Storage can be unavailable in private browser sessions. */
}

let matchId = null;
let state = null;
let seq = 0;
let queue = [];
let control = {};
let socket = null;
let predictor = null;
let inputRules = null;
let lastPacket = 0;
let lastSend = 0;
let roundTrip = 0;
let dirty = true;
let lastHud = 0;
let inputPaintAt = null;
let inputPaintMs = 0;
let lastFrame = 0;
let frameMs = 16.67;
let starting = false;
let disconnected = false;
let countdown = null;
let gameGeneration = 0;
let focused = true;
let draftKeys = null;
let binding = null;
const pressed = new Map();
const lastEvents = [0, 0];
let opening = null;
let countdownBeat = null;
let finishedSound = false;
const predictedDrops = new Set();
const calloutUntil = [0, 0];
const effects = ["human", "ai"].map(
  (side) =>
    new ArenaEffects($(`${side}-effects`), $(`${side}-board`).parentElement),
);

async function prepareOpening() {
  const seed = Math.floor(Math.random() * 2147483647);
  opening = await api("/api/human-preview", { seed });
  for (const side of ["human", "ai"]) {
    drawBoard(side);
    renderPreviews(
      side,
      {
        piece: opening.queue[0],
        next: opening.queue.slice(1),
        hold: 7,
        can_hold: true,
      },
      false,
    );
  }
}

function keyName(code) {
  return (
    {
      ArrowLeft: "←",
      ArrowRight: "→",
      ArrowDown: "↓",
      ArrowUp: "↑",
      Space: "Space",
      Escape: "Esc",
      ShiftLeft: "L Shift",
      ShiftRight: "R Shift",
      ControlLeft: "L Ctrl",
      ControlRight: "R Ctrl",
    }[code] ||
    code
      .replace(/^Key/, "")
      .replace(/^Digit/, "")
      .replace(/^Numpad/, "Num ")
  );
}

function saveSettings() {
  try {
    localStorage.setItem(STORAGE, JSON.stringify(settings));
  } catch {
    /* In-memory settings still work. */
  }
  renderKeyHelp();
}

function renderKeyHelp() {
  const h = settings.handling;
  $("handling-summary").textContent =
    `DAS ${h.das_ms} ms · ARR ${h.arr_ms} ms · SDF ${h.sdf === 41 ? "∞" : h.sdf + "×"}`;
  $("pause-hint").textContent =
    `${keyName(settings.keys.pause)} 일시정지 · ${keyName(settings.keys.restart)} 새 경기`;
}

async function api(path, body, timeout = 15000) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeout),
  });
  const data = await response.json();
  if (!response.ok)
    throw new Error(data.error || `서버 응답 ${response.status}`);
  return data;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function releaseKeys() {
  for (const key of pressed.values()) queue.push({ key, type: "keyup" });
  pressed.clear();
}

function pauseGame() {
  releaseKeys();
  if (matchId && !state?.game_over) control.paused = true;
  countdown = null;
  renderOverlay();
  pump();
}

function resumeGame() {
  if (!matchId || state?.game_over || state?.error || disconnected) return;
  releaseKeys();
  control.paused = true;
  countdown = performance.now() + 3000;
  countdownBeat = null;
  focused = true;
  sound.unlock();
  renderOverlay();
  pump();
}

async function newGame() {
  if (starting) return;
  starting = true;
  const generation = ++gameGeneration;
  const previous = matchId;
  const previousSocket = socket;
  socket = null;
  previousSocket?.close();
  matchId = null;
  releaseKeys();
  queue = [];
  control = {};
  countdown = null;
  predictor = null;
  seq = 0;
  lastEvents.fill(0);
  predictedDrops.clear();
  finishedSound = false;
  calloutUntil.fill(0);
  effects.forEach((fx) => fx.reset());
  for (const side of ["human", "ai"]) {
    $(`${side}-callout`).replaceChildren();
    $(`${side}-board`).parentElement.classList.remove("charged");
  }
  state = null;
  disconnected = false;
  $("start").disabled = true;
  $("pause").disabled = true;
  showError("");
  renderOverlay();
  sound.unlock();
  try {
    if (previous || !opening) await prepareOpening();
    await sound.ready;
    if (previous)
      await api(`/api/human-matches/${previous}/tick`, { close: true }).catch(
        () => {},
      );
    const data = await api(
      "/api/human-matches",
      {
        checkpoint: $("model").value,
        seed: opening.seed,
        ai_pps: settings.ai_pps,
        handling: settings.handling,
      },
      60000,
    );
    if (generation !== gameGeneration) return;
    matchId = data.match_id;
    state = data.state;
    inputRules = data.input_rules;
    predictor = new InputPrediction(
      inputRules,
      state.players[0],
      settings.handling,
      performance.now(),
    );
    await connectStream(matchId);
    $("ai-model-name").textContent =
      $("model").selectedOptions[0]?.textContent || "AI";
    starting = false;
    $("start").textContent = "새 경기";
    $("pause").disabled = false;
    if (focused && !document.hidden && !$("settings").open) resumeGame();
    dirty = true;
  } catch (error) {
    showError(`경기를 시작할 수 없습니다. ${error.message}`);
    starting = false;
  } finally {
    $("start").disabled = false;
    renderOverlay();
  }
}

function connectStream(id) {
  return new Promise((resolve, reject) => {
    const connection = new WebSocket(
      `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/api/human-matches/${id}/stream`,
    );
    socket = connection;
    let ready = false;
    const timeout = setTimeout(() => {
      connection.close();
      reject(new Error("실시간 연결 시간 초과"));
    }, 5000);
    connection.onmessage = (event) => {
      if (socket !== connection || id !== matchId) return;
      const data = JSON.parse(event.data);
      if (data.error) {
        showError(data.error);
        return;
      }
      if (!data.state) return;
      const now = performance.now();
      lastPacket = now;
      if (Number.isFinite(data.echo)) roundTrip = now - data.echo;
      state = data.state;
      presentEvents();
      if (!ready) predictor.pending = [];
      predictor.reconcile(
        state.players[0],
        state.handling,
        state.ack,
        now,
        state.paused || state.game_over ? 0 : roundTrip / 2,
      );
      dirty = true;
      if (state.pause_reason) showError(state.pause_reason);
      if (state.error) showError(state.error);
      if (!ready) {
        ready = true;
        clearTimeout(timeout);
        disconnected = false;
        // Any keys from the previous connection were released on the server.
        queue = [];
        pressed.clear();
        control = { paused: true };
        pump();
        resolve();
      }
    };
    connection.onclose = () => {
      clearTimeout(timeout);
      if (socket !== connection || id !== matchId) return;
      socket = null;
      disconnected = true;
      pauseGame();
      if (!ready) {
        reject(new Error("실시간 연결 실패"));
        return;
      }
      showError("연결이 끊겨 일시정지했습니다. 연결을 복구하고 있습니다.");
      setTimeout(() => {
        if (id !== matchId || socket) return;
        connectStream(id)
          .then(() => {
            showError("연결이 복구되었습니다. 계속하기를 눌러 재개하세요.");
          })
          .catch(() =>
            showError("연결을 복구하지 못했습니다. 새 경기를 시작해 주세요."),
          );
      }, 500);
    };
    connection.onerror = () => {};
  });
}

function pump() {
  if (!matchId || socket?.readyState !== WebSocket.OPEN) return;
  const now = performance.now();
  if (!queue.length && !Object.keys(control).length && now - lastSend < 500)
    return;
  if (socket.bufferedAmount > 16384) return;
  const body = {
    seq: seq++,
    events: queue.splice(0, 64),
    ...control,
    client_time: now,
  };
  control = {};
  lastSend = now;
  socket.send(JSON.stringify(body));
}

function input(event) {
  const now = performance.now();
  const before = predictor?.view();
  const prior = before && {
    active: before.active.map((c) => [...c]),
    ghost: before.ghost.map((c) => [...c]),
    piece: before.piece,
    pieces: before.pieces,
    hold: before.hold,
    rot: before.motion.rot,
    x: before.motion.x,
  };
  predictor?.input(event, seq, now);
  if (event.type === "keydown" && prior) {
    const after = predictor.view();
    if (event.key === "hardDrop" && after.pieces > prior.pieces) {
      effects[0].drop(prior.active, prior.ghost, prior.piece, now);
      predictedDrops.add(after.pieces);
      sound.play("drop", 1, -0.35);
    } else if (event.key === "hold" && after.hold !== prior.hold)
      sound.play("hold", 1, -0.35);
    else if (event.key.startsWith("rotate") && after.motion.rot !== prior.rot)
      sound.play("rotate", 1, -0.35);
    else if (after.motion.x !== prior.x) sound.play("move", 1, -0.35);
  }
  queue.push(event);
  if (event.type === "keydown") inputPaintAt = now;
  dirty = true;
  pump();
}

const drawBlock = drawMino;

// The engine keeps 40 rows, but only rows 0..19 belong to the visible field.
const VISIBLE_ROWS = 20;
const CELL_SIZE = 30;
const BOARD_WIDTH = 10 * CELL_SIZE;
const BOARD_HEIGHT = VISIBLE_ROWS * CELL_SIZE;
const boardLayers = new Map();
function drawBoard(side, player) {
  const canvas = $(`${side}-board`);
  if (canvas.width !== BOARD_WIDTH * 2 || canvas.height !== BOARD_HEIGHT * 2) {
    canvas.width = BOARD_WIDTH * 2;
    canvas.height = BOARD_HEIGHT * 2;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(2, 0, 0, 2, 0, 0);
  const cell = CELL_SIZE;
  let layer = boardLayers.get(side);
  if (!layer) {
    const image = document.createElement("canvas");
    image.width = BOARD_WIDTH * 2;
    image.height = BOARD_HEIGHT * 2;
    layer = { image, key: null };
    boardLayers.set(side, layer);
  }
  const key = player
    ? player.board
        .slice(0, VISIBLE_ROWS)
        .map((row) => row.join(""))
        .join("")
    : "";
  if (layer.key !== key) {
    layer.key = key;
    const bg = layer.image.getContext("2d");
    bg.setTransform(2, 0, 0, 2, 0, 0);
    bg.fillStyle = "#100f1c";
    bg.fillRect(0, 0, BOARD_WIDTH, BOARD_HEIGHT);
    bg.strokeStyle = "#c9c7e01b";
    bg.lineWidth = 0.65;
    bg.beginPath();
    for (let x = 1; x < 10; x++) {
      bg.moveTo(x * cell, 0);
      bg.lineTo(x * cell, BOARD_HEIGHT);
    }
    for (let y = 1; y < VISIBLE_ROWS; y++) {
      bg.moveTo(0, y * cell);
      bg.lineTo(BOARD_WIDTH, y * cell);
    }
    bg.stroke();
    if (player)
      for (let y = 0; y < VISIBLE_ROWS; y++) {
        for (let x = 0; x < 10; x++) {
          const id = player.board[y][x];
          if (id)
            drawBlock(
              bg,
              x * cell,
              (VISIBLE_ROWS - 1 - y) * cell,
              cell,
              COLORS[id - 1],
            );
        }
      }
  }
  ctx.drawImage(layer.image, 0, 0, BOARD_WIDTH, BOARD_HEIGHT);
  if (player) {
    if (side === "human" && state?.has_started) {
      for (const [x, y] of player.ghost)
        drawBlock(
          ctx,
          x * cell,
          (VISIBLE_ROWS - 1 - y) * cell,
          cell,
          COLORS[player.piece],
          true,
        );
      for (const [x, y] of player.active)
        drawBlock(
          ctx,
          x * cell,
          (VISIBLE_ROWS - 1 - y) * cell,
          cell,
          COLORS[player.piece],
        );
    }
  }
  const spawn = $(`${side}-spawn`).getContext("2d");
  spawn.clearRect(0, 0, 300, 60);
  if (player && side === "human" && state?.has_started) {
    // Fit a wholly hidden spawn in the floating preview above the 20-row field.
    const offset = player.active.every((c) => c[1] >= 20)
      ? Math.max(0, ...player.active.map((c) => c[1] - 21))
      : 0;
    for (const [x, y] of player.active)
      if (y >= 20)
        drawBlock(
          spawn,
          x * cell,
          (21 - y + offset) * cell,
          cell,
          COLORS[player.piece],
        );
  }
}

function drawPreview(ctx, piece, top, faded = false) {
  if (!PREVIEWS[piece]) return;
  const cells = PREVIEWS[piece];
  const minX = Math.min(...cells.map((c) => c[0]));
  const maxX = Math.max(...cells.map((c) => c[0]));
  const minY = Math.min(...cells.map((c) => c[1]));
  const maxY = Math.max(...cells.map((c) => c[1]));
  const size = 30;
  const left = (144 - (maxX - minX + 1) * size) / 2;
  ctx.globalAlpha = faded ? 0.35 : 1;
  for (const [x, y] of cells)
    drawBlock(
      ctx,
      left + (x - minX) * size,
      top + (maxY - y) * size,
      size,
      COLORS[piece],
    );
  ctx.globalAlpha = 1;
}

const previewKeys = new Map();
function renderPreviews(side, player, begun = Boolean(state?.has_started)) {
  const nextPieces = nextPreview(player, begun);
  const key = `${player.hold}/${player.can_hold}/${nextPieces.join(",")}/${begun}`;
  if (previewKeys.get(side) === key) return;
  previewKeys.set(side, key);
  const hold = $(`${side}-hold`).getContext("2d");
  hold.clearRect(0, 0, 144, 100);
  drawPreview(hold, player.hold, 10, !player.can_hold);
  const next = $(`${side}-next`).getContext("2d");
  next.clearRect(0, 0, 144, 440);
  if (!begun) {
    next.fillStyle = "#80edc314";
    next.fillRect(0, 0, 144, 76);
    next.strokeStyle = "#b7ffdf88";
    next.strokeRect(1, 1, 142, 74);
  }
  nextPieces.forEach((piece, i) => drawPreview(next, piece, 8 + i * 84));
  $(`${side}-next`).dataset.pieces = nextPieces
    .map((p) => PIECE_NAMES[p])
    .join(",");
  $(`${side}-next`).setAttribute(
    "aria-label",
    `${side === "human" ? "내" : "AI"} ${begun ? "다음" : "시작 전"} 블록: ${nextPieces.map((p) => PIECE_NAMES[p]).join(", ")}`,
  );
}

function renderPlayer(side, player, index) {
  $(`${side}-b2b`).textContent = player.b2b;
  $(`${side}-combo`).textContent = Math.max(0, player.combo);
  $(`${side}-lines`).textContent = player.lines;
  $(`${side}-pieces`).textContent = player.pieces;
  $(`${side}-apm`).textContent = player.apm.toFixed(0);
  $(side === "human" ? "human-pps" : "ai-actual-pps").textContent =
    player.pps.toFixed(2);
  $(`${side}-garbage`).style.height = `${Math.min(100, player.pending * 5)}%`;
  $(`${side}-incoming`).hidden = !player.pending;
  $(`${side}-incoming`).textContent = `+${player.pending}`;
  effects[index].charge = player.b2b;
  $(`${side}-board`).parentElement.classList.toggle("charged", player.b2b >= 4);
}

function presentEvents() {
  const now = performance.now();
  state.players.forEach((player, i) => {
    const side = i === 0 ? "human" : "ai",
      pan = i === 0 ? -0.35 : 0.55;
    for (const event of player.events || (player.event ? [player.event] : [])) {
      if (event.id <= lastEvents[i]) continue;
      lastEvents[i] = event.id;
      if (i !== 0 || !predictedDrops.delete(event.id)) {
        effects[i].drop(null, event.cells, event.piece, now);
        sound.play("drop", 1, pan);
      }
      if (event.lines) {
        effects[i].clear(event, now);
        sound.play(
          event.is_pc
            ? "pc"
            : event.spin
              ? "spin"
              : event.lines >= 4
                ? "quad"
                : "clear",
          event.lines,
          pan,
        );
        if (event.combo >= 1)
          sound.play("combo", Math.min(12, event.combo), pan, 0.025);
        if (event.b2b >= 4)
          sound.play("charge", Math.min(12, event.b2b), pan, 0.045);
        const callout = $(`${side}-callout`);
        callout.replaceChildren();
        const spin = document.createElement("span");
        spin.className = "spin-label";
        spin.textContent = event.spin
          ? `${PIECE_NAMES[event.piece]}-SPIN${event.spin === "mini" ? " MINI" : ""}`
          : "";
        const title = document.createElement("strong");
        title.textContent = event.is_pc
          ? "ALL CLEAR"
          : ["", "SINGLE", "DOUBLE", "TRIPLE", "QUAD"][event.lines];
        const attack = document.createElement("span");
        attack.className = "attack-label";
        attack.textContent = event.sent ? `+${event.sent} ATTACK` : "";
        callout.append(spin, title, attack);
        callout.classList.remove("callout-pop");
        void callout.offsetWidth;
        callout.classList.add("callout-pop");
        calloutUntil[i] = now + 1500;
      }
    }
  });
  for (const id of predictedDrops)
    if (id < state.players[0].pieces - 4) predictedDrops.delete(id);
  if (state.game_over && !finishedSound) {
    finishedSound = true;
    sound.play(state.winner === "human" ? "pc" : "ko");
  }
}

function renderState() {
  if (!state) return;
  state.players.forEach((p, i) => renderPlayer(i === 0 ? "human" : "ai", p, i));
  const seconds = Math.floor(state.seconds);
  $("clock").textContent =
    `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
  $("inference-status").textContent = state.ai_waiting
    ? "AI 계산 중 · 실제 PPS가 설정값보다 낮을 수 있습니다."
    : `AI 목표 ${state.ai_pps.toFixed(2)} PPS · 같은 7-bag`;
  $("pause").textContent = state.paused ? "계속하기" : "일시정지";
  $("pause").disabled = state.game_over || Boolean(state.error);
  renderOverlay();
}

function renderOverlay() {
  const overlay = $("overlay");
  overlay.classList.toggle("pregame", !state?.has_started && !state?.game_over);
  const requestedPause = control.paused === true;
  overlay.hidden = Boolean(
    state &&
      !state.paused &&
      !requestedPause &&
      !state.game_over &&
      !disconnected &&
      !starting &&
      countdown === null,
  );
  $("match-status").textContent = starting
    ? "LOADING"
    : state?.game_over
      ? "FINISHED"
      : countdown !== null
        ? "READY"
        : overlay.hidden
          ? "LIVE"
          : state
            ? "PAUSED"
            : "READY";
  let title = "준비됐나요?";
  let detail = "NEXT 첫 칸의 미노부터 시작합니다.";
  let action = "대전 시작";
  if (starting) {
    title = "모델을 불러오는 중";
    detail = "첫 경기의 모델 준비에는 잠시 시간이 걸립니다.";
  } else if (disconnected) {
    title = "연결 확인 중";
    detail = "입력을 멈추고 서버 연결을 기다리고 있습니다.";
  } else if (state?.game_over) {
    title =
      state.winner === "human"
        ? "YOU WIN"
        : state.winner === "ai"
          ? "AI WINS"
          : "DRAW";
    detail = `${state.players[0].pieces}개 배치 · ${state.players[0].lines}줄 삭제 · ${state.players[0].sent}줄 공격`;
    action = "다시 대전";
  } else if (countdown !== null) {
    title = String(
      Math.max(1, Math.ceil((countdown - performance.now()) / 1000)),
    );
    detail = state?.has_started
      ? "키보드에 손을 올려 주세요."
      : "NEXT 맨 위가 첫 미노입니다.";
  } else if (state) {
    title = state.error ? "경기가 중단됐습니다" : "잠시 쉬어가기";
    detail = state.error
      ? "새 경기를 시작하거나 다른 모델을 선택하세요."
      : "설정을 바꾸고 준비되면 계속하세요.";
    action = state.error ? "새 경기" : "계속하기";
  }
  $("overlay-title").textContent = title;
  $("overlay-detail").textContent = detail;
  $("overlay-action").textContent = action;
  $("overlay-action").hidden = countdown !== null || starting || disconnected;
}

function renderBindings() {
  $("bindings").replaceChildren();
  for (const action of Object.keys(LABELS)) {
    const row = document.createElement("div");
    row.className = "binding";
    const label = document.createElement("span");
    label.textContent = LABELS[action];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "bind-key" + (binding === action ? " listening" : "");
    button.textContent =
      binding === action ? "키 입력…" : keyName(draftKeys[action]);
    button.setAttribute("aria-label", `${LABELS[action]} 키 변경`);
    button.onclick = () => {
      binding = action;
      $("binding-message").textContent =
        `${LABELS[action]}에 사용할 키를 누르세요.`;
      renderBindings();
    };
    row.append(label, button);
    $("bindings").append(row);
  }
}

function fillHandling(handling) {
  $("das").value = handling.das_ms;
  $("arr").value = handling.arr_ms;
  $("sdf").value = handling.sdf === 41 ? 20 : handling.sdf;
  $("instant-drop").checked = handling.sdf === 41;
  $("sdf").disabled = $("instant-drop").checked;
}

function openSettings() {
  pauseGame();
  draftKeys = { ...settings.keys };
  binding = null;
  renderBindings();
  fillHandling(settings.handling);
  $("sfx-volume").value = settings.volume;
  $("volume-value").textContent = `${settings.volume}%`;
  $("effects-mode").value = settings.effects;
  $("sound-preview").disabled = !settings.sound;
  $("binding-message").textContent = "";
  $("settings").showModal();
}

document.addEventListener("keydown", (event) => {
  if (binding) {
    event.preventDefault();
    if (event.repeat) return;
    if (event.code === "Escape") {
      binding = null;
      $("binding-message").textContent = "";
      renderBindings();
      return;
    }
    if (
      event.metaKey ||
      event.altKey ||
      event.code === "Tab" ||
      /^F\d+$/.test(event.code)
    ) {
      $("binding-message").textContent =
        "브라우저 단축키와 Tab, 기능키는 사용할 수 없습니다.";
      return;
    }
    const duplicate = Object.keys(draftKeys).find(
      (key) => key !== binding && draftKeys[key] === event.code,
    );
    if (duplicate) {
      $("binding-message").textContent =
        `${LABELS[duplicate]}에 이미 지정된 키입니다.`;
      return;
    }
    draftKeys[binding] = event.code;
    binding = null;
    $("binding-message").textContent = "저장을 누르면 적용됩니다.";
    renderBindings();
    return;
  }
  if (
    $("settings").open ||
    ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)
  )
    return;
  if (
    event.metaKey ||
    event.altKey ||
    (event.ctrlKey &&
      event.code !== "ControlLeft" &&
      event.code !== "ControlRight")
  )
    return;
  const action = Object.keys(settings.keys).find(
    (key) => settings.keys[key] === event.code,
  );
  if (!action) return;
  event.preventDefault();
  if (event.repeat || pressed.has(event.code)) return;
  if (action === "pause") {
    if (countdown !== null || (state && !state.paused)) pauseGame();
    else resumeGame();
    return;
  }
  if (action === "restart") {
    newGame();
    return;
  }
  if (
    !state ||
    state.paused ||
    state.game_over ||
    countdown !== null ||
    disconnected ||
    control.paused === true
  )
    return;
  pressed.set(event.code, action);
  input({ key: action, type: "keydown" });
});

document.addEventListener("keyup", (event) => {
  const action = pressed.get(event.code);
  if (!action) return;
  event.preventDefault();
  pressed.delete(event.code);
  input({ key: action, type: "keyup" });
});
window.addEventListener("blur", () => {
  focused = false;
  pauseGame();
});
window.addEventListener("focus", () => {
  focused = true;
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pauseGame();
});
window.addEventListener("pagehide", () => {
  if (matchId)
    fetch(`/api/human-matches/${matchId}/tick`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ close: true }),
      keepalive: true,
    }).catch(() => {});
});

$("start").onclick = newGame;
$("fullscreen").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    showError("브라우저의 전체화면 단축키(F11)를 사용해 주세요.");
  }
  $("fullscreen").blur();
};
$("overlay-action").onclick = () =>
  !state || state.game_over || state.error ? newGame() : resumeGame();
$("pause").onclick = () =>
  countdown !== null || !state?.paused ? pauseGame() : resumeGame();
$("model").onchange = () => {
  if (matchId) {
    pauseGame();
    showError("선택한 모델은 새 경기에 적용됩니다.");
  }
};
$("ai-pps").value = settings.ai_pps;
$("ai-pps").oninput = () => {
  if (
    !$("ai-pps").checkValidity() ||
    !Number.isFinite($("ai-pps").valueAsNumber)
  )
    return;
  settings.ai_pps = $("ai-pps").valueAsNumber;
  control.ai_pps = settings.ai_pps;
  saveSettings();
  pump();
};
$("ai-pps").onchange = () => $("ai-pps").blur();
$("settings-open").onclick = openSettings;
$("settings-close").onclick = () => {
  binding = null;
  $("settings").close();
  pump();
};
$("settings").addEventListener("cancel", () => {
  binding = null;
});
$("instant-drop").onchange = () => {
  $("sdf").disabled = $("instant-drop").checked;
};
$("reset-settings").onclick = () => {
  draftKeys = { ...DEFAULTS.keys };
  binding = null;
  renderBindings();
  fillHandling(DEFAULTS.handling);
  $("sfx-volume").value = DEFAULTS.volume;
  $("volume-value").textContent = `${DEFAULTS.volume}%`;
  $("effects-mode").value = DEFAULTS.effects;
};
$("settings-form").onsubmit = (event) => {
  event.preventDefault();
  settings.keys = { ...draftKeys };
  settings.handling = {
    das_ms: $("das").valueAsNumber,
    arr_ms: $("arr").valueAsNumber,
    sdf: $("instant-drop").checked ? 41 : $("sdf").valueAsNumber,
  };
  settings.volume = $("sfx-volume").valueAsNumber;
  settings.effects = $("effects-mode").value;
  updateSound();
  effects.forEach((fx) => {
    fx.mode = settings.effects;
  });
  control.handling = settings.handling;
  binding = null;
  saveSettings();
  $("settings").close();
};
function updateSound() {
  sound.setEnabled(settings.sound);
  sound.setVolume(settings.volume / 100);
  $("sound").textContent = settings.sound ? "소리 켜짐" : "소리 꺼짐";
  $("sound").setAttribute("aria-pressed", String(settings.sound));
}
$("sound").onclick = () => {
  settings.sound = !settings.sound;
  sound.unlock();
  updateSound();
  saveSettings();
};
$("sfx-volume").oninput = () => {
  $("volume-value").textContent = `${$("sfx-volume").value}%`;
};
$("sound-preview").onclick = () => {
  sound.setVolume($("sfx-volume").valueAsNumber / 100);
  sound.preview();
};
$("settings").addEventListener("close", updateSound);

function animate(now) {
  if (lastFrame && now - lastFrame < 100)
    frameMs = frameMs * 0.95 + (now - lastFrame) * 0.05;
  lastFrame = now;
  const active =
    state &&
    !state.paused &&
    !state.game_over &&
    !disconnected &&
    countdown === null &&
    control.paused !== true;
  if (active && now - lastPacket > 750) {
    disconnected = true;
    pauseGame();
    socket?.close();
  }
  if (active) predictor?.advance(now);
  if (state && (dirty || active)) {
    const human = predictor?.view() || state.players[0];
    drawBoard("human", human);
    renderPreviews("human", human);
    if (dirty) {
      drawBoard("ai", state.players[1]);
      renderPreviews("ai", state.players[1]);
    }
    if (inputPaintAt !== null) {
      inputPaintMs = Math.max(0, performance.now() - inputPaintAt);
      inputPaintAt = null;
    }
    if (dirty && (now - lastHud > 100 || !active)) {
      renderState();
      lastHud = now;
      $("performance").textContent =
        `${Math.round(1000 / frameMs)} FPS · 왕복 ${roundTrip.toFixed(0)} ms · 입력→그리기 ${inputPaintMs.toFixed(1)} ms`;
    }
    dirty = false;
  }
  effects.forEach((fx, i) => {
    fx.render(now);
    if (calloutUntil[i] && now > calloutUntil[i]) {
      $(`${i === 0 ? "human" : "ai"}-callout`).replaceChildren();
      calloutUntil[i] = 0;
    }
  });
  if (countdown !== null) {
    const beat = Math.max(0, Math.ceil((countdown - now) / 1000));
    if (beat !== countdownBeat) {
      countdownBeat = beat;
      sound.play(beat ? "count" : "go");
    }
    if (now >= countdown) {
      countdown = null;
      control.paused = false;
      showError("");
      pump();
    }
    renderOverlay();
  }
  requestAnimationFrame(animate);
}
renderKeyHelp();
updateSound();
effects.forEach((fx) => {
  fx.mode = settings.effects;
});
const readyLayout = new ResizeObserver(() => {
  const board = $("human-board").getBoundingClientRect(),
    arena = document.querySelector(".arena").getBoundingClientRect();
  $("overlay").style.setProperty(
    "--ready-x",
    `${board.left - arena.left + 10}px`,
  );
  $("overlay").style.setProperty(
    "--ready-y",
    `${board.top - arena.top + board.height * 0.43}px`,
  );
  $("overlay").style.setProperty("--ready-width", `${board.width - 20}px`);
});
readyLayout.observe(document.querySelector(".arena"));
readyLayout.observe($("human-board"));
drawBoard("human");
drawBoard("ai");
setInterval(pump, 250); // Heartbeat only; keyboard events send immediately.
requestAnimationFrame(animate);
try {
  const data = await api("/api/models");
  $("model").replaceChildren();
  const models = data.models.filter((model) => model.available);
  for (const model of [
    ...models,
    { id: "heuristic_aggro", name: "휴리스틱 · Aggro" },
    { id: "heuristic_downstack", name: "휴리스틱 · Downstack" },
  ]) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.name.replace("[Release] ", "");
    $("model").append(option);
  }
  if (
    models.some((model) => model.id === "release_models/bc_rl_5han_seed42.pt")
  )
    $("model").value = "release_models/bc_rl_5han_seed42.pt";
  $("device").textContent = `${data.device.toUpperCase()} · LOCAL`;
  await prepareOpening();
  renderOverlay();
  $("start").disabled = false;
  $("overlay-action").disabled = false;
} catch (error) {
  showError(
    `모델 목록을 불러오지 못했습니다. ${error.message} 페이지를 새로고침해 주세요.`,
  );
}
