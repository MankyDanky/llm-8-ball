let state = null;
let angle = 90;
let power = 0.75;
let sideSpin = 0;
let topSpin = 0;
let busy = false;
let resetting = false;
let turnRequest = null;
let dragging = null;
let botThinking = false;
let lastBotShot = null;
let visualBalls = null;
let playback = null;
let lastAnimation = null;
let generation = 0;
let callMenuOpen = false;
let lastPocketClipKey = null;

const GAME_STORAGE_KEY = 'pool-game-v1';

const byId = (id) => document.getElementById(id);
const canvas = byId('table');
const ctx = canvas.getContext('2d');
let cueOverlay = null;
const POCKET_LABELS = {
  lt: 'top-left corner', lc: 'left side', lb: 'bottom-left corner',
  rt: 'top-right corner', rc: 'right side', rb: 'bottom-right corner',
};
const POCKET_SHORT_LABELS = {
  lt: 'top left', lc: 'left side', lb: 'bottom left',
  rt: 'top right', rc: 'right side', rb: 'bottom right',
};

function pocketLabel(id) {
  return POCKET_LABELS[id] || id;
}

function selectedCall() {
  if (!state || state.phase !== 'regular' || state.turn !== 0 ||
      state.winner !== null || byId('safety').checked) return null;
  const ball = byId('callBall').value;
  const pocket = byId('callPocket').value;
  return state.legal_targets_by_player[0].includes(ball) && state.pockets[pocket] ?
    { ball, pocket } : null;
}

function setCallMenu(open) {
  callMenuOpen = open;
  byId('callMenu').classList.toggle('open', open);
  byId('callToggle').setAttribute?.('aria-expanded', String(open));
}

function updateCallToggle() {
  const toggle = byId('callToggle');
  toggle.hidden = !state || state.phase === 'break' || state.turn !== 0 ||
    state.winner !== null;
  if (byId('safety').checked) {
    toggle.textContent = 'Safety';
    return;
  }
  const call = selectedCall();
  toggle.textContent = call ? `${call.ball} → ${POCKET_SHORT_LABELS[call.pocket]}` : 'Call shot';
  toggle.setAttribute?.('aria-label', call ?
    `Called ball ${call.ball} to ${pocketLabel(call.pocket)}` : 'Call shot');
}

function view() {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width, height };
}

function updatePocketClip() {
  const felt = canvas.parentElement;
  if (!felt?.getBoundingClientRect) return;
  const ballRadius = Math.max(8, state.radius / state.width * canvas.clientWidth);
  const cornerSize = Math.ceil(ballRadius * 3.4);
  const sideSize = Math.ceil(ballRadius * 3.3);
  const key = `${felt.clientWidth}:${felt.clientHeight}:` +
    `${cornerSize}:${sideSize}:${window.matchMedia?.('(max-width: 760px)').matches}`;
  if (key === lastPocketClipKey) return;
  felt.parentElement.style.setProperty('--corner-size', `${cornerSize}px`);
  felt.parentElement.style.setProperty('--side-size', `${sideSize}px`);

  const bounds = felt.getBoundingClientRect();
  const width = bounds.width;
  const height = bounds.height;
  const mouth = (id) => {
    const rect = byId(`pocket-${id}`).getBoundingClientRect();
    return {
      x: (rect.left + rect.right) / 2 - bounds.left,
      y: (rect.top + rect.bottom) / 2 - bounds.top,
      r: rect.width / 2,
    };
  };
  const tl = mouth('lt');
  const lc = mouth('lc');
  const lb = mouth('lb');
  const rt = mouth('rt');
  const rc = mouth('rc');
  const rb = mouth('rb');
  const a = tl.r, b = rt.r, c = rb.r, d = lb.r;
  const sL = lc.r, sR = rc.r;
  // Each arc exposes a dark recess beneath the cloth. The felt and its
  // cushion border end at the mouth; nothing is drawn across the entrance.
  felt.style.clipPath = `path("M ${a} 0 L ${width - b} 0 ` +
    `A ${b} ${b} 0 0 0 ${width} ${b} ` +
    `L ${width} ${rc.y - sR} ` +
    `A ${sR} ${sR} 0 0 0 ${width} ${rc.y + sR} ` +
    `L ${width} ${height - c} ` +
    `A ${c} ${c} 0 0 0 ${width - c} ${height} ` +
    `L ${d} ${height} A ${d} ${d} 0 0 0 0 ${height - d} ` +
    `L 0 ${lc.y + sL} ` +
    `A ${sL} ${sL} 0 0 0 0 ${lc.y - sL} ` +
    `L 0 ${a} A ${a} ${a} 0 0 0 ${a} 0 Z")`;

  const surface = byId('tableSurface');
  const surfaceBounds = surface.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  surface.width = Math.round(surfaceBounds.width * dpr);
  surface.height = Math.round(surfaceBounds.height * dpr);
  const rail = surface.getContext('2d');
  rail.setTransform(dpr, 0, 0, dpr, 0, 0);
  rail.fillStyle = '#845c3e';
  rail.beginPath();
  rail.roundRect(0, 0, surfaceBounds.width, surfaceBounds.height,
    window.matchMedia?.('(max-width: 760px)').matches ? 18 : 24);
  rail.fill();
  rail.fillStyle = '#4b3024';
  rail.beginPath();
  rail.roundRect(5, 5, surfaceBounds.width - 10, surfaceBounds.height - 10,
    window.matchMedia?.('(max-width: 760px)').matches ? 13 : 19);
  rail.fill();
  const leftInset = bounds.left - surfaceBounds.left;
  const topInset = bounds.top - surfaceBounds.top;
  // Cut only the pocket bowls out of the wood. The felt is clipped to the
  // same openings, so the ball entrance stays clear without stray rail cuts.
  rail.globalCompositeOperation = 'destination-out';
  const pockets = [tl, lc, lb, rt, rc, rb];
  for (const pocket of pockets) {
    rail.beginPath();
    rail.arc(leftInset + pocket.x, topInset + pocket.y, pocket.r, 0, Math.PI * 2);
    rail.fill();
  }
  rail.globalCompositeOperation = 'destination-over';
  rail.fillStyle = '#020e0b';
  rail.beginPath();
  rail.roundRect(0, 0, surfaceBounds.width, surfaceBounds.height,
    window.matchMedia?.('(max-width: 760px)').matches ? 18 : 24);
  rail.fill();
  rail.globalCompositeOperation = 'source-over';
  lastPocketClipKey = key;
}

function screenPoint(ball, dimensions) {
  return [ball.x / state.width * dimensions.width,
    (1 - ball.y / state.length) * dimensions.height];
}

function tablePoint(event) {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width * state.width,
    y: (1 - (event.clientY - rect.top) / rect.height) * state.length };
}

function validCuePosition(point) {
  if (!state || state.placement === 'none') return false;
  const radius = state.radius;
  if (!(point.x > radius && point.x < state.width - radius &&
        point.y > radius && point.y < state.length - radius)) return false;
  if (state.placement === 'behind_line' && point.y >= state.length / 4) return false;
  return state.balls.every((ball) => ball.id === 'cue' ||
    Math.hypot(point.x - ball.x, point.y - ball.y) >= 2 * radius + 0.001);
}

function projectedCuePath(cue) {
  const dx = Math.cos(angle * Math.PI / 180);
  const dy = Math.sin(angle * Math.PI / 180);
  const radius = state.radius;
  const bounds = [];
  if (dx > 1e-9) bounds.push({ distance: (state.width - radius - cue.x) / dx, nx: 1, ny: 0 });
  else if (dx < -1e-9) bounds.push({ distance: (radius - cue.x) / dx, nx: -1, ny: 0 });
  if (dy > 1e-9) bounds.push({ distance: (state.length - radius - cue.y) / dy, nx: 0, ny: 1 });
  else if (dy < -1e-9) bounds.push({ distance: (radius - cue.y) / dy, nx: 0, ny: -1 });
  const wall = bounds.filter((hit) => hit.distance > 0)
    .reduce((nearest, hit) => hit.distance < nearest.distance ? hit : nearest,
      { distance: Infinity, nx: 0, ny: 0 });
  let distance = wall.distance;
  let normalX = wall.nx;
  let normalY = wall.ny;
  if (!Number.isFinite(distance)) distance = state.length;
  for (const ball of state.balls) {
    if (ball.id === 'cue') continue;
    const vx = ball.x - cue.x;
    const vy = ball.y - cue.y;
    const along = vx * dx + vy * dy;
    if (along <= 0) continue;
    const sideways = vx * vx + vy * vy - along * along;
    const collisionRadius = 2 * radius;
    if (sideways > collisionRadius * collisionRadius) continue;
    const contact = along - Math.sqrt(Math.max(0, collisionRadius * collisionRadius - sideways));
    if (contact >= 0 && contact < distance) {
      distance = contact;
      const impactX = cue.x + dx * distance;
      const impactY = cue.y + dy * distance;
      const centerGap = Math.hypot(ball.x - impactX, ball.y - impactY);
      normalX = centerGap > 1e-9 ? (ball.x - impactX) / centerGap : dx;
      normalY = centerGap > 1e-9 ? (ball.y - impactY) / centerGap : dy;
    }
  }
  const x = cue.x + dx * distance;
  const y = cue.y + dy * distance;
  // x/y track the cue-ball center for collision geometry. The guide itself
  // reaches the visible ball or cushion contact, one cue radius farther on.
  return { x, y, contact: { x: x + normalX * radius, y: y + normalY * radius } };
}

function syncShotControls() {
  byId('angleValue').textContent = `${angle.toFixed(1)}°`;
  byId('powerValue').textContent = `${Math.round(power * 100)}%`;
  byId('angleFine').value = angle.toFixed(1);
  byId('powerFine').value = power.toFixed(3);
}

function ensureCueOverlay() {
  if (cueOverlay) return cueOverlay;
  if (!document.createElementNS || !document.body?.appendChild) return null;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('aria-hidden', 'true');
  Object.assign(svg.style, {
    position: 'fixed', inset: '0', width: '100vw', height: '100vh',
    pointerEvents: 'none', zIndex: '5', overflow: 'hidden',
  });
  const paths = [14, 8, 3].map((strokeWidth, index) => {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-width', String(strokeWidth));
    path.setAttribute('stroke', ['#09231d', '#a46d3e', '#f5e1b4'][index]);
    if (index === 0) path.setAttribute('stroke-opacity', '0.65');
    svg.appendChild(path);
    return path;
  });
  document.body.appendChild(svg);
  cueOverlay = { svg, paths };
  return cueOverlay;
}

function hideCueOverlay() {
  if (cueOverlay) cueOverlay.svg.style.display = 'none';
}

function ballDrawingContext() {
  const layer = byId('ballLayer');
  if (!layer?.getContext) return ctx;
  const rect = layer.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (layer.width !== Math.round(rect.width * dpr) ||
      layer.height !== Math.round(rect.height * dpr)) {
    layer.width = Math.round(rect.width * dpr);
    layer.height = Math.round(rect.height * dpr);
  }
  const balls = layer.getContext('2d');
  balls.setTransform(dpr, 0, 0, dpr, 0, 0);
  balls.clearRect(0, 0, rect.width, rect.height);
  const feltRect = canvas.getBoundingClientRect();
  balls.translate(feltRect.left - rect.left, feltRect.top - rect.top);
  return balls;
}

function draw() {
  if (!state) return;
  const dimensions = view();
  updatePocketClip();
  const { width, height } = dimensions;
  const call = !playback ? selectedCall() : null;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = '#2a8e70';
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 10]);
  ctx.beginPath();
  ctx.moveTo(0, height * 0.75);
  ctx.lineTo(width, height * 0.75);
  ctx.stroke();
  ctx.setLineDash([]);

  // Called-pocket markers sit on the rail, outside the ball canvas.
  for (const id of Object.keys(POCKET_LABELS)) {
    byId(`pocket-${id}`).classList.toggle('called', call?.pocket === id);
  }

  if (state.turn === 0 && state.winner === null && !playback && !busy) {
    const cue = state.balls.find((ball) => ball.id === 'cue');
    if (cue) {
      const [x, y] = screenPoint(cue, dimensions);
      const [endX, endY] = screenPoint(projectedCuePath(cue).contact, dimensions);
      ctx.strokeStyle = '#f8e8a4';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([3, 7]);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(endX, endY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#f8e8a4';
      ctx.beginPath();
      ctx.arc(endX, endY, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const balls = ballDrawingContext();
  for (const ball of visualBalls || state.balls) {
    const [x, y] = screenPoint(ball, dimensions);
    const radius = Math.max(8, state.radius / state.width * width);
    balls.beginPath();
    balls.arc(x, y, radius, 0, Math.PI * 2);
    balls.fillStyle = ball.id === 'cue' ? '#f7f7ea' : ball.id === '8' ? '#101414' :
      Number(ball.id) < 8 ? '#e7b245' : '#f6f5e7';
    balls.fill();
    if (ball.id !== 'cue' && Number(ball.id) > 8) {
      // The band extends beyond the disk and is clipped to its silhouette.
      // That gives it curved ends flush with the outline, without white tabs.
      balls.save();
      balls.beginPath();
      balls.arc(x, y, radius, 0, Math.PI * 2);
      balls.clip();
      balls.fillStyle = '#d35f45';
      balls.fillRect(x - radius - 1, y - radius * 0.35,
        radius * 2 + 2, radius * 0.7);
      balls.restore();
    }
    // Stroke last so the stripe cannot cover or soften the ball's rim.
    balls.beginPath();
    balls.arc(x, y, radius, 0, Math.PI * 2);
    balls.strokeStyle = '#14251d';
    balls.lineWidth = 1.5;
    balls.stroke();
    if (ball.id !== 'cue') {
      balls.fillStyle = ball.id === '8' ? 'white' : '#17241e';
      balls.font = `bold ${Math.max(9, radius * 0.85)}px sans-serif`;
      balls.textAlign = 'center';
      balls.textBaseline = 'middle';
      balls.fillText(ball.id, x, y);
    }
  }

  // Draw target rings after every ball so a neighboring ball cannot cover them.
  if (state.phase === 'regular' && state.winner === null && !playback) {
    const targets = (visualBalls || state.balls).filter((ball) =>
      state.legal_targets_by_player[state.turn].includes(ball.id));
    for (const ball of targets) {
      const [x, y] = screenPoint(ball, dimensions);
      const radius = Math.max(8, state.radius / state.width * width);
      const called = call?.ball === ball.id;
      balls.beginPath();
      balls.arc(x, y, radius + (called ? 7 : 5), 0, Math.PI * 2);
      balls.strokeStyle = called ? '#fff3bc' :
        state.turn === 0 ? '#f4cf79' : '#a8c8ff';
      balls.lineWidth = called ? 4 : 2.5;
      balls.stroke();
    }
  }

  if (state.turn === 0 && state.winner === null && !playback && !busy) {
    const cue = state.balls.find((ball) => ball.id === 'cue');
    if (!cue) {
      hideCueOverlay();
      return;
    }
    const [x, y] = screenPoint(cue, dimensions);
    const bearing = angle * Math.PI / 180;
    const backX = -Math.cos(bearing);
    const backY = Math.sin(bearing);
    const radius = Math.max(8, state.radius / state.width * width);
    const tipDistance = radius + 5 + power * Math.min(55, width * 0.12);
    const stickLength = Math.min(width * 0.45, 220);
    const overlay = ensureCueOverlay();
    if (overlay) {
      const rect = canvas.getBoundingClientRect();
      const startX = rect.left + x + backX * tipDistance;
      const startY = rect.top + y + backY * tipDistance;
      const endX = rect.left + x + backX * (tipDistance + stickLength);
      const endY = rect.top + y + backY * (tipDistance + stickLength);
      const ferruleX = rect.left + x + backX * (tipDistance + Math.min(40, stickLength));
      const ferruleY = rect.top + y + backY * (tipDistance + Math.min(40, stickLength));
      overlay.svg.setAttribute('viewBox', `0 0 ${window.innerWidth} ${window.innerHeight}`);
      overlay.paths[0].setAttribute('d', `M ${startX} ${startY} L ${endX} ${endY}`);
      overlay.paths[1].setAttribute('d', `M ${startX} ${startY} L ${endX} ${endY}`);
      overlay.paths[2].setAttribute('d', `M ${startX} ${startY} L ${ferruleX} ${ferruleY}`);
      overlay.svg.style.display = '';
    } else {
      // Non-browser renderers still get a cue within the cloth.
      ctx.strokeStyle = '#a16a3c';
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(x + backX * tipDistance, y + backY * tipDistance);
      ctx.lineTo(x + backX * (tipDistance + stickLength),
        y + backY * (tipDistance + stickLength));
      ctx.stroke();
    }
  } else {
    hideCueOverlay();
  }
}

function groupLabel(group) {
  return group === 'solids' ? 'Solids (1–7)' :
    group === 'stripes' ? 'Stripes (9–15)' : 'Open table';
}

function cardGroupLabel(group, targets) {
  if (group === 'open') return 'Open';
  if (targets.length === 1 && targets[0] === '8') return '8 ball';
  return group === 'solids' ? 'Solids' : 'Stripes';
}

function describeOutcome(move) {
  const first = move.first_hit;
  const legalFirst = (move.legal_targets_before || []).includes(first);
  const contact = first ? `hit ${first} first${legalFirst ? '' : ' (illegal target)'}` :
    'missed every ball';
  const potted = (move.pocketed || []).filter((id) => id !== 'cue');
  const outcome = move.winner_after !== null ?
    `${move.foul ? 'foul · ' : ''}${move.winner_after === move.player ? 'won the game' : 'lost the game'}` :
    move.foul ? 'foul' : potted.length ?
      `potted ${potted.join(', ')}${!move.turn_reason && move.turn_after === move.player ? '; shoots again' : ''}` :
      'no pot';
  const details = [contact, outcome];
  if (Array.isArray(move.foul_reasons) && move.foul_reasons.length) {
    details.push(`foul reason: ${move.foul_reasons.join('; ')}`);
  } else if (move.foul) {
    if (move.scratch) details.push('foul reason: cue ball pocketed');
    else if (move.phase_before === 'regular' && !first) details.push('foul reason: no object ball hit');
    else if (move.phase_before === 'regular' && first && !legalFirst)
      details.push('foul reason: wrong ball hit first');
    else if (move.phase_before === 'regular' && !move.rail_after_contact && !potted.length)
      details.push('foul reason: no rail or object-ball pot after contact');
  }
  if (typeof move.turn_reason === 'string' && move.turn_reason.trim()) {
    details.push(move.turn_reason.trim());
  } else if (!move.foul && move.winner_after === null && move.turn_after !== move.player) {
    const calledBall = move.action?.call_ball;
    const actualPocket = (move.pocket_events || []).find(([id]) => id === calledBall)?.[1];
    if (calledBall && actualPocket && actualPocket !== move.action.call_pocket)
      details.push(`${calledBall} entered the ${pocketLabel(actualPocket)}, not the called pocket; turn passes`);
    else if (potted.length) details.push('no called ball entered its called pocket; turn passes');
    else details.push('no called pot; turn passes');
  }
  return details.join(' · ');
}

function moveCall(action, phase) {
  if (phase === 'break') return 'Break';
  if (action?.call_ball && action?.call_pocket)
    return `${action.call_ball} → ${POCKET_SHORT_LABELS[action.call_pocket] || pocketLabel(action.call_pocket)}`;
  return 'Safety';
}

function moveResult(move) {
  if (move.forfeit) return 'Forfeit · you win';
  if (move.winner_after != null)
    return move.winner_after === move.player ? 'Won on the 8' : 'Lost on the 8';
  if (move.foul) {
    if (move.scratch) return 'Scratch · ball in hand';
    if (move.phase_before === 'break') return 'Illegal break · ball in hand';
    if (!move.first_hit) return 'Foul: no contact · ball in hand';
    if (!(move.legal_targets_before || []).includes(move.first_hit))
      return 'Foul: wrong first ball · ball in hand';
    if (!move.rail_after_contact && !(move.pocketed || []).some((id) => id !== 'cue'))
      return 'Foul: no rail · ball in hand';
    return 'Foul · ball in hand';
  }
  const potted = (move.pocketed || []).filter((id) => id !== 'cue');
  if (potted.length && move.turn_after !== move.player &&
      move.phase_before !== 'break' && move.action?.call_ball && move.action?.call_pocket &&
      !(move.pocket_events || []).some(([id, pocket]) =>
        id === move.action.call_ball && pocket === move.action.call_pocket)) {
    return 'Missed call · turn passes';
  }
  return `${potted.length ? `Potted ${potted.join(', ')}` : 'No pot'} · ` +
    (move.turn_after === move.player ? 'shoots again' : 'turn passes');
}

function updateRecentMoves() {
  const history = resetting ? [] : state.history || [];
  const inMotion = playback && !playback.replay ? playback.data : null;
  const list = byId('recentCallList');
  list.replaceChildren();
  const empty = !history.length && !inMotion;
  list.hidden = empty;
  byId('movesEmpty').hidden = !empty;
  for (let index = 0; index < history.length + (inMotion ? 1 : 0); index++) {
    const current = index === history.length && inMotion;
    const move = current ? inMotion : history[index];
    const row = document.createElement('li');
    row.className = current ? 'current' : '';
    if (!current) row.title = describeOutcome(move);
    const number = document.createElement('span');
    number.className = 'number';
    number.textContent = String(index + 1);
    const actor = document.createElement('span');
    actor.className = 'actor';
    actor.textContent = move.player === 0 ? 'You' : 'Bot';
    const text = document.createElement('div');
    text.className = 'move-text';
    const call = document.createElement('span');
    call.className = 'call';
    call.textContent = move.forfeit ? 'Forfeit' : moveCall(move.action, move.phase_before || state.phase);
    const result = document.createElement('span');
    result.className = 'result';
    result.textContent = current ? 'Rolling…' : moveResult(move);
    text.append(call, result);
    row.append(number, actor, text);
    list.append(row);
  }
  list.scrollTop = list.scrollHeight;
}

function updateHistory() {
  const container = byId('shotHistory');
  container.replaceChildren();
  if (!state.history.length) {
    container.textContent = 'No shots yet.';
    return;
  }
  for (const move of [...state.history].reverse()) {
    const row = document.createElement('div');
    row.className = 'shot-entry' + (move.player === 1 ? ' bot' : '');
    const name = document.createElement('strong');
    name.textContent = `${move.player === 0 ? 'You' : 'Bot'} · ${groupLabel(move.group_before)}`;
    const call = move.action?.call_ball && move.action?.call_pocket ?
      `called ${move.action.call_ball} → ${pocketLabel(move.action.call_pocket)} · ` : '';
    const result = move.forfeit ? `forfeited: ${move.forfeit} · you win` :
      `${call}${describeOutcome(move)}`;
    row.append(name, document.createTextNode(` — ${result}`));
    container.append(row);
  }
}

function updateBotShotStatus() {
  const status = byId('botShotStatus');
  const title = byId('botShotTitle');
  const grid = byId('botShotGrid');
  const current = playback?.data.player === 1 ?
    { action: playback.data.action, phase: lastBotShot?.phase || state.phase } : null;
  const shot = current || lastBotShot;
  if (botThinking && !current) {
    status.hidden = false;
    status.classList.toggle('thinking', true);
    title.textContent = 'Bot thinking…';
    grid.replaceChildren();
    grid.hidden = true;
    return;
  }
  status.classList.toggle('thinking', false);
  status.hidden = !shot?.action;
  if (!shot?.action) return;
  title.textContent = current ? 'Bot shot · rolling…' : 'Last bot shot';
  grid.hidden = false;
  const action = shot.action;
  function detail(label, value, wide = false) {
    const row = document.createElement('div');
    row.className = `bot-shot-detail${wide ? ' wide' : ''}`;
    const name = document.createElement('span');
    name.textContent = label;
    const text = document.createElement('strong');
    text.textContent = value;
    row.append(name, text);
    return row;
  }
  const number = (value, digits = 1) => {
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(digits).replace(/\.0$/, '') : '—';
  };
  const side = Number(action.side_spin) || 0;
  const top = Number(action.top_spin) || 0;
  const signed = (value) => `${value > 0 ? '+' : ''}${value.toFixed(2)}`;
  const cue = Math.abs(side) < 0.005 && Math.abs(top) < 0.005 ?
    'Center' : `Side ${signed(side)} · Top ${signed(top)}`;
  const call = shot.phase === 'break' ? 'Break' :
    action.call_ball && action.call_pocket ?
      `Ball ${action.call_ball} → ${pocketLabel(action.call_pocket)}` : 'Safety';
  const details = [
    detail('Call', call, true),
    detail('Angle', `${number(action.angle_deg)}°`),
    detail('Power', `${number(Number(action.power) * 100, 0)}%`),
    detail('Cue strike', cue),
    detail('Elevation', `${number(action.elevation_deg ?? 0)}°`),
  ];
  if (action.cue_x != null && action.cue_y != null)
    details.push(detail('Cue ball placed',
      `x ${number(action.cue_x, 2)} · y ${number(action.cue_y, 2)}`, true));
  grid.replaceChildren(...details);
}

function update() {
  if (!state) {
    canvas.width = canvas.width;
    const ballLayer = byId('ballLayer');
    if (ballLayer) ballLayer.width = ballLayer.width;
    hideCueOverlay();
    byId('shotControls').hidden = true;
    byId('aimReadout').hidden = true;
    byId('options').hidden = true;
    byId('shoot').disabled = true;
    byId('bot').hidden = true;
    byId('replay').hidden = true;
    byId('skip').hidden = true;
    byId('secondaryTools').hidden = true;
    byId('reset').disabled = resetting;
    return;
  }
  const visiblePlayer = playback?.data.player ?? state.turn;
  const announcement = state.winner !== null ?
    `${state.winner === 0 ? 'You won' : 'Bot won'}. ${state.message || ''}` :
    playback ? `${visiblePlayer === 0 ? 'You are' : 'Bot is'} shooting.` :
      turnRequest === 'shot' && busy ? 'Simulating your shot.' :
      botThinking ? 'Bot is choosing a shot.' :
        `${state.turn === 0 ? 'Your' : 'Bot'} turn. ${state.message || ''}`;
  if (byId('announcement').textContent !== announcement)
    byId('announcement').textContent = announcement;
  byId('reset').textContent = state.winner === null ? 'New game' : 'Play again';
  for (const [player, prefix] of [[0, 'you'], [1, 'bot']]) {
    const card = byId(`${prefix}Card`);
    const active = state.winner === null && visiblePlayer === player;
    card.classList.toggle('active', active);
    card.classList.toggle('winner', state.winner === player);
    const name = player === 0 ? 'YOU' : 'BOT';
    const group = cardGroupLabel(state.groups[player], state.legal_targets_by_player[player]);
    byId(`${prefix}Name`).textContent = state.winner === player ? `${name} WON` : name;
    byId(`${prefix}Group`).textContent = group;
    card.setAttribute?.('aria-current', String(active));
    card.setAttribute?.('aria-label', `${player === 0 ? 'You' : 'Bot'}: ${group}` +
      (state.winner === player ? ', winner' : active ? ', at the table' : ''));
  }
  const humanCanShoot = state.turn === 0 && state.winner === null;
  if (!humanCanShoot) setCallMenu(false);
  byId('shotControls').hidden = !humanCanShoot || (busy && turnRequest !== 'shot');
  byId('aimReadout').hidden = !humanCanShoot || busy;
  byId('options').hidden = !humanCanShoot || busy;
  const pendingHumanShot = turnRequest === 'shot' && busy;
  const shootButton = byId('shoot');
  shootButton.disabled = busy || !humanCanShoot;
  shootButton.textContent = pendingHumanShot ?
    (playback ? 'Rolling…' : 'Simulating…') : 'Shoot';
  shootButton.classList.toggle('pending', pendingHumanShot);
  byId('callToggle').disabled = busy;
  byId('callBall').disabled = busy;
  byId('callPocket').disabled = busy;
  byId('safety').disabled = busy;
  byId('bot').hidden = state.turn !== 1 || state.winner !== null || busy ||
    !byId('error').textContent;
  byId('replay').hidden = !lastAnimation || (!humanCanShoot && state.winner === null);
  byId('replay').disabled = busy || !lastAnimation;
  byId('skip').hidden = !playback;
  byId('secondaryTools').hidden = byId('bot').hidden && byId('replay').hidden &&
    byId('skip').hidden;
  byId('reset').disabled = resetting;
  byId('safetyField').hidden = state.phase === 'break' || state.turn !== 0 || state.winner !== null;
  byId('callFields').hidden = state.phase === 'break' || state.turn !== 0 ||
    state.winner !== null || byId('safety').checked;

  const ballSelect = byId('callBall');
  const pocketSelect = byId('callPocket');
  if (state.turn === 0 && state.winner === null) {
    const legal = state.legal_targets_by_player[0];
    const oldBall = legal.includes(ballSelect.value) ? ballSelect.value : '';
    ballSelect.replaceChildren(new Option('Choose a ball', ''),
      ...legal.map((id) => new Option(`Ball ${id}`, id)));
    ballSelect.value = oldBall;
    const oldPocket = state.pockets[pocketSelect.value] ? pocketSelect.value : '';
    pocketSelect.replaceChildren(new Option('Choose a pocket', ''),
      ...Object.keys(state.pockets).map((id) => new Option(pocketLabel(id), id)));
    pocketSelect.value = oldPocket;
  }
  updateCallToggle();
  updateBotShotStatus();
  updateRecentMoves();
  updateHistory();
  draw();
}

function sampleFrame(frames, time) {
  if (time <= frames[0][0]) return frames[0][1].map(([id, x, y]) => ({ id, x, y }));
  const last = frames.length - 1;
  if (time >= frames[last][0]) return frames[last][1].map(([id, x, y]) => ({ id, x, y }));
  let left = 0;
  let right = last;
  while (right - left > 1) {
    const middle = Math.floor((left + right) / 2);
    if (frames[middle][0] <= time) left = middle;
    else right = middle;
  }
  const [startTime, startBalls] = frames[left];
  const [endTime, endBalls] = frames[right];
  const span = endTime - startTime;
  const fraction = span > 0 ? (time - startTime) / span : 1;
  const next = new Map(endBalls.map(([id, x, y]) => [id, [x, y]]));
  return startBalls.map(([id, x, y]) => {
    const end = next.get(id);
    return end ? { id, x: x + (end[0] - x) * fraction,
      y: y + (end[1] - y) * fraction } : { id, x, y };
  });
}

const MAX_SHOT_PLAYBACK_SECONDS = 9;

function animate(data, token, replay = false) {
  return new Promise((resolve, reject) => {
    const frames = data?.frames;
    // The last sampled frame is the actual end of the visible shot. A malformed
    // duration must never leave the overlay waiting for an impossible time.
    const duration = Number(frames?.[frames.length - 1]?.[0]);
    if (!Array.isArray(frames) || !frames.length || !Number.isFinite(duration) ||
        duration <= 0 || token !== generation || document.hidden) { resolve(); return; }
    const clip = { data, elapsed: 0, replay };
    playback = clip;
    try {
      visualBalls = sampleFrame(frames, 0);
      update();
    } catch (error) {
      playback = null;
      visualBalls = null;
      reject(error);
      return;
    }
    let previous = performance.now();
    let intervalId = null;
    let watchdogId = null;
    let rafId = null;
    let rafPending = false;
    let finished = false;
    const simulationRate = Math.max(1, duration / MAX_SHOT_PLAYBACK_SECONDS);

    function finish(error = null) {
      if (finished) return;
      finished = true;
      clearInterval(intervalId);
      clearTimeout(watchdogId);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (rafPending && typeof cancelAnimationFrame === 'function')
        cancelAnimationFrame(rafId);
      if (playback === clip) {
        playback = null;
        visualBalls = null;
        try { update(); } catch (updateError) { error ||= updateError; }
      }
      if (error) reject(error);
      else resolve();
    }
    clip.finish = finish;

    function onVisibilityChange() {
      if (document.hidden) finish();
    }

    function queueFrame() {
      if (rafPending || finished) return;
      rafPending = true;
      rafId = requestAnimationFrame(() => {
        rafPending = false;
        rafId = null;
        tick();
      });
    }

    function tick() {
      if (finished) return;
      if (token !== generation || playback !== clip) { finish(); return; }
      try {
        const now = performance.now();
        const speedValue = Number(byId('playbackSpeed').value);
        const speed = Number.isFinite(speedValue) && speedValue > 0 ?
          Math.min(speedValue, 8) : 1;
        clip.elapsed = Math.min(duration, clip.elapsed +
          Math.max(0, now - previous) / 1000 * speed * simulationRate);
        previous = now;
        visualBalls = sampleFrame(frames, clip.elapsed);
        draw();
        if (clip.elapsed >= duration) finish();
        else queueFrame();
      } catch (error) {
        finish(error);
      }
    }

    // requestAnimationFrame pauses in background tabs. The timer also keeps
    // playback moving when frames are delayed or never resume.
    intervalId = setInterval(tick, 125);
    watchdogId = setTimeout(() => finish(), 16000);
    document.addEventListener('visibilitychange', onVisibilityChange);
    queueFrame();
  });
}

function saveGame(snapshot) {
  if (!snapshot?.session) return;
  // Animation frames are only needed for the current shot and can exceed storage limits.
  const { animation, ...settledState } = snapshot;
  try { localStorage.setItem(GAME_STORAGE_KEY, JSON.stringify(settledState)); }
  catch (_) { /* Private browsing can disable storage. The current game still works. */ }
}

function clearSavedGame() {
  try { localStorage.removeItem(GAME_STORAGE_KEY); }
  catch (_) { /* Private browsing can disable storage. */ }
}

function restoreGame() {
  try {
    const snapshot = JSON.parse(localStorage.getItem(GAME_STORAGE_KEY));
    if (snapshot && typeof snapshot.session === 'string' && snapshot.session &&
        Array.isArray(snapshot.balls) && Array.isArray(snapshot.history) &&
        Array.isArray(snapshot.groups) &&
        Array.isArray(snapshot.legal_targets_by_player)) return snapshot;
    clearSavedGame();
  } catch (_) {
    clearSavedGame();
  }
  return null;
}

async function post(path, payload = {}) {
  const body = path === 'reset' || path === 'session' ? payload : path === 'shot' ?
    { session: state.session, action: payload } : { session: state.session };
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), path === 'bot' ? 180000 :
    path === 'shot' ? 90000 : 30000);
  try {
    const response = await fetch(`/api/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    let data;
    try { data = await response.json(); }
    catch (_) {
      const error = new Error(`Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    if (!response.ok) {
      const error = new Error((typeof data?.error === 'string' ? data.error :
        data?.error?.message) ||
        (typeof data?.detail === 'string' ? data.detail : '') ||
        `Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    return data;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Request timed out. Please retry.');
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function isInvalidSessionError(error) {
  return error.status === 400 &&
    /^Invalid(?: or expired)? game session$/.test(error.message);
}

function scheduleBot(token) {
  if (state?.turn !== 1 || state.winner !== null) return;
  botThinking = true;
  update();
  setTimeout(() => {
    if (token === generation && !busy && state?.turn === 1) playTurn('bot');
  }, 500);
}

async function playTurn(path, payload = {}) {
  if (busy || !state) return;
  const token = generation;
  busy = true;
  turnRequest = path;
  botThinking = path === 'bot';
  lastBotShot = null;
  if (path === 'shot') setCallMenu(false);
  byId('error').textContent = '';
  update();
  try {
    let result;
    try { result = await post(path, payload); }
    catch (error) {
      // A 502 means the server did not return a turn. One retry handles a
      // transient bot failure while preserving the original signed session.
      if (path !== 'bot' || error.status !== 502) throw error;
      await new Promise((resolve) => setTimeout(resolve, 900));
      if (token !== generation) return;
      result = await post(path, payload);
    }
    if (token !== generation) return;
    botThinking = false;
    // The server already completed the turn. Preserve it before playback so a
    // refresh during the animation resumes from the correct table state.
    saveGame(result);
    if (path === 'bot' && result.animation?.action)
      lastBotShot = { action: result.animation.action, phase: state.phase };
    if (result.animation) {
      lastAnimation = result.animation;
      try { await animate(result.animation, token); }
      catch (error) { console.error('Shot animation failed:', error); }
    }
    if (token !== generation) return;
    const { animation, ...settledState } = result;
    state = settledState;
    saveGame(state);
    if (path === 'shot') {
      byId('callBall').value = '';
      byId('callPocket').value = '';
      byId('safety').checked = false;
      setCallMenu(false);
    }
    visualBalls = null;
    playback = null;
    busy = false;
    turnRequest = null;
    update();
    scheduleBot(token);
  } catch (error) {
    if (token !== generation) return;
    if (isInvalidSessionError(error)) {
      clearSavedGame();
      state = null;
      await newGame({}, 'Game session expired. A new game has started.');
      return;
    }
    byId('error').textContent = error.message;
    botThinking = false;
    playback = null;
    visualBalls = null;
    busy = false;
    turnRequest = null;
    update();
  }
}

async function newGame(payload = {}, notice = '') {
  const token = ++generation;
  dragging = null;
  playback = null;
  visualBalls = null;
  botThinking = false;
  turnRequest = null;
  lastBotShot = null;
  busy = true;
  resetting = true;
  byId('error').textContent = '';
  update();
  try {
    const result = await post('reset', payload);
    if (token !== generation) return;
    const { animation, ...settledState } = result;
    state = settledState;
    saveGame(state);
    lastAnimation = null;
    angle = 90;
    power = 0.75;
    sideSpin = 0;
    topSpin = 0;
    syncShotControls();
    byId('elevation').value = '0';
    byId('elevationValue').textContent = '0°';
    byId('spinDot').style.left = '50%';
    byId('spinDot').style.top = '50%';
    byId('spinValue').innerHTML = 'Side 0.00<br>Top 0.00';
    byId('safety').checked = false;
    byId('callBall').value = '';
    byId('callPocket').value = '';
    setCallMenu(false);
    byId('error').textContent = notice;
  } catch (error) {
    if (token === generation) byId('error').textContent = error.message;
  } finally {
    if (token === generation) {
      busy = false;
      resetting = false;
      update();
    }
  }
}

async function resumeGame(snapshot) {
  const token = generation;
  busy = true;
  resetting = true;
  byId('announcement').textContent = 'Resuming game.';
  update();
  try {
    const verified = await post('session', { session: snapshot.session });
    if (token !== generation) return;
    state = verified;
    saveGame(state);
    busy = false;
    resetting = false;
    update();
    scheduleBot(token);
  } catch (error) {
    if (token !== generation) return;
    busy = false;
    resetting = false;
    if (isInvalidSessionError(error)) {
      clearSavedGame();
      await newGame({}, 'Saved game expired. A new game has started.');
    } else {
      byId('error').textContent = `Could not resume game: ${error.message}`;
      update();
    }
  }
}

function shoot() {
  if (!state || busy || state.turn !== 0) return;
  const shot = { angle_deg: angle, power,
    side_spin: sideSpin, top_spin: topSpin,
    elevation_deg: Number(byId('elevation').value) };
  if (state.placement !== 'none') {
    const cue = state.balls.find((ball) => ball.id === 'cue');
    shot.cue_x = cue.x;
    shot.cue_y = cue.y;
  }
  if (state.phase !== 'break' && !byId('safety').checked) {
    const call = selectedCall();
    if (!call) {
      byId('error').textContent = 'Choose both a ball and a pocket, or check Play a safety.';
      if (window.matchMedia?.('(max-width: 760px)').matches) {
        setCallMenu(true);
        byId('callBall').focus?.();
      }
      return;
    }
    shot.call_ball = call.ball;
    shot.call_pocket = call.pocket;
  }
  playTurn('shot', shot);
}

canvas.addEventListener('pointerdown', (event) => {
  if (!state || busy || dragging || state.turn !== 0 || state.winner !== null) return;
  const point = tablePoint(event);
  const cue = state.balls.find((ball) => ball.id === 'cue');
  if (state.placement !== 'none' &&
      Math.hypot(point.x - cue.x, point.y - cue.y) < state.radius * 2.5) {
    dragging = { mode: 'place', pointerId: event.pointerId };
  } else {
    dragging = { mode: 'aim', pointerId: event.pointerId,
      startX: event.clientX, startY: event.clientY };
  }
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', (event) => {
  if (!dragging || !state || event.pointerId !== dragging.pointerId) return;
  if (dragging.mode === 'aim') {
    const dx = event.clientX - dragging.startX;
    const dy = event.clientY - dragging.startY;
    const distance = Math.hypot(dx, dy);
    if (distance < 4) return; // A tap never changes aim or power.
    angle = (Math.atan2(dy, -dx) * 180 / Math.PI + 360) % 360;
    power = Math.min(1, distance / Math.max(120, canvas.clientWidth * 0.4));
    syncShotControls();
    draw();
  } else {
    const point = tablePoint(event);
    if (!validCuePosition(point)) return;
    const cue = state.balls.find((ball) => ball.id === 'cue');
    cue.x = point.x;
    cue.y = point.y;
    draw();
  }
});
function endTableDrag(event) {
  if (dragging?.pointerId === event.pointerId) dragging = null;
}
canvas.addEventListener('pointerup', endTableDrag);
canvas.addEventListener('pointercancel', endTableDrag);

function setSpin(event) {
  const rect = byId('spin').getBoundingClientRect();
  const x = (event.clientX - rect.left - rect.width / 2) / (rect.width / 2);
  const y = (event.clientY - rect.top - rect.height / 2) / (rect.height / 2);
  const distance = Math.hypot(x, y);
  // Pooltool's negative side offset hits the right side of the cue ball.
  // Keep a tiny margin at the contact limit so floating point arithmetic
  // cannot turn a valid drag into a rejected shot.
  const limit = 0.949999;
  const scale = distance > limit ? limit / distance : 1;
  sideSpin = -x * scale;
  topSpin = -y * scale;
  byId('spinDot').style.left = `${50 - sideSpin * 50}%`;
  byId('spinDot').style.top = `${50 - topSpin * 50}%`;
  byId('spinValue').innerHTML = `Side ${sideSpin.toFixed(2)}<br>Top ${topSpin.toFixed(2)}`;
}
byId('spin').addEventListener('pointerdown', (event) => {
  byId('spin').setPointerCapture(event.pointerId);
  setSpin(event);
});
byId('spin').addEventListener('pointermove', (event) => {
  if (event.buttons) setSpin(event);
});

syncShotControls();

byId('angleFine').addEventListener('change', () => {
  const raw = byId('angleFine').value.trim();
  const value = Number(raw);
  if (raw && Number.isFinite(value)) angle = ((value % 360) + 360) % 360;
  syncShotControls();
  draw();
});
byId('powerFine').addEventListener('change', () => {
  const raw = byId('powerFine').value.trim();
  const value = Number(raw);
  if (raw && Number.isFinite(value)) power = Math.max(0, Math.min(1, value));
  syncShotControls();
  draw();
});
byId('elevation').addEventListener('input', () => {
  byId('elevationValue').textContent = `${byId('elevation').value}°`;
  draw();
});

byId('shoot').onclick = shoot;
byId('bot').onclick = () => playTurn('bot');
byId('reset').onclick = () => newGame();
byId('callToggle').onclick = () => setCallMenu(!callMenuOpen);
byId('safety').addEventListener('change', () => {
  update();
  if (byId('safety').checked && window.matchMedia?.('(max-width: 760px)').matches)
    setCallMenu(false);
});
function callChanged() {
  updateCallToggle();
  draw();
  if (selectedCall() && window.matchMedia?.('(max-width: 760px)').matches)
    setCallMenu(false);
}
byId('callBall').addEventListener('change', callChanged);
byId('callPocket').addEventListener('change', callChanged);
byId('skip').onclick = () => playback?.finish();
byId('replay').onclick = async () => {
  if (busy || !lastAnimation) return;
  const token = generation;
  busy = true;
  try { await animate(lastAnimation, token, true); }
  catch (error) { console.error('Shot replay failed:', error); }
  finally {
    if (token === generation) { busy = false; update(); }
  }
};
byId('helpOpen').onclick = () => byId('helpDialog').showModal();
byId('helpClose').onclick = () => byId('helpDialog').close();
byId('helpDialog').addEventListener('click', (event) => {
  if (event.target === byId('helpDialog')) byId('helpDialog').close();
});
window.addEventListener('resize', draw);
window.addEventListener('scroll', draw, { passive: true });
window.addEventListener('error', (event) => {
  byId('error').textContent = `Game error: ${event.message}`;
});

const restoredGame = restoreGame();
if (restoredGame) {
  resumeGame(restoredGame);
} else {
  newGame();
}
