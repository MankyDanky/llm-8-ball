import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInContext, createContext } from 'node:vm';

const gameSource = readFileSync(new URL('../play/game.js', import.meta.url), 'utf8');

function testNode() {
  return {
    textContent: '', className: '', title: '', children: [],
    append(...nodes) { this.children.push(...nodes); },
  };
}

function startGame(placement, mobile = false) {
  const listeners = {};
  const elements = new Map();
  const requests = [];
  const context2d = new Proxy({}, { get: () => () => {} });
  const canvas = {
    clientWidth: 500, clientHeight: 1000, width: 0, height: 0,
    getContext: () => context2d,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 500, height: 1000 }),
    addEventListener: (event, handler) => { listeners[event] = handler; },
    setPointerCapture: () => {},
  };
  const element = (id) => {
    if (!elements.has(id)) {
      const classes = new Set();
      elements.set(id, {
      addEventListener: () => {}, style: {}, value: '', checked: false, hidden: false,
      classList: {
        toggle(name, force) {
          if (force) classes.add(name);
          else classes.delete(name);
        },
        contains(name) { return classes.has(name); },
      }, options: [],
      replaceChildren(...children) { this.options = children; },
      append(...children) { this.options.push(...children); },
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
      });
    }
    return elements.get(id);
  };
  const document = {
    getElementById: (id) => id === 'table' ? canvas : element(id),
    createElement: () => testNode(),
    createTextNode: (value) => ({ textContent: value }),
  };
  const context = createContext({
    document, window: { devicePixelRatio: 1, addEventListener: () => {},
      matchMedia: () => ({ matches: mobile }) },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch: (url, options) => { requests.push({ url, options }); return new Promise(() => {}); },
    requestAnimationFrame: () => {},
  });
  runInContext(gameSource, context);
  const gameState = {
    width: 0.9906, length: 1.9812, radius: 0.028575,
    placement, phase: placement === 'behind_line' ? 'break' : 'regular',
    turn: 0, winner: null, groups: ['open', 'open'],
    message: 'Your turn.', bot_source: 'preview', history: [],
    pockets: {}, legal_targets: [], legal_targets_by_player: [[], []],
    balls: [
      { id: 'cue', x: 0.5, y: 0.25 },
      { id: '1', x: 0.5, y: 0.6 },
    ],
  };
  context.testState = gameState;
  runInContext('state = testState', context);
  const pointEvent = (x, y) => ({
    pointerId: 1,
    clientX: x / gameState.width * 500,
    clientY: (1 - y / gameState.length) * 1000,
  });
  listeners.pointerdown(pointEvent(0.5, 0.25));
  return {
    cue: gameState.balls[0],
    state: gameState,
    element,
    run: (code) => runInContext(code, context),
    requests,
    move: (x, y) => listeners.pointermove(pointEvent(x, y)),
    aimGesture: (dx, dy, move = true) => {
      listeners.pointerup({ pointerId: 1 });
      const start = { pointerId: 1, clientX: 300, clientY: 500 };
      listeners.pointerdown(start);
      if (move) listeners.pointermove({ ...start, clientX: 300 + dx, clientY: 500 + dy });
      listeners.pointerup({ pointerId: 1 });
      return Array.from(runInContext('[angle, power]', context));
    },
    guide: () => {
      return Array.from(runInContext('Object.values(projectedCuePath(state.balls[0]))', context));
    },
    shootSafety: () => {
      element('safety').checked = true;
      element('elevation').value = '0';
      runInContext('shoot()', context);
      return requests.find(({ url }) => url === '/api/shot');
    },
    isValid: (x, y) => {
      context.testPoint = { x, y };
      return runInContext('validCuePosition(testPoint)', context);
    },
    spinAt: (clientX, clientY) => {
      context.spinEvent = { clientX, clientY };
      return runInContext('setSpin(spinEvent); [sideSpin, topSpin, byId("spinDot").style.left]', context);
    },
  };
}

test('ball-in-hand dragging rejects overlapping and out-of-bounds positions', () => {
  const game = startGame('anywhere');
  game.move(0.5, 0.6);
  assert.deepEqual([game.cue.x, game.cue.y], [0.5, 0.25]);
  game.move(0.028575, 0.4);
  assert.deepEqual([game.cue.x, game.cue.y], [0.5, 0.25]);
  game.move(0.7, 0.4);
  assert.equal(game.isValid(game.cue.x, game.cue.y), true);
  assert.ok(Math.abs(game.cue.x - 0.7) < 1e-12);
  assert.ok(Math.abs(game.cue.y - 0.4) < 1e-12);
});

test('break placement remains strictly behind the head line', () => {
  const game = startGame('behind_line');
  game.move(0.6, 1.9812 / 4);
  assert.deepEqual([game.cue.x, game.cue.y], [0.5, 0.25]);
  game.move(0.6, 0.4);
  assert.equal(game.isValid(game.cue.x, game.cue.y), true);
  assert.ok(Math.abs(game.cue.y - 0.4) < 1e-12);
});

test('strike point maps right-side contact to Pooltool negative side spin', () => {
  const game = startGame('anywhere');
  const [side, top, dotLeft] = game.spinAt(90, 50);
  assert.ok(side < 0);
  assert.ok(Math.abs(top) < 1e-12);
  assert.ok(Number.parseFloat(dotLeft) > 50);
});

test('diagonal strike point stays inside the exact physics contact limit', () => {
  const game = startGame('anywhere');
  const [side, top] = game.spinAt(90, 10);
  assert.ok(side < 0 && top > 0);
  assert.ok(side * side + top * top <= 0.9025);
});

test('pullback drag sets direction and power; a tap does not aim', () => {
  const game = startGame('none');
  assert.deepEqual(game.aimGesture(150, 150, false), [90, 0.75]);
  const upTable = game.aimGesture(0, 100);
  assert.ok(Math.abs(upTable[0] - 90) < 1e-9);
  assert.ok(Math.abs(upTable[1] - 0.5) < 1e-9);
  const right = game.aimGesture(-220, 0);
  assert.ok(Math.abs(right[0]) < 1e-9);
  assert.equal(right[1], 1);
  const shot = game.shootSafety();
  assert.ok(shot);
  const payload = JSON.parse(shot.options.body);
  assert.equal(payload.angle_deg, 0);
  assert.equal(payload.power, 1);
  assert.equal(payload.elevation_deg, 0);
});

test('dotted guide stops where the cue ball first reaches an object ball', () => {
  const game = startGame('none');
  const [x, y] = game.guide();
  assert.ok(Math.abs(x - 0.5) < 1e-9);
  assert.ok(Math.abs(y - (0.6 - 2 * game.state.radius)) < 1e-9);
});

test('dotted guide reaches the visible ball and cushion contact', () => {
  const game = startGame('none');
  const ballContact = Array.from(game.run('Object.values(projectedCuePath(state.balls[0]).contact)'));
  assert.ok(Math.abs(ballContact[0] - 0.5) < 1e-9);
  assert.ok(Math.abs(ballContact[1] - (0.6 - game.state.radius)) < 1e-9);

  game.run('state.balls = [state.balls[0]]; angle = 0');
  const wallContact = Array.from(game.run('Object.values(projectedCuePath(state.balls[0]).contact)'));
  assert.ok(Math.abs(wallContact[0] - game.state.width) < 1e-9);
  assert.ok(Math.abs(wallContact[1] - 0.25) < 1e-9);
});

test('glancing guide ends on the object ball rim', () => {
  const game = startGame('none');
  game.state.balls[1].x = 0.5 + 1.5 * game.state.radius;
  const contact = Array.from(game.run('Object.values(projectedCuePath(state.balls[0]).contact)'));
  assert.ok(contact[0] > 0.5);
  assert.ok(Math.abs(Math.hypot(contact[0] - game.state.balls[1].x,
    contact[1] - game.state.balls[1].y) - game.state.radius) < 1e-9);
});

test('mobile call tray opens for a missing call and closes after both choices', () => {
  const game = startGame('none', true);
  game.state.legal_targets_by_player[0] = ['1'];
  game.state.pockets = { lc: [0, 0.99] };
  game.run('update()');
  assert.equal(game.element('callToggle').textContent, 'Call shot');
  game.run('shoot()');
  assert.equal(game.run('callMenuOpen'), true);
  game.element('callBall').value = '1';
  game.run('callChanged()');
  assert.equal(game.run('callMenuOpen'), true);
  game.element('callPocket').value = 'lc';
  game.run('callChanged()');
  assert.equal(game.run('callMenuOpen'), false);
  assert.equal(game.element('callToggle').textContent, '1 → left side');
  game.run('shoot()');
  const request = game.requests.find(({ url }) => url === '/api/shot');
  assert.equal(JSON.parse(request.options.body).call_ball, '1');
  assert.equal(JSON.parse(request.options.body).call_pocket, 'lc');
});

test('compact turn indicator follows the player whose shot is shown', () => {
  const game = startGame('behind_line');
  game.run('update()');
  assert.equal(game.element('youCard').classList.contains('active'), true);
  assert.equal(game.element('botCard').classList.contains('active'), false);
  assert.equal(game.element('youName').textContent, 'YOU');
  assert.equal(game.element('youGroup').textContent, 'Open');

  game.state.turn = 1;
  game.state.phase = 'regular';
  game.state.placement = 'none';
  game.run('update()');
  assert.equal(game.element('youCard').classList.contains('active'), false);
  assert.equal(game.element('botCard').classList.contains('active'), true);
  game.run('playback = { data: { player: 0 } }; update()');
  assert.equal(game.element('youCard').classList.contains('active'), true);
  assert.equal(game.element('botCard').classList.contains('active'), false);
  game.run('playback = null');

  game.state.groups = ['solids', 'stripes'];
  game.state.legal_targets_by_player = [['8'], ['9', '10']];
  game.run('update()');
  assert.equal(game.element('youGroup').textContent, '8 ball');
  assert.equal(game.element('botGroup').textContent, 'Stripes');
});

test('move list shows calls and outcomes and does not duplicate a replay', () => {
  const game = startGame('none');
  game.run('update()');
  assert.equal(game.element('recentCalls').hidden, false);
  assert.equal(game.element('movesEmpty').hidden, false);
  assert.equal(game.element('recentCallList').hidden, true);
  game.state.phase = 'regular';
  game.state.history = [
    { player: 0, phase_before: 'regular', group_before: 'solids',
      action: { call_ball: '1', call_pocket: 'lt' }, first_hit: '1',
      legal_targets_before: ['1'], pocketed: ['1'], pocket_events: [['1', 'lt']],
      winner_after: null, foul: false, turn_after: 0 },
    { player: 0, phase_before: 'regular', group_before: 'solids',
      action: { call_ball: '2', call_pocket: 'lb' }, first_hit: '2',
      legal_targets_before: ['2'], pocketed: ['cue'], pocket_events: [['cue', 'lb']],
      winner_after: null, foul: true, scratch: true, turn_after: 1 },
    { player: 1, phase_before: 'regular', group_before: 'stripes',
      action: { call_ball: '9', call_pocket: 'rc' }, first_hit: '9',
      legal_targets_before: ['9'], pocketed: [], pocket_events: [],
      winner_after: null, foul: false, turn_after: 0 },
    { player: 0, phase_before: 'regular', group_before: 'solids',
      action: { call_ball: '3', call_pocket: 'lb' }, first_hit: '3',
      legal_targets_before: ['3'], pocketed: ['3'], pocket_events: [['3', 'lc']],
      winner_after: null, foul: false, turn_after: 1 },
  ];
  game.run('update()');
  const rows = () => game.element('recentCallList').options;
  const detail = (index, line) => rows()[index].children[2].children[line].textContent;
  assert.equal(game.element('recentCalls').hidden, false);
  assert.equal(game.element('movesEmpty').hidden, true);
  assert.equal(game.element('recentCallList').hidden, false);
  assert.equal(rows().length, 4);
  assert.equal(detail(0, 0), '1 → top left');
  assert.equal(detail(0, 1), 'Potted 1 · shoots again');
  assert.equal(detail(1, 1), 'Scratch · ball in hand');
  assert.equal(rows()[2].children[1].textContent, 'Bot');
  assert.equal(detail(2, 1), 'No pot · turn passes');
  assert.equal(detail(3, 1), 'Missed call · turn passes');

  game.run('playback = { data: { player: 0, action: { call_ball: "10", call_pocket: "rb" } }, replay: false }; update()');
  assert.equal(rows().length, 5);
  assert.equal(detail(4, 0), '10 → bottom right');
  assert.equal(detail(4, 1), 'Rolling…');
  game.run('playback.replay = true; update()');
  assert.equal(rows().length, 4);
});

test('bot status changes from thinking to shot details and clears for the next shot', () => {
  const game = startGame('none');
  game.run('state.turn = 1; botThinking = true; update()');
  assert.equal(game.element('botShotStatus').hidden, false);
  assert.equal(game.element('botShotTitle').textContent, 'Bot thinking…');

  game.run(`botThinking = false;
    lastBotShot = { phase: 'regular', action: {
      angle_deg: 123.4, power: 0.68, side_spin: 0.2, top_spin: -0.12,
      elevation_deg: 5, call_ball: '7', call_pocket: 'rb'
    } };
    playback = { data: { player: 1, action: lastBotShot.action } }; update()`);
  assert.equal(game.element('botShotTitle').textContent, 'Bot shot');
  const values = game.element('botShotGrid').options.map((row) => row.children[1].textContent);
  assert.deepEqual(values, [
    'Ball 7 → bottom-right corner', '123.4°', '68%',
    'Side +0.20 · Top -0.12', '5°',
  ]);
  game.run('playback = null; update()');
  assert.equal(game.element('botShotTitle').textContent, 'Last bot shot');
  game.run('lastBotShot = null; update()');
  assert.equal(game.element('botShotStatus').hidden, true);
});

test('cue stick stays above the rail and follows the table on scroll', () => {
  const svgNodes = [];
  const svgNode = () => ({
    style: {}, attributes: {}, children: [],
    setAttribute(name, value) { this.attributes[name] = value; },
    appendChild(child) { this.children.push(child); },
  });
  let tableTop = 50;
  const canvas = {
    clientWidth: 500, clientHeight: 1000, width: 0, height: 0,
    getContext: () => new Proxy({}, { get: () => () => {} }),
    getBoundingClientRect: () => ({ left: 100, top: tableTop, width: 500, height: 1000 }),
    addEventListener: () => {},
  };
  const document = {
    getElementById: (id) => id === 'table' ? canvas :
      { addEventListener: () => {}, classList: { toggle: () => {} } },
    createElementNS: () => svgNode(),
    body: { appendChild(node) { svgNodes.push(node); } },
  };
  const context = createContext({
    document, window: { devicePixelRatio: 1, innerWidth: 1200, innerHeight: 1300,
      addEventListener: () => {} },
    fetch: () => new Promise(() => {}), requestAnimationFrame: () => {},
  });
  runInContext(gameSource, context);
  context.testState = {
    width: 0.9906, length: 1.9812, radius: 0.028575,
    phase: 'break', placement: 'none', turn: 0, winner: null,
    pockets: {}, legal_targets_by_player: [[], []],
    balls: [{ id: 'cue', x: 0.5, y: 0.25 }],
  };
  runInContext('state = testState; draw()', context);
  assert.equal(svgNodes.length, 1);
  const overlay = svgNodes[0];
  assert.equal(overlay.style.pointerEvents, 'none');
  assert.equal(overlay.style.zIndex, '5');
  const wood = overlay.children[1];
  const endY = Number(wood.attributes.d.match(/L [\d.-]+ ([\d.-]+)$/)[1]);
  assert.ok(endY > tableTop + canvas.clientHeight, 'the cue reaches past the cloth edge');
  const firstPath = wood.attributes.d;
  tableTop += 40;
  runInContext('draw()', context);
  assert.notEqual(wood.attributes.d, firstPath);
  runInContext('busy = true; draw()', context);
  assert.equal(overlay.style.display, 'none');
});

test('assigned groups and winner stay visible after a game', () => {
  const elements = new Map();
  const makeElement = () => ({
    textContent: '', value: '', options: [], style: {}, checked: false,
    classList: { toggle: () => {} }, addEventListener: () => {},
    replaceChildren(...children) { this.options = children; },
  });
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };
  const canvas = {
    ...makeElement(), clientWidth: 500, clientHeight: 1000, width: 0, height: 0,
    getContext: () => new Proxy({}, { get: () => () => {} }),
  };
  const context = createContext({
    document: { getElementById: (id) => id === 'table' ? canvas : element(id) },
    window: { devicePixelRatio: 1, addEventListener: () => {} },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch: () => new Promise(() => {}), requestAnimationFrame: () => {},
  });
  runInContext(gameSource, context);
  context.testState = {
    width: 0.9906, length: 1.9812, radius: 0.028575,
    phase: 'regular', placement: 'none', turn: 0, winner: 1,
    message: 'You pocketed the 8 before it was legal.', bot_source: 'trajectory',
    groups: ['solids', 'stripes'], legal_targets: ['1', '2'],
    legal_targets_by_player: [['1', '2'], ['9', '10']],
    balls: [{ id: 'cue', x: 0.5, y: 0.3 }, { id: '1', x: 0.4, y: 0.8 }],
    pockets: {}, history: [],
  };
  runInContext('state = testState; update()', context);
  assert.equal(element('botName').textContent, 'BOT WON');
  assert.match(element('announcement').textContent, /Bot won.*You pocketed the 8/);
  assert.equal(element('youGroup').textContent, 'Solids');
  assert.equal(element('botGroup').textContent, 'Stripes');
  assert.equal(element('reset').textContent, 'Play again');
  assert.equal(element('shotControls').hidden, true);
  assert.equal(element('aimReadout').hidden, true);
});

test('a late initial state response cannot replace a new game', async () => {
  const elements = new Map();
  const makeElement = () => ({
    textContent: '', value: '', options: [], style: {}, checked: false,
    classList: { toggle: () => {} }, addEventListener: () => {},
    replaceChildren(...children) { this.options = children; },
  });
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };
  const canvas = {
    ...makeElement(), clientWidth: 500, clientHeight: 1000, width: 0, height: 0,
    getContext: () => new Proxy({}, { get: () => () => {} }),
  };
  const pending = new Map();
  const context = createContext({
    document: { getElementById: (id) => id === 'table' ? canvas : element(id) },
    window: { devicePixelRatio: 1, addEventListener: () => {} },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch: (url, payload) => new Promise((resolve) => pending.set(url, { resolve, payload })),
    requestAnimationFrame: () => {},
  });
  const gameState = (message) => ({
    width: 0.9906, length: 1.9812, radius: 0.028575,
    phase: 'break', placement: 'behind_line', turn: 0, winner: null,
    rack_seed: 12345,
    message, bot_source: 'preview', groups: ['open', 'open'],
    legal_targets: ['1'], legal_targets_by_player: [['1'], ['1']],
    balls: [{ id: 'cue', x: 0.5, y: 0.3 }, { id: '1', x: 0.4, y: 0.8 }],
    pockets: {}, history: [],
  });
  runInContext(gameSource, context);
  const reset = element('reset').onclick();
  pending.get('/api/reset').resolve({ ok: true, json: async () => gameState('New game started.') });
  await reset;
  assert.equal(element('youName').textContent, 'YOU');
  assert.equal(element('youGroup').textContent, 'Open');
  assert.equal(runInContext('state.message', context), 'New game started.');
  assert.equal(element('reset').textContent, 'New game');

  pending.get('/api/state').resolve({ ok: true, json: async () => gameState('Old game.') });
  await new Promise(setImmediate);
  assert.equal(runInContext('state.message', context), 'New game started.');
});

test('regular shots need an explicit ball and pocket call, and highlight that pocket', async () => {
  const elements = new Map();
  const context2d = new Proxy({}, { get: () => () => {} });
  const makeElement = () => {
    const classes = new Set();
    return {
    textContent: '', value: '', options: [], style: {}, checked: false,
    classList: {
      toggle(name, force) { if (force) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); },
    }, addEventListener: () => {},
    replaceChildren(...children) { this.options = children; },
    };
  };
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };
  const canvas = {
    ...makeElement(), clientWidth: 500, clientHeight: 1000, width: 0, height: 0,
    getContext: () => context2d,
  };
  const requests = [];
  const context = createContext({
    document: { getElementById: (id) => id === 'table' ? canvas : element(id) },
    window: { devicePixelRatio: 1, addEventListener: () => {} },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch: (url, options) => {
      requests.push({ url, options });
      return url === '/api/shot' ?
        Promise.resolve({ ok: true, json: async () => context.testState }) :
        new Promise(() => {});
    },
    requestAnimationFrame: () => {},
  });
  runInContext(gameSource, context);
  context.testState = {
    width: 0.9906, length: 1.9812, radius: 0.028575,
    phase: 'regular', placement: 'none', turn: 0, winner: null,
    message: 'Your turn.', bot_source: 'preview', groups: ['solids', 'stripes'],
    legal_targets: ['1'], legal_targets_by_player: [['1'], ['9']],
    balls: [{ id: 'cue', x: 0.5, y: 0.3 }, { id: '1', x: 0.4, y: 0.8 }],
    pockets: { lc: [0, 0.99] }, history: [],
  };
  runInContext('state = testState; update()', context);
  assert.equal(element('callBall').value, '');
  assert.equal(element('callPocket').value, '');
  assert.equal(element('callPocket').options[1].label, 'left side');

  runInContext('shoot()', context);
  assert.match(element('error').textContent, /Choose both a ball and a pocket/);
  assert.equal(requests.filter(({ url }) => url === '/api/shot').length, 0);
  element('callBall').value = '1';
  element('callPocket').value = 'lc';
  runInContext('draw()', context);
  assert.equal(element('pocket-lc').classList.contains('called'), true);
  element('callPocket').value = '';
  runInContext('draw()', context);
  assert.equal(element('pocket-lc').classList.contains('called'), false);

  element('callPocket').value = 'lc';
  runInContext('shoot()', context);
  const shots = requests.filter(({ url }) => url === '/api/shot');
  assert.equal(shots.length, 1);
  assert.equal(JSON.parse(shots[0].options.body).call_ball, '1');
  assert.equal(JSON.parse(shots[0].options.body).call_pocket, 'lc');
  await new Promise(setImmediate);
  assert.equal(element('callBall').value, '');
  assert.equal(element('callPocket').value, '');
});

test('shot history distinguishes a wrong-pocket turn pass from a foul', () => {
  const context = createContext({
    document: { getElementById: () => ({ getContext: () => ({}) }) },
    window: { addEventListener: () => {} },
  });
  // Evaluate just the pure formatter; browser event registration is unrelated.
  const start = gameSource.indexOf('const POCKET_LABELS =');
  const end = gameSource.indexOf('function updateHistory()');
  const formatters = gameSource.slice(start, gameSource.indexOf('function view()')) +
    gameSource.slice(gameSource.indexOf('function groupLabel('), end);
  assert.ok(start > 0 && end > start);
  runInContext(formatters, context);
  context.wrongPocket = {
    first_hit: '1', legal_targets_before: ['1'], pocketed: ['1'],
    winner_after: null, foul: false, player: 0, turn_after: 1,
    action: { call_ball: '1', call_pocket: 'rc' }, pocket_events: [['1', 'lc']],
  };
  const pass = runInContext('describeOutcome(wrongPocket)', context);
  assert.match(pass, /entered the left side, not the called pocket; turn passes/);
  assert.doesNotMatch(pass, /foul/);
  context.foul = {
    ...context.wrongPocket, pocketed: [], foul: true,
    foul_reasons: ['hit a stripe first', 'no rail after contact'],
    turn_reason: 'Foul; opponent has ball in hand.',
  };
  const foul = runInContext('describeOutcome(foul)', context);
  assert.match(foul, /foul reason: hit a stripe first; no rail after contact/);
  assert.match(foul, /Foul; opponent has ball in hand/);
  context.calledPot = { ...context.wrongPocket, turn_after: 0,
    action: { call_ball: '1', call_pocket: 'lc' },
    turn_reason: 'Called pot; you shoot again.' };
  const calledPot = runInContext('describeOutcome(calledPot)', context);
  assert.equal((calledPot.match(/shoot again/g) || []).length, 1);
});

function playbackHarness() {
  const elements = new Map();
  const timers = new Map();
  let clock = 0;
  let nextTimer = 1;
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, {
      textContent: '', value: '', options: [], style: {}, checked: false,
      classList: { toggle: () => {} }, addEventListener: () => {},
      replaceChildren(...children) { this.options = children; },
      append(...children) { this.options.push(...children); },
      setAttribute: () => {},
    });
    return elements.get(id);
  };
  const canvas = {
    ...element('table'), clientWidth: 500, clientHeight: 1000,
    getContext: () => new Proxy({}, { get: () => () => {} }),
  };
  const context = createContext({
    document: {
      getElementById: (id) => id === 'table' ? canvas : element(id),
      createElement: () => testNode(),
      createTextNode: (value) => ({ textContent: value }),
    },
    window: { devicePixelRatio: 1, addEventListener: () => {} },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch: () => new Promise(() => {}),
    performance: { now: () => clock },
    // Deliberately never invoke rAF: hidden tabs and stalled renderers behave this way.
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    setInterval: (callback) => {
      const id = nextTimer++;
      timers.set(id, callback);
      return id;
    },
    clearInterval: (id) => timers.delete(id),
  });
  runInContext(gameSource, context);
  context.testState = {
    width: 0.9906, length: 1.9812, radius: 0.028575,
    phase: 'break', placement: 'none', turn: 0, winner: null,
    message: 'Your turn.', groups: ['open', 'open'],
    pockets: {}, legal_targets_by_player: [[], []], history: [],
    balls: [{ id: 'cue', x: 0.2, y: 0.3 }],
  };
  runInContext('state = testState', context);
  const run = (code) => runInContext(code, context);
  return {
    run, element, timers,
    advance(milliseconds) {
      clock += milliseconds;
      for (const callback of [...timers.values()]) callback();
    },
  };
}

test('long shots finish in nine seconds with continuous motion even when rAF is paused', async () => {
  const game = playbackHarness();
  game.element('playbackSpeed').value = '1';
  game.run('testAnimation = { duration: 26.6, player: 0, action: {}, frames: '
    + '[[0, [["cue", 0.2, 0.3]]], [13.3, [["cue", 0.5, 0.3]]], '
    + '[26.6, [["cue", 0.8, 0.3]]]] }');
  const done = game.run('animate(testAnimation, generation)');
  assert.equal(game.run('Boolean(playback)'), true);
  game.advance(4500);
  assert.ok(Math.abs(game.run('visualBalls[0].x') - 0.5) < 1e-9);
  assert.equal(game.run('Boolean(playback)'), true);
  game.advance(4500);
  await done;
  assert.equal(game.run('playback'), null);
  assert.equal(game.timers.size, 0);
});

test('invalid declared duration cannot hang playback, and Skip resolves without rAF', async () => {
  const game = playbackHarness();
  game.element('playbackSpeed').value = '1';
  game.run('testAnimation = { duration: Infinity, player: 0, action: {}, frames: '
    + '[[0, [["cue", 0.2, 0.3]]], [2, [["cue", 0.8, 0.3]]]] }');
  const done = game.run('animate(testAnimation, generation)');
  game.advance(2000);
  await done;
  assert.equal(game.run('playback'), null);
  const replay = game.run('animate(testAnimation, generation)');
  game.element('skip').onclick();
  await replay;
  assert.equal(game.run('playback'), null);
  assert.equal(game.timers.size, 0);
  game.run('testAnimation.frames[1][0] = Infinity');
  await game.run('animate(testAnimation, generation)');
  assert.equal(game.run('playback'), null);
});
