// The canvas game updates this static DOM directly.
export const gameMarkup = `
<main class="shell">
  <header class="topbar">
    <h1 class="brand">8 Ball Against an LLM</h1>
    <div class="top-actions"><button class="icon-button" id="helpOpen" type="button" aria-label="How to play" title="How to play">?</button><button class="new-button" id="reset" type="button">New game</button></div>
  </header>
  <section class="hud" aria-label="Game status">
    <div class="scoreboard">
      <div class="player-card" id="youCard"><strong id="youName">YOU</strong><span id="youGroup">Open</span></div>
      <div class="player-card" id="botCard"><strong id="botName">BOT</strong><span id="botGroup">Open</span></div>
    </div>
    <p id="announcement" class="sr-only" aria-live="polite"></p>
  </section>
  <div class="table-stage">
    <div class="table-wrap"><canvas class="table-surface" id="tableSurface" aria-hidden="true"></canvas><div class="table"><canvas id="table" aria-label="Pool table; drag to aim and pull back for power"></canvas></div><canvas class="ball-layer" id="ballLayer" aria-hidden="true"></canvas>
      <span class="pocket pocket-lt" id="pocket-lt" aria-hidden="true"></span><span class="pocket pocket-lc" id="pocket-lc" aria-hidden="true"></span><span class="pocket pocket-lb" id="pocket-lb" aria-hidden="true"></span>
      <span class="pocket pocket-rt" id="pocket-rt" aria-hidden="true"></span><span class="pocket pocket-rc" id="pocket-rc" aria-hidden="true"></span><span class="pocket pocket-rb" id="pocket-rb" aria-hidden="true"></span>
    </div>
  </div>
  <section class="recent-calls" id="recentCalls" aria-label="Move history"><h2>Moves</h2><p class="moves-empty" id="movesEmpty">No moves yet</p><ol id="recentCallList" hidden></ol></section>
  <section class="panel" aria-label="Shot controls">
    <section class="bot-shot-status" id="botShotStatus" aria-live="polite" hidden><h2 id="botShotTitle"></h2><div class="bot-shot-grid" id="botShotGrid"></div></section>
    <div class="shot-controls" id="shotControls">
      <button class="call-toggle" id="callToggle" type="button" aria-controls="callMenu" aria-expanded="false">Call shot</button>
      <div class="call-menu" id="callMenu">
        <div class="safety-field" id="safetyField"><label for="safety"><input id="safety" type="checkbox"> Play a safety</label></div>
        <div id="callFields"><span class="call-label">CALL YOUR SHOT</span><div class="grid"><div class="field"><label for="callBall">Ball</label><select id="callBall" aria-label="Called ball"></select></div><div class="field"><label for="callPocket">Pocket</label><select id="callPocket" aria-label="Called pocket"></select></div></div></div>
      </div>
      <button class="shoot-button" id="shoot" type="button">Shoot</button>
    </div>
    <div class="secondary-tools" id="secondaryTools"><button class="text-button" id="replay" type="button" disabled>Replay shot</button><button class="text-button" id="skip" type="button" hidden>Skip animation</button><button class="text-button" id="bot" type="button" hidden>Retry bot turn</button></div>
    <p class="error" id="error" role="alert"></p>
    <details class="options" id="options"><summary>Spin and precise controls</summary>
      <div class="aim-readout" id="aimReadout"><span>Aim <strong id="angleValue">90.0°</strong></span><span class="divider">·</span><span>Power <strong id="powerValue">75%</strong></span></div>
      <div class="grid"><div class="field"><label for="angleFine">Aim (degrees)</label><input id="angleFine" type="number" min="0" max="359.999" step="any" value="90"></div><div class="field"><label for="powerFine">Power (0–1)</label><input id="powerFine" type="number" min="0" max="1" step="any" value="0.75"></div></div>
      <div class="field"><label for="elevation">Cue elevation <span class="value" id="elevationValue">0°</span></label><input id="elevation" type="range" min="0" max="89" step="1" value="0"></div>
      <div class="field"><label>Strike point</label><div class="spin-row"><div class="spin" id="spin" aria-label="Cue ball strike point"><div class="dot" id="spinDot"></div></div><div class="muted" id="spinValue">Side 0.00<br>Top 0.00</div></div></div>
      <div class="field"><label for="playbackSpeed">Animation speed</label><select id="playbackSpeed"><option value="1">Real time</option><option value="1.5">1.5×</option><option value="2">2×</option><option value="4">4×</option></select></div>
    </details>
  </section>
</main>
<dialog class="help-dialog" id="helpDialog" aria-labelledby="helpTitle">
  <div class="help-head"><h2 id="helpTitle">How to play</h2><button class="help-close" id="helpClose" type="button" aria-label="Close guide">×</button></div>
  <div class="help-body">
    <section><h3>Aim and shoot</h3><p>Drag on the table to aim. The cue ball travels opposite your pull. Pull farther for more power, then press Shoot. The dots show where the cue ball is headed until its first contact.</p></section>
    <section><h3>Take your turn</h3><p>On the break, pocket any ball to shoot again. After the break, choose a ball and a pocket before shooting. You keep your turn only when that exact ball goes into that pocket without a foul. A different pot simply passes the turn.</p></section>
    <section><h3>Solids and stripes</h3><p>The first legal called pot assigns groups. Solids are 1–7 and stripes are 9–15. Clear your group before aiming for the 8. The outlined balls on the table are the current player's legal targets.</p></section>
    <section><h3>Ball in hand and spin</h3><p>After your opponent fouls, drag the cue ball to a valid spot before shooting. Use “Spin and precise controls” for side spin, draw or follow, cue elevation, and exact aim or power. A safety ends your turn even if you pocket a ball.</p></section>
    <section><h3>Fouls and the 8</h3><ul><li>Pocketing the cue ball is a scratch.</li><li>After the break, you must hit a legal ball first. After contact, pocket an object ball or send a ball to a rail.</li><li>On a dry break, at least four different object balls must reach rails.</li><li>A foul gives the opponent ball in hand. Pocketing the 8 too early, in the wrong pocket, or on a foul loses the game.</li></ul><p class="help-note">This game uses house rules: an 8 on the break wins unless the shot is a foul, and a break foul gives ball in hand anywhere.</p></section>
    <details class="shot-history"><summary>Shot log</summary><div class="shot-history-content" id="shotHistory">No shots yet.</div></details>
  </div>
</dialog>
<dialog class="access-dialog" id="accessDialog" aria-labelledby="accessTitle">
  <form id="accessForm" method="dialog">
    <h2 id="accessTitle">Enter access code</h2>
    <p>This game needs an access code.</p>
    <label for="accessCode">Access code</label>
    <input id="accessCode" type="password" autocomplete="off" required>
    <p class="access-error" id="accessError" role="alert"></p>
    <div class="access-actions"><button class="text-button" id="accessCancel" type="button">Cancel</button><button class="new-button" type="submit">Continue</button></div>
  </form>
</dialog>
`;
