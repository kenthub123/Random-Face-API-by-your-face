const DATA = {
  neutral: {
    name: 'Neutral',
    desc: 'Relaxed, resting face. No strong muscle activation.',
    color: '#90a4ae',
    photo: 'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=400&h=300&fit=crop&crop=face'
  },
  smile: {
    name: 'Smile / Happy',
    desc: 'Mouth corners raised, cheeks lifted. A genuine joyful expression.',
    color: '#4caf50',
    photo: 'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=400&h=300&fit=crop&crop=face'
  },
  frown: {
    name: 'Frown / Sad',
    desc: 'Mouth corners pulled down, brow slightly furrowed.',
    color: '#ef5350',
    photo: 'https://images.unsplash.com/photo-1542909168-82c3e7fdca5c?w=400&h=300&fit=crop&crop=face'
  },
  surprised: {
    name: 'Surprised',
    desc: 'Eyebrows raised high, eyes wide open, mouth may open.',
    color: '#ffca28',
    photo: 'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=400&h=300&fit=crop&crop=face'
  }
};

// ── State ──────────────────────────────────────────────────
let running = false;
let stream = null;
let pinnedExpr = null;
let currentExpr = 'neutral';
let lastShown = null;
let smooth = { smile: 0, frown: 0, surprised: 0, neutral: 1 };
const ALPHA = 0.18;  // EMA smoothing

const video  = document.getElementById('video');
const canvas = document.getElementById('face-canvas');
const ctx    = canvas.getContext('2d');

// ── Button ─────────────────────────────────────────────────
document.getElementById('start-btn').addEventListener('click', () => {
  running ? stop() : start();
});

async function start() {
  setStatus('Requesting camera…', 'yellow');
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
    });
    video.srcObject = stream;
    await new Promise(r => { video.onloadedmetadata = r; });
    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;

    document.getElementById('no-cam').style.display = 'none';
    running = true;
    document.getElementById('start-btn').textContent = '■ Stop';
    setStatus('Loading face model…', 'yellow');
    initMesh();
  } catch(e) {
    setStatus('Camera denied — check browser permissions', 'red');
    console.error(e);
  }
}

function stop() {
  running = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById('no-cam').style.display = 'flex';
  document.getElementById('start-btn').textContent = '▶ Start Camera';
  document.getElementById('expr-tag').textContent = 'Waiting…';
  setStatus('Stopped', '');
}

function setStatus(txt, cls) {
  document.getElementById('status-text').textContent = txt;
  const d = document.getElementById('status-dot');
  d.className = cls || '';
}

// ── MediaPipe Face Mesh ────────────────────────────────────
function initMesh() {
  const mesh = new FaceMesh({
    locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${f}`
  });
  mesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
  mesh.onResults(onResults);

  const cam = new Camera(video, {
    onFrame: async () => { if (running) await mesh.send({ image: video }); },
    width: 640, height: 480
  });

  cam.start()
    .then(() => setStatus('Scanning for face…', 'green'))
    .catch(e => { setStatus('Model failed to load', 'red'); console.error(e); });
}

// ── Results ────────────────────────────────────────────────
function onResults(res) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!res.multiFaceLandmarks || !res.multiFaceLandmarks.length) {
    setStatus('No face detected — look at the camera', 'yellow');
    document.getElementById('expr-tag').textContent = 'No face found';
    // decay smoothed scores
    for (const k in smooth) smooth[k] = smooth[k] * 0.92 + (k === 'neutral' ? 0.08 : 0);
    renderBars(null);
    return;
  }

  const lm = res.multiFaceLandmarks[0];
  drawMesh(lm);
  const scores = calcScores(lm);

  // EMA smooth
  for (const k in smooth) smooth[k] += ALPHA * (scores[k] - smooth[k]);

  const best = pinnedExpr || topKey(smooth);
  currentExpr = best;
  renderBars(best);
  renderGuide(best);

  const conf = Math.round(smooth[best] * 100);
  setStatus(`${DATA[best].name} detected — ${conf}% confidence`, 'green');
  document.getElementById('expr-tag').textContent = `${DATA[best].name} · ${conf}%`;
}

// ── Geometry helpers ───────────────────────────────────────
function pt(lm, i) {
  return { x: lm[i].x * canvas.width, y: lm[i].y * canvas.height };
}
function d(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }
function cl(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function topKey(obj) { return Object.keys(obj).reduce((a,b) => obj[a] >= obj[b] ? a : b); }

// ── Score expressions from landmarks ──────────────────────
function calcScores(lm) {
  const W = canvas.width, H = canvas.height;

  // Normalize by face height (chin to forehead)
  const faceH = d(pt(lm,10), pt(lm,152)) || 1;

  // Mouth width (corners 61 → 291) and mouth open (top 13 → bottom 14)
  const mouthW  = d(pt(lm,61), pt(lm,291)) / faceH;
  const mouthOp = d(pt(lm,13), pt(lm,14))  / faceH;

  // Corner lift: are mouth corners above or below the midpoint of the lips?
  const midLipY  = (pt(lm,0).y  + pt(lm,17).y) / 2;
  const cornerY  = (pt(lm,61).y + pt(lm,291).y) / 2;
  const lift     = (midLipY - cornerY) / faceH;   // positive = corners are higher = smile

  // Brow raise (brow landmark vs eye landmark)
  const leftBE  = d(pt(lm,66),  pt(lm,159))  / faceH;
  const rightBE = d(pt(lm,296), pt(lm,386))  / faceH;
  const browUp  = (leftBE + rightBE) / 2;

  // Eye openness
  const leftEO  = d(pt(lm,159), pt(lm,145)) / faceH;
  const rightEO = d(pt(lm,386), pt(lm,374)) / faceH;
  const eyeOp   = (leftEO + rightEO) / 2;

  // ── Smile: wide + corners lifted
  let smile = cl((mouthW - 0.27) * 7, 0, 1) * 0.55
            + cl(lift * 14,          0, 1) * 0.45;
  smile = cl(smile, 0, 1);

  // ── Frown: corners drooping
  let frown = cl((-lift - 0.005) * 16, 0, 1);
  frown = cl(frown, 0, 1);

  // ── Surprised: open mouth + raised brows + wide eyes
  let surprised = cl((mouthOp - 0.03) * 20, 0, 1) * 0.4
                + cl((browUp  - 0.08) * 12, 0, 1) * 0.35
                + cl((eyeOp   - 0.02) * 18, 0, 1) * 0.25;
  surprised = cl(surprised, 0, 1);

  // ── Neutral: residual
  let neutral = cl(1 - Math.max(smile, frown, surprised), 0, 1);

  // Normalize
  const total = smile + frown + surprised + neutral || 1;
  return {
    smile:     smile     / total,
    frown:     frown     / total,
    surprised: surprised / total,
    neutral:   neutral   / total
  };
}

// ── Draw mesh ──────────────────────────────────────────────
const SEGS = [
  // jaw
  [0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,10],
  [10,11],[11,12],[12,13],[13,14],[14,15],[15,16],
  // left eye
  [33,7],[7,163],[163,144],[144,145],[145,153],[153,154],[154,155],[155,133],
  [33,246],[246,161],[161,160],[160,159],[159,158],[158,157],[157,173],[173,133],
  // right eye
  [263,249],[249,390],[390,373],[373,374],[374,380],[380,381],[381,382],[382,362],
  [263,466],[466,388],[388,387],[387,386],[386,385],[385,384],[384,398],[398,362],
  // left brow
  [70,63],[63,105],[105,66],[66,107],[107,55],[55,65],[65,52],[52,53],[53,46],
  // right brow
  [300,293],[293,334],[334,296],[296,336],[336,285],[285,295],[295,282],[282,283],[283,276],
  // nose
  [168,6],[6,197],[197,195],[195,5],[4,1],[1,19],[19,94],[94,2],
  [98,97],[97,2],[2,326],[326,327],[327,294],
  // lips outer
  [61,146],[146,91],[91,181],[181,84],[84,17],[17,314],[314,405],[405,321],[321,375],[375,291],
  [61,185],[185,40],[40,39],[39,37],[37,0],[0,267],[267,269],[269,270],[270,409],[409,291],
  // lips inner
  [78,95],[95,88],[88,178],[178,87],[87,14],[14,317],[317,402],[402,318],[318,324],[324,308],
  [78,191],[191,80],[80,81],[81,82],[82,13],[13,312],[312,311],[311,310],[310,415],[415,308],
  // face oval
  [10,338],[338,297],[297,332],[332,284],[284,251],[251,389],[389,356],[356,454],
  [454,323],[323,361],[361,288],[288,397],[397,365],[365,379],[379,378],[378,400],
  [400,377],[377,152],[152,148],[148,176],[176,149],[149,150],[150,136],[136,172],
  [172,58],[58,132],[132,93],[93,234],[234,127],[127,162],[162,21],[21,54],
  [54,103],[103,67],[67,109],[109,10],
];

function drawMesh(lm) {
  const color = DATA[currentExpr].color;
  const W = canvas.width, H = canvas.height;

  ctx.strokeStyle = color;
  ctx.lineWidth = 0.9;
  ctx.globalAlpha = 0.5;

  for (const [a, b] of SEGS) {
    if (!lm[a] || !lm[b]) continue;
    ctx.beginPath();
    ctx.moveTo(lm[a].x * W, lm[a].y * H);
    ctx.lineTo(lm[b].x * W, lm[b].y * H);
    ctx.stroke();
  }

  // highlight key points
  const key = [33,133,159,145,362,263,386,374,61,291,0,17,107,336,4,168];
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.95;
  ctx.shadowColor = color;
  ctx.shadowBlur = 5;
  for (const i of key) {
    if (!lm[i]) continue;
    ctx.beginPath();
    ctx.arc(lm[i].x * W, lm[i].y * H, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.shadowBlur = 0;
  ctx.globalAlpha = 1;
}

// ── Render UI ──────────────────────────────────────────────
function renderBars(best) {
  ['smile','frown','surprised','neutral'].forEach(k => {
    const pct = Math.round(smooth[k] * 100);
    document.getElementById('fill-' + k).style.width = pct + '%';
    document.getElementById('pct-' + k).textContent  = pct + '%';
    const bar = document.getElementById('bar-' + k);
    bar.classList.toggle('lit', k === best);
  });
}

function renderGuide(expr) {
  if (expr === lastShown) return;
  lastShown = expr;

  const d = DATA[expr];
  document.getElementById('ref-card').style.borderColor = d.color;
  document.getElementById('ref-photo').src = d.photo;
  document.getElementById('ref-name').textContent  = d.name;
  document.getElementById('ref-name').style.color  = d.color;
  document.getElementById('ref-desc').textContent  = d.desc;

  ['smile','frown','surprised','neutral'].forEach(k => {
    document.getElementById('gal-' + k).classList.toggle('sel', k === expr);
  });
}

// ── Manual pin ─────────────────────────────────────────────
function pin(expr) {
  pinnedExpr = (pinnedExpr === expr) ? null : expr;
  if (pinnedExpr) renderGuide(pinnedExpr);
}