// DCGFormer project page: interactive 3-D layer viewer (three.js r160, loaded only when the viewer approaches the viewport).
// Data: assets/data/viewer_meta.json + viewer_surfaces.u16 (uint16, methods x S surfaces x B-scans x A-scans, row*4, 65535 = A-scan not drawn).
// LOUVRE test volume V76, 12 surfaces / 11 layers; surface count, depth scale, B-scan spacing and explode step come from the meta file.
const root = document.getElementById('viewer');
const reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
function fail(err) {
  console.warn('3-D viewer:', err);
  root.classList.add('failed');
  const msg = root.querySelector('.viewer-msg');
  if (msg) { msg.textContent = 'The 3-D viewer could not start (' + (err && err.message ? err.message : 'WebGL unavailable') + '). The videos under Qualitative results show the same volume.'; msg.hidden = false; }
}
if (root) {
  let started = false;
  const start = () => { if (started) return; started = true; init().catch(fail); };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); start(); } }, { rootMargin: '700px 0px' });
    io.observe(root);
  } else start();
}

async function init() {
  const [THREE, { OrbitControls }] = await Promise.all([import('three'), import('three/addons/controls/OrbitControls.js')]);
  const canvasWrap = root.querySelector('.viewer-canvas');
  const [meta, buf] = await Promise.all([
    fetch('assets/data/viewer_meta.json').then(r => { if (!r.ok) throw new Error('meta ' + r.status); return r.json(); }),
    fetch('assets/data/viewer_surfaces.u16').then(r => { if (!r.ok) throw new Error('surfaces ' + r.status); return r.arrayBuffer(); })
  ]);
  const raw = new Uint16Array(buf);
  const [D, H, W] = meta.shape, S = meta.surfaces.length, L = S - 1, M = meta.methods.length;
  const DISP = Object.assign({ sy: 1.55, dz: 17, explode: 18 }, meta.display || {});
  const N = D * W;
  const idx = (m, s, d, w) => ((m * S + s) * D + d) * W + w;
  const um = meta.um_per_row;

  // valid A-scans (same for every method: the reference annotation)
  const valid = new Uint8Array(N);
  for (let d = 0; d < D; d++) for (let w = 0; w < W; w++) valid[d * W + w] = raw[idx(0, 0, d, w)] !== 65535 ? 1 : 0;
  const edges = [];
  for (let d = 0; d < D; d++) {
    let a = -1, b = -1;
    for (let w = 0; w < W; w++) if (valid[d * W + w]) { if (a < 0) a = w; b = w; }
    edges.push([a, b]);
  }
  const surf = m => { // Float32 rows (S*N)
    const out = new Float32Array(S * N);
    for (let s = 0; s < S; s++) for (let i = 0; i < N; i++) { const v = raw[(m * S + s) * N + i]; out[s * N + i] = v === 65535 ? 0 : v / 4; }
    return out;
  };
  const SURF = []; for (let m = 0; m < M; m++) SURF.push(surf(m));
  const REF = SURF[0];

  // display mapping
  let rmin = 1e9, rmax = -1e9;
  for (let i = 0; i < N; i++) if (valid[i]) { rmin = Math.min(rmin, REF[i]); rmax = Math.max(rmax, REF[(S - 1) * N + i]); }
  const ROWC = (rmin + rmax) / 2, SX = 1.0, SY = DISP.sy, DZ = DISP.dz;
  const RAD = Math.hypot(W * SX / 2, (rmax - rmin) * SY / 2 + 12, (D - 1) * DZ / 2);   // bounding sphere of the drawn volume
  const X = w => (w - (W - 1) / 2) * SX, Y = r => (ROWC - r) * SY, Z = d => (d - (D - 1) / 2) * DZ;

  // renderer / scene
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.localClippingEnabled = true;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  canvasWrap.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 1, 5000);
  const HOME = new THREE.Vector3(300, 235, 510);                        // desktop framing (direction and minimum distance)
  const HOME_DIR = HOME.clone().normalize(), HOME_DIST = HOME.length();
  camera.position.copy(HOME);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.autoRotate = !reduceMotion; controls.autoRotateSpeed = 0.9;
  controls.minDistance = 160; controls.maxDistance = 1200; controls.target.set(0, 0, 0);
  scene.add(new THREE.HemisphereLight(0xeef2ff, 0x5a6280, 1.35));
  const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(200, 400, 300); scene.add(key);
  const rim = new THREE.DirectionalLight(0xffb27a, 0.8); rim.position.set(-300, 120, -260); scene.add(rim);

  const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e6);
  const pal = meta.palette.map(c => new THREE.Color(c));

  // ---------- slabs: one per layer k, between surface k (top) and k+1 (bottom)
  const slabs = [];
  for (let k = 0; k < L; k++) {
    const nTop = N, nBot = N, nWall = 2 * W, nSide = 2 * D;
    const nv = nTop + nBot + 2 * nWall + 2 * nSide;
    const pos = new Float32Array(nv * 3), col = new Float32Array(nv * 3);
    const index = [];
    const quad = (a, b, c, e) => { index.push(a, b, c, b, e, c); };
    const oTop = 0, oBot = N, oF = 2 * N, oB = 2 * N + nWall, oL = 2 * N + 2 * nWall, oR = oL + nSide;
    for (let d = 0; d < D - 1; d++) for (let w = 0; w < W - 1; w++) {
      const i = d * W + w;
      if (valid[i] && valid[i + 1] && valid[i + W] && valid[i + W + 1]) {
        quad(oTop + i, oTop + i + 1, oTop + i + W, oTop + i + W + 1);
        quad(oBot + i + 1, oBot + i, oBot + i + W + 1, oBot + i + W);
      }
    }
    for (const [o, d] of [[oF, D - 1], [oB, 0]]) for (let w = 0; w < W - 1; w++) {
      if (valid[d * W + w] && valid[d * W + w + 1]) quad(o + 2 * w, o + 2 * w + 2, o + 2 * w + 1, o + 2 * w + 3);
    }
    for (const o of [oL, oR]) for (let d = 0; d < D - 1; d++) quad(o + 2 * d, o + 2 * d + 2, o + 2 * d + 1, o + 2 * d + 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setIndex(index);
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.5, metalness: 0.04, side: THREE.DoubleSide, clippingPlanes: [clipPlane] });
    const mesh = new THREE.Mesh(g, mat);
    scene.add(mesh);
    slabs.push({ g, pos, col, oTop, oBot, oF, oB, oL, oR });
  }

  // ---------- slice: B-scan image + surface lines
  const tex = await new THREE.TextureLoader().loadAsync('assets/data/viewer_bscans.jpg');
  tex.colorSpace = THREE.SRGBColorSpace; tex.generateMipmaps = false; tex.minFilter = THREE.LinearFilter;
  const ra = Math.max(0, Math.floor(rmin - 22)), rb = Math.min(H, Math.ceil(rmax + 22));
  tex.repeat.set(1, (rb - ra) / (H * D));
  const sliceMat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.97 });
  const slicePlane = new THREE.Mesh(new THREE.PlaneGeometry(W * SX, (rb - ra) * SY), sliceMat);
  slicePlane.position.set(X((W - 1) / 2), (Y(ra) + Y(rb)) / 2, 0);
  slicePlane.visible = false; scene.add(slicePlane);
  const lineGroup = new THREE.Group(); lineGroup.visible = false; scene.add(lineGroup);
  const lines = [];
  for (let s = 0; s < S; s++) for (const isRef of [true, false]) {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * W * 3), 3));
    const m = new THREE.LineBasicMaterial({ color: isRef ? 0xffffff : pal[Math.min(s, L - 1)].clone().offsetHSL(0, 0.25, 0.08), transparent: true, opacity: isRef ? 0.55 : 1 });
    const ln = new THREE.LineSegments(g, m); lineGroup.add(ln); lines.push({ s, isRef, ln, g });
  }

  // ---------- state
  const state = { m: 1, err: false, explode: 0, explodeT: 0, slice: false, d: Math.floor(D / 2) };
  const cur = new Float32Array(SURF[1]);
  let target = SURF[1];

  const ERR_STOPS = [[0, '#3557e0'], [5, '#22c7e8'], [10, '#a6e35a'], [15, '#ffa53d'], [20, '#ff3b5c']].map(([v, c]) => [v, new THREE.Color(c)]);
  const errColor = (e, out) => {
    for (let i = 1; i < ERR_STOPS.length; i++) {
      if (e <= ERR_STOPS[i][0] || i === ERR_STOPS.length - 1) {
        const [v0, c0] = ERR_STOPS[i - 1], [v1, c1] = ERR_STOPS[i];
        const t = Math.min(1, Math.max(0, (e - v0) / (v1 - v0)));
        out.copy(c0).lerp(c1, t); return out;
      }
    }
    return out;
  };
  const tmp = new THREE.Color(), cA = new THREE.Color(), cB = new THREE.Color();

  let dirty = true;   // render only when something changed (camera, morph, explode, cut, colours, size)
  function rebuild() {
    dirty = true;
    const ex = state.explode;
    for (let k = 0; k < L; k++) {
      const sl = slabs[k], p = sl.pos, c = sl.col, off = ((L - 1) / 2 - k) * DISP.explode * ex;
      const base = pal[k];
      const set = (vi, x, y, z, color) => { p[3 * vi] = x; p[3 * vi + 1] = y + off; p[3 * vi + 2] = z; c[3 * vi] = color.r; c[3 * vi + 1] = color.g; c[3 * vi + 2] = color.b; };
      for (let d = 0; d < D; d++) for (let w = 0; w < W; w++) {
        const i = d * W + w, ht = cur[k * N + i], hb = cur[(k + 1) * N + i];
        let ct = base, cb = tmp.copy(base).multiplyScalar(0.72);
        if (state.err) {
          ct = errColor(Math.abs(ht - REF[k * N + i]) * um[d], cA);
          cb = errColor(Math.abs(hb - REF[(k + 1) * N + i]) * um[d], cB).multiplyScalar(0.8);
        }
        set(sl.oTop + i, X(w), Y(ht), Z(d), ct);
        set(sl.oBot + i, X(w), Y(hb), Z(d), cb);
      }
      const wallC = state.err ? tmp.setRGB(0.33, 0.36, 0.47) : tmp.copy(base).multiplyScalar(0.9);
      for (const [o, d] of [[sl.oF, D - 1], [sl.oB, 0]]) for (let w = 0; w < W; w++) {
        const i = d * W + w;
        set(o + 2 * w, X(w), Y(cur[k * N + i]), Z(d), wallC); set(o + 2 * w + 1, X(w), Y(cur[(k + 1) * N + i]), Z(d), wallC);
      }
      for (const [o, side] of [[sl.oL, 0], [sl.oR, 1]]) for (let d = 0; d < D; d++) {
        const w = edges[d][side], i = d * W + w;
        set(o + 2 * d, X(w + (side ? 0.5 : -0.5)), Y(cur[k * N + i]), Z(d), wallC); set(o + 2 * d + 1, X(w + (side ? 0.5 : -0.5)), Y(cur[(k + 1) * N + i]), Z(d), wallC);
      }
      sl.g.attributes.position.needsUpdate = true; sl.g.attributes.color.needsUpdate = true; sl.g.computeVertexNormals();
    }
    updateLines();
  }

  function updateLines() {
    dirty = true;
    const d = state.d, z = Z(d) + 0.6;
    for (const { s, isRef, g } of lines) {
      const src = isRef ? REF : cur, p = g.attributes.position.array; let n = 0;
      for (let w = edges[d][0]; w < edges[d][1]; w++) {
        if (!valid[d * W + w] || !valid[d * W + w + 1]) continue;   // A-scans without reference: gap in the line
        for (const ww of [w, w + 1]) { p[3 * n] = X(ww); p[3 * n + 1] = Y(src[s * N + d * W + ww]); p[3 * n + 2] = z; n++; }
      }
      g.setDrawRange(0, n); g.attributes.position.needsUpdate = true; g.computeBoundingSphere();
    }
    lines.forEach(l => { l.ln.visible = !(l.isRef && state.m === 0); });
    const total = H * D; // texture rows
    tex.offset.set(0, 1 - (d * H + rb) / total);
    slicePlane.position.z = Z(d) + 0.3;
    clipPlane.constant = state.slice ? Z(d) + 0.2 : 1e6;
  }

  // ---------- UI
  const hud = root.querySelector('.viewer-hud');
  const btns = [...root.querySelectorAll('[data-method]')];
  const fmt = (v, n = 2) => (v == null ? '–' : v.toFixed(n));
  function showHud() {
    const m = meta.methods[state.m];
    hud.innerHTML = m.name === 'Reference'
      ? `<b>Reference</b><span>manual annotation · ${meta.dataset} test volume ${meta.subject}</span>`
      : `<b class="${m.name === 'DCGFormer' ? 'ours' : ''}">${m.name}</b><span>Dice <em>${fmt(m.dice)} %</em> · thickness error <em>${fmt(m.thick_um)} µm</em> · order violations <em>${fmt(m.topo)} %</em></span>`;
  }
  btns.forEach(b => b.addEventListener('click', () => {
    state.m = meta.methods.findIndex(x => x.name === b.dataset.method);
    target = SURF[state.m]; btns.forEach(x => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); }); showHud();
  }));
  const errT = root.querySelector('#v-err'), rotT = root.querySelector('#v-rotate'), slT = root.querySelector('#v-slice');
  if (reduceMotion) rotT.checked = false;
  const exR = root.querySelector('#v-explode'), bR = root.querySelector('#v-bscan'), bLab = root.querySelector('#v-bscan-label');
  const legendLayers = root.querySelector('.legend-layers'), legendErr = root.querySelector('.legend-err');
  const paint = r => r.style.setProperty('--p', (100 * (r.value - r.min) / ((r.max - r.min) || 1)) + '%');   // orange fill of the slider track
  errT.addEventListener('change', () => { state.err = errT.checked; legendLayers.hidden = state.err; legendErr.hidden = !state.err; rebuild(); });
  rotT.addEventListener('change', () => { controls.autoRotate = rotT.checked; });
  exR.addEventListener('input', () => { paint(exR); state.explodeT = +exR.value; if (state.slice && state.explodeT > 0) { slT.checked = false; setSlice(false); } });
  function setSlice(on) {
    state.slice = on; slicePlane.visible = on; lineGroup.visible = on; bR.disabled = !on;
    if (on) { state.explodeT = 0; exR.value = 0; paint(exR); }
    updateLines();
  }
  slT.addEventListener('change', () => setSlice(slT.checked));
  bR.max = D; bR.value = state.d + 1; bLab.textContent = `${state.d + 1} / ${D}`; paint(bR); paint(exR);
  bR.addEventListener('input', () => { paint(bR); state.d = +bR.value - 1; bLab.textContent = `${state.d + 1} / ${D}`; updateLines(); });
  // camera fit: the volume's bounding sphere must fit the free part of the stage (below the info box on narrow stages)
  const hudEl = root.querySelector('.viewer-hud');
  let fit = { dist: HOME_DIST }, userMoved = false;
  function home() { camera.position.copy(HOME_DIR).multiplyScalar(fit.dist); controls.target.set(0, 0, 0); controls.update(); dirty = true; }
  root.querySelector('#v-reset').addEventListener('click', () => { userMoved = false; home(); });
  // pause auto-rotation while the user drags
  controls.addEventListener('start', () => { controls.autoRotate = false; userMoved = true; });
  controls.addEventListener('end', () => { setTimeout(() => { controls.autoRotate = rotT.checked; }, 1500); });

  function resize() {
    const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    // narrow stage: render the top h rows of a frame that is taller by the info box, so the target sits in the middle of the free part
    const off = (w < 640 && hudEl && hudEl.offsetHeight) ? hudEl.offsetHeight + 12 : 0;
    camera.aspect = w / (h + off);
    if (off) camera.setViewOffset(w, h + off, 0, 0, w, h); else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    const half = Math.min(Math.atan(t * (h - off) / (h + off)), Math.atan(t * w / (h + off)));
    fit = { dist: Math.max(HOME_DIST, 1.06 * RAD / Math.sin(half)) };
    controls.maxDistance = Math.max(1200, 1.6 * fit.dist);
    if (!userMoved) {   // keep the current (auto-rotated) direction, change only the distance
      const dir = camera.position.clone().sub(controls.target); if (dir.lengthSq() < 1e-6) dir.copy(HOME_DIR);
      camera.position.copy(controls.target).add(dir.setLength(fit.dist)); controls.update();
    }
    renderer.domElement.style.width = w + 'px'; renderer.domElement.style.height = h + 'px';
    dirty = true;
  }
  new ResizeObserver(resize).observe(canvasWrap); resize();

  let visible = true;
  new IntersectionObserver(es => { visible = es[0].isIntersecting; }, { threshold: 0.01 }).observe(canvasWrap);

  rebuild(); showHud();
  if (hudEl && 'ResizeObserver' in window) new ResizeObserver(resize).observe(hudEl);
  resize();
  root.classList.add('ready');
  function tick() {
    requestAnimationFrame(tick);
    if (!visible) return;
    let moving = false;
    for (let i = 0; i < cur.length; i++) {
      const dv = target[i] - cur[i];
      if (Math.abs(dv) > 0.02) { cur[i] += dv * 0.16; moving = true; } else cur[i] = target[i];
    }
    if (Math.abs(state.explode - state.explodeT) > 0.002) { state.explode += (state.explodeT - state.explode) * 0.15; moving = true; }
    else if (state.explode !== state.explodeT) { state.explode = state.explodeT; moving = true; }
    if (moving) rebuild();
    if (controls.update() || dirty) { renderer.render(scene, camera); dirty = false; }
  }
  tick();
}
