/* main.js — app glue: state, scene assembly, volumetric/particle/iso objects,
   build pipeline, UI wiring and the render loop. */
import * as THREE from 'three';
import { ELEMENTS, LETTERS, elByZ, spharm, Rhydro, Rslater, slaterZeff } from './physics.js';
import { buildCDF, sampleCDF } from './sampler.js';
import { VOLUME_VERT, VOLUME_FRAG, PARTICLE_VERT, PARTICLE_FRAG } from './shaders.js';
import { marchIso } from './marching.js';
import { createScene } from './scene.js';

/* ================= STATE ================= */
const state = {
  model: 'h', z: 1,
  orb: { n: 2, l: 1, m: 0 }, supOn: false, orb2: { n: 1, l: 0, m: 0 }, mix: 1, phi0: 0,
  dVol: true, dPts: true, dIso: false, autoRotate: true,
  bright: 1.7, absorb: 2.6, contrast: 0.55, isoLevel: 0.04, pCount: 30000,
  playing: true, speed: 0.25, t: 0, quality: 'auto', qLevel: 1
};
const HBAR = 1.519268; // rad per fs per eV  (1/hbar in rad/fs/eV)
const QL = { low: 64, med: 128, high: 160 };
const HUE_A = 0.55, HUE_B = 0.88; // cyan / magenta for superposition components

/* ================= SCENE ================= */
const stage = document.getElementById('stage');
const { renderer, scene, camera, controls, nucleus } = createScene(stage);
if (!renderer.capabilities.isWebGL2)
  document.getElementById('status').innerHTML = '<span class="busy">WebGL2 required for 3D-texture volumes \u2014 please use a current browser.</span>';

/* ============ VOLUMETRIC RAYMARCHER ============ */
const volMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: {
    uTex: { value: null }, uInvVP: { value: new THREE.Matrix4() }, uInvModel: { value: new THREE.Matrix4() },
    uSuper: { value: 0 }, uPhase: { value: 0 }, uCos: { value: 1 }, uSin: { value: 0 },
    uA1: { value: 1 }, uA2: { value: 0 }, uM1: { value: 1 }, uM2: { value: 1 }, uC: { value: 1 }, uRhoMax: { value: 1 },
    uContrast: { value: state.contrast }, uExposure: { value: state.bright }, uAbsorb: { value: state.absorb },
    uHueA: { value: HUE_A }, uHueB: { value: HUE_B }
  },
  vertexShader: VOLUME_VERT,
  fragmentShader: VOLUME_FRAG
});
const volMesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), volMat);
volMesh.frustumCulled = false; volMesh.renderOrder = 2; scene.add(volMesh);

/* ================= PARTICLES ================= */
const PMAX = 60000;
const pGeo = new THREE.BufferGeometry();
const pPos = new Float32Array(PMAX * 3), pPh = new Float32Array(PMAX), pDom = new Float32Array(PMAX), pSeed = new Float32Array(PMAX);
pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3).setUsage(THREE.DynamicDrawUsage));
pGeo.setAttribute('aPhase', new THREE.BufferAttribute(pPh, 1).setUsage(THREE.DynamicDrawUsage));
pGeo.setAttribute('aDom', new THREE.BufferAttribute(pDom, 1).setUsage(THREE.DynamicDrawUsage));
pGeo.setAttribute('aSeed', new THREE.BufferAttribute(pSeed, 1));
const pMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { uSuper: { value: 0 }, uPhase: { value: 0 }, uTime: { value: 0 }, uHueA: { value: HUE_A }, uHueB: { value: HUE_B }, uAlpha: { value: 0.5 } },
  vertexShader: PARTICLE_VERT,
  fragmentShader: PARTICLE_FRAG
});
const points = new THREE.Points(pGeo, pMat);
points.frustumCulled = false; points.renderOrder = 3; scene.add(points);

/* ================= ISOSURFACE ================= */
const isoGeo = new THREE.BufferGeometry();
const ISO_CAP = 1200000;
isoGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ISO_CAP * 3), 3).setUsage(THREE.DynamicDrawUsage));
isoGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(ISO_CAP * 3), 3).setUsage(THREE.DynamicDrawUsage));
isoGeo.setDrawRange(0, 0);
const isoMat = new THREE.MeshPhongMaterial({
  color: 0x4fc3ff, emissive: 0x08202e, shininess: 60,
  side: THREE.DoubleSide, transparent: true, opacity: 0.95
});
const isoMesh = new THREE.Mesh(isoGeo, isoMat);
isoMesh.frustumCulled = false; isoMesh.renderOrder = 1; isoMesh.visible = false; scene.add(isoMesh);

/* ================= GRID / BUILD PIPELINE ================= */
let grid = null, chip1 = null, chip2 = null, superData = null, cdf = null, rho = null, rhoMax = 1, isoSubField = null;
let tex = null;
function zeffOf(o) { return state.model === 'h' ? state.z : slaterZeff(state.z, elByZ(state.z)[2], o.n, o.l); }
function EOf(o) {
  const ze = zeffOf(o);
  return state.model === 'h' ? -13.6057 * state.z * state.z / (o.n * o.n) : -13.6057 * Math.pow(ze / o.n, 2);
}
function RfunOf(o) {
  const ze = zeffOf(o);
  return state.model === 'h' ? r => Rhydro(o.n, o.l, r, 1 / state.z) : r => Rslater(o.l, r, ze / o.n);
}
function domainOf(o) {
  const ze = zeffOf(o);
  if (state.model === 'h') { const a = 1 / state.z, rExp = a * 0.5 * (3 * o.n * o.n - o.l * (o.l + 1)); return 1.25 * rExp + 2.25 * a; }
  return Math.max(5.5 / (ze / o.n), 0.6);
}
function qualityN() { return QL[state.quality === 'auto' ? ['low', 'med', 'high'][state.qLevel] : state.quality]; }
function makeTexture(N) {
  if (tex) tex.dispose();
  tex = new THREE.Data3DTexture(new Uint8Array(N * N * N * 4), N, N, N);
  tex.format = THREE.RGBAFormat; tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter; tex.generateMipmaps = false;
  volMat.uniforms.uTex.value = tex; tex.needsUpdate = true;
}
function buildGrid() {
  const N = qualityN(), o1 = state.orb, o2 = state.orb2;
  const R = Math.max(domainOf(o1), state.supOn ? domainOf(o2) : 0);
  const M = N * N * N;
  const re1 = new Float32Array(M), im1 = new Float32Array(M);
  let a = new Float32Array(M), b = new Float32Array(M), cr = new Float32Array(M), ci = new Float32Array(M);
  let dmax1 = 0, dmax2 = 0, maxC = 0;
  rho = new Float32Array(M);
  const f1 = RfunOf(o1), f2 = RfunOf(o2), l1 = o1.l, m1 = o1.m, l2 = o2.l, m2 = o2.m;
  const Y1 = [0, 0], Y2 = [0, 0];
  for (let iz = 0; iz < N; iz++) {
    const z = (iz / (N - 1)) * 2 * R - R;
    for (let iy = 0; iy < N; iy++) {
      const y = (iy / (N - 1)) * 2 * R - R;
      for (let ix = 0; ix < N; ix++) {
        const x = (ix / (N - 1)) * 2 * R - R;
        const r = Math.sqrt(x * x + y * y + z * z);
        const cosT = r > 1e-12 ? y / r : 1, phi = Math.atan2(x, z);
        const rv = f1(r); spharm(l1, m1, cosT, phi, Y1);
        const c1r = rv * Y1[0], c1i = rv * Y1[1];
        const i = (iz * N + iy) * N + ix;
        re1[i] = c1r; im1[i] = c1i;
        const d1 = c1r * c1r + c1i * c1i; if (d1 > dmax1) dmax1 = d1;
        if (state.supOn) {
          const rv2 = f2(r); spharm(l2, m2, cosT, phi, Y2);
          const c2r = rv2 * Y2[0], c2i = rv2 * Y2[1];
          const d2 = c2r * c2r + c2i * c2i; if (d2 > dmax2) dmax2 = d2;
          a[i] = d1; b[i] = d2;
          cr[i] = c1r * c2r + c1i * c2i; ci[i] = c1i * c2r - c1r * c2i;
          const mc = Math.sqrt(cr[i] * cr[i] + ci[i] * ci[i]); if (mc > maxC) maxC = mc;
        }
      }
    }
  }
  rhoMax = Math.max(1e-12, dmax1);
  chip1 = { re: re1, im: im1, dmax: dmax1, Rfun: f1, E: EOf(o1), orb: o1 };
  if (state.supOn) {
    // second eigenstate on its own grid pass
    const re2 = new Float32Array(M), im2 = new Float32Array(M);
    for (let iz = 0; iz < N; iz++) {
      const z = (iz / (N - 1)) * 2 * R - R;
      for (let iy = 0; iy < N; iy++) {
        const y = (iy / (N - 1)) * 2 * R - R;
        for (let ix = 0; ix < N; ix++) {
          const x = (ix / (N - 1)) * 2 * R - R;
          const r = Math.sqrt(x * x + y * y + z * z);
          const cosT = r > 1e-12 ? y / r : 1, phi = Math.atan2(x, z);
          const rv = f2(r); spharm(l2, m2, cosT, phi, Y2);
          const i = (iz * N + iy) * N + ix; re2[i] = rv * Y2[0]; im2[i] = rv * Y2[1];
        }
      }
    }
    chip2 = { re: re2, im: im2, Rfun: f2, E: EOf(o2), orb: o2, dmax: dmax2 };
    superData = { a, b, cr, ci, maxA: dmax1, maxB: dmax2, maxC: Math.max(maxC, 1e-12) };
  } else { chip2 = null; superData = null; }
  // density field (for isosurface / CDF)
  if (!state.supOn) { for (let i = 0; i < M; i++) rho[i] = (re1[i] * re1[i] + im1[i] * im1[i]) / rhoMax; }
  // ---- texture bytes ----
  const by = tex.image.data;
  if (!state.supOn) {
    for (let i = 0; i < M; i++) {
      by[i * 4 + 0] = Math.min(255, (re1[i] * re1[i] + im1[i] * im1[i]) / rhoMax * 255) | 0;
      const ph = (Math.atan2(im1[i], re1[i]) / (2 * Math.PI) + 0.5 + (Math.random() - 0.5) / 255);
      by[i * 4 + 1] = ((ph - Math.floor(ph)) * 255) | 0;
      by[i * 4 + 2] = 0; by[i * 4 + 3] = 255;
    }
  } else {
    const s = superData;
    for (let i = 0; i < M; i++) {
      by[i * 4 + 0] = Math.min(255, s.a[i] / s.maxA * 255) | 0;
      by[i * 4 + 1] = Math.min(255, s.b[i] / s.maxB * 255) | 0;
      by[i * 4 + 2] = Math.min(255, (0.5 + s.cr[i] / s.maxC * 0.5) * 255) | 0;
      by[i * 4 + 3] = Math.min(255, (0.5 + s.ci[i] / s.maxC * 0.5) * 255) | 0;
    }
  }
  tex.needsUpdate = true;
  grid = { N, R };
  // CDF for exact particle sampling (eigenstate only)
  cdf = state.supOn ? null : buildCDF(rho, N);
  volMesh.scale.setScalar(2 * R);
  volMesh.updateMatrixWorld();
  volMat.uniforms.uInvModel.value.copy(volMesh.matrixWorld).invert();
  nucleus.scale.setScalar(Math.max(0.05, R * 0.012)); nucleus.userData.glow.scale.setScalar(Math.max(0.25, R * 0.06));
  fitCamera(R);
  syncSuperUniforms(true);
}
function fitCamera(R) {
  const d = Math.max(1.6, R * 2.0);
  const dir = camera.position.clone();
  if (dir.lengthSq() < 1e-6) dir.set(1, 0.6, 1.25);
  dir.normalize().multiplyScalar(d);
  camera.position.copy(dir); camera.near = Math.max(0.01, d * 0.004); camera.far = d * 60; camera.updateProjectionMatrix();
  controls.minDistance = Math.max(0.2, R * 0.2); controls.maxDistance = Math.max(8, d * 6);
}
/* ---- particle (re)sample ---- */
function resampleParticles() {
  const n = Math.min(state.pCount, PMAX);
  const N = grid.N, R = grid.R;
  const c1 = amp1(), c2 = amp2(), th = currentTheta();
  for (let i = 0; i < n; i++) {
    let px, py, pz, ok = false, tries = 0;
    if (!state.supOn && cdf) {
      const [cz, cy, cx] = sampleCDF(cdf, Math.random(), Math.random(), Math.random());
      px = (2 * (cx + Math.random()) / (N - 1) - 1) * R; py = (2 * (cy + Math.random()) / (N - 1) - 1) * R; pz = (2 * (cz + Math.random()) / (N - 1) - 1) * R; ok = true;
    } else {
      const dm = maxRho();
      while (tries++ < 80) {
        px = (Math.random() * 2 - 1) * R; py = (Math.random() * 2 - 1) * R; pz = (Math.random() * 2 - 1) * R;
        const d = pDensity(px, py, pz, c1, c2, th);
        if (Math.random() < d / dm) { ok = true; break; }
      }
    }
    pPos[i * 3] = px; pPos[i * 3 + 1] = py; pPos[i * 3 + 2] = pz;
    if (ok) {
      if (state.supOn) {
        const d1 = chi2(px, py, pz, chip1, 1), d2b = chi2(px, py, pz, chip2, 1);
        pDom[i] = c2 * c2 * d2b / (c1 * c1 * d1 + c2 * c2 * d2b + 1e-9); pPh[i] = 0;
      }
      else { const [r2, i2] = chiEval(px, py, pz, chip1, 1); pPh[i] = Math.atan2(i2, r2) / (2 * Math.PI) + 0.5; pDom[i] = 0; }
    }
    pSeed[i] = Math.random();
  }
  pGeo.attributes.position.needsUpdate = true; pGeo.attributes.aPhase.needsUpdate = true; pGeo.attributes.aDom.needsUpdate = true;
  pGeo.setDrawRange(0, n);
}
function chiEval(x, y, z, ch, amp) {
  const r = Math.sqrt(x * x + y * y + z * z);
  const cosT = r > 1e-12 ? y / r : 1, phi = Math.atan2(x, z);
  const Y = [0, 0]; spharm(ch.orb.l, ch.orb.m, cosT, phi, Y);
  const rv = ch.Rfun(r); return [amp * rv * Y[0], amp * rv * Y[1]];
}
function chi2(x, y, z, ch, amp) { const [r, i] = chiEval(x, y, z, ch, amp); return r * r + i * i; }
function pDensity(x, y, z, c1, c2, th) {
  const d1 = chi2(x, y, z, chip1, 1), d2 = state.supOn ? chi2(x, y, z, chip2, 1) : 0;
  if (!state.supOn) return c1 * c1 * d1;
  const [r1, i1] = chiEval(x, y, z, chip1, 1), [r2, i2] = chiEval(x, y, z, chip2, 1);
  const cr = r1 * r2 + i1 * i2, ci = i1 * r2 - r1 * i2;
  return c1 * c1 * d1 + c2 * c2 * d2 + 2 * c1 * c2 * (Math.cos(th) * cr + Math.sin(th) * ci);
}
const amp1 = () => state.supOn ? 1 / Math.sqrt(1 + state.mix * state.mix) : 1;
const amp2 = () => state.supOn ? state.mix / Math.sqrt(1 + state.mix * state.mix) : 0;
function currentTheta() { const dE = chip2 ? (chip2.E - chip1.E) * HBAR * state.t : 0; return state.phi0 - dE; }
function maxRho() {
  const s = superData; if (!s) return rhoMax;
  const c1 = amp1(), c2 = amp2(); return c1 * c1 * s.maxA + c2 * c2 * s.maxB + 2 * c1 * c2 * s.maxC;
}
function syncSuperUniforms(full) {
  const c1 = amp1(), c2 = amp2();
  const s = superData;
  volMat.uniforms.uSuper.value = state.supOn ? 1 : 0;
  volMat.uniforms.uA1.value = c1; volMat.uniforms.uA2.value = c2;
  volMat.uniforms.uM1.value = state.supOn ? s.maxA : 1; volMat.uniforms.uM2.value = state.supOn ? s.maxB : 1;
  volMat.uniforms.uC.value = state.supOn ? s.maxC : 1;
  volMat.uniforms.uRhoMax.value = state.supOn ? (c1 * c1 * s.maxA + c2 * c2 * s.maxB + 2 * c1 * c2 * s.maxC) : 1;
  pMat.uniforms.uSuper.value = state.supOn ? 1 : 0;
  if (!state.supOn) isoMat.color.setHSL(HUE_A, 0.65, 0.55); else isoMat.color.setHSL(HUE_B, 0.6, 0.55);
}
/* ---- isosurface remarch (via marching.js) ---- */
function doRemarch() {
  if (!state.dIso || !grid) { isoMesh.visible = false; return; }
  const N = grid.N, R = grid.R;
  const sUse = (state.supOn) ? 2 : 1;
  let field, wN;
  if (sUse > 1) {
    const Ns = Math.floor(N / sUse);
    isoSubField = new Float32Array(Ns * Ns * Ns);
    for (let iz = 0; iz < Ns; iz++)for (let iy = 0; iy < Ns; iy++)for (let ix = 0; ix < Ns; ix++)
      isoSubField[(iz * Ns + iy) * Ns + ix] = rho[(iz * sUse * N + iy * sUse) * N + ix * sUse];
    field = isoSubField; wN = Ns;
  } else { field = rho; wN = N; }
  // current max for level
  let cm = 0;
  for (let i = 0; i < field.length; i++) { if (field[i] > cm) cm = field[i]; }
  cm = Math.max(cm, 1e-12);
  const v = marchIso(field, wN, R, cm * state.isoLevel,
    isoGeo.attributes.position.array, isoGeo.attributes.normal.array, ISO_CAP);
  isoGeo.setDrawRange(0, v);
  isoGeo.attributes.position.needsUpdate = true; isoGeo.attributes.normal.needsUpdate = true;
  isoGeo.computeBoundingSphere();
  isoMesh.visible = v > 0 && v < ISO_CAP;
}
function updateRhoSuper() {
  const s = superData, M = rho.length;
  const c1 = amp1(), c2 = amp2(), th = currentTheta();
  const uc = Math.cos(th), us = Math.sin(th);
  for (let i = 0; i < M; i++) rho[i] = (c1 * c1) * s.a[i] + (c2 * c2) * s.b[i] + 2 * c1 * c2 * (uc * s.cr[i] + us * s.ci[i]);
}
/* ================= CHART / CHECKS / INFO ================= */
const chart = document.getElementById('chart'), cctx = chart.getContext('2d');
function drawChart() {
  const W = chart.width, H = chart.height;
  cctx.clearRect(0, 0, W, H);
  cctx.strokeStyle = '#22304e'; cctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  const R = grid.R, f1 = chip1.Rfun;
  const c1 = amp1(), c2 = amp2();
  const f = r => c1 * c1 * 4 * Math.PI * r * r * f1(r) * f1(r) + (state.supOn ? c2 * c2 * 4 * Math.PI * r * r * chip2.Rfun(r) * chip2.Rfun(r) : 0);
  let mx = 0; const pts = [];
  for (let i = 0; i <= W - 10; i++) { const r = R * 0.98 * i / (W - 12); const v = f(r); if (v > mx) mx = v; pts.push(v); }
  mx = Math.max(mx, 1e-12);
  cctx.beginPath();
  for (let i = 0; i < pts.length; i++) { const x = 5 + i, y = H - 6 - pts[i] / mx * (H - 14); i ? cctx.lineTo(x, y) : cctx.moveTo(x, y); }
  cctx.strokeStyle = state.supOn ? '#ff5ca8' : '#59d6ff'; cctx.lineWidth = 1.5; cctx.stroke();
  cctx.lineTo(W - 7, H - 4); cctx.lineTo(5, H - 4); cctx.closePath();
  cctx.fillStyle = state.supOn ? 'rgba(255,92,168,.12)' : 'rgba(89,214,255,.12)'; cctx.fill();
  cctx.fillStyle = '#66789a'; cctx.font = '9px monospace'; cctx.fillText(`0`, 4, H - 0.5); cctx.fillText(`${R * 0.98 | 0} a\u2080`, W - 24, H - 0.5);
}
function angNorm(orb) {
  let s = 0; const M = 360, L = 180; const Y = [0, 0];
  for (let i = 0; i < M; i++)for (let j = 0; j < L; j++) {
    const th = Math.PI * (j + 0.5) / L, ph = 2 * Math.PI * i / M;
    spharm(orb.l, orb.m, Math.cos(th), ph, Y); s += (Y[0] * Y[0] + Y[1] * Y[1]) * Math.sin(th);
  }
  return s * (Math.PI / L) * (2 * Math.PI / M) / Math.PI; // integral |Y|^2 sin(theta) dtheta dphi
}
function updateChecks() {
  let s = 0; const M = 800;
  for (let i = 0; i <= M; i++) { const r = grid.R * 1.4 * i / M; const v = chip1.Rfun(r); s += (v * v) * r * r * (i && i < M ? 1 : 0.5); } s *= grid.R * 1.4 / M;
  const nR = s, nY = angNorm(state.orb), nP = nR * nY;
  let html = `\u222b|\u03c8|\u00b2 d\u00b3r = ${nP.toFixed(3)} ${Math.abs(nP - 1) < 0.02 ? '<span class="ok">\u2713</span>' : ''}<br>`;
  if (state.supOn) {
    const Y1 = [0, 0], Y2 = [0, 0]; let x = 0;
    for (let i = 0; i < 360; i++)for (let j = 0; j < 128; j++) {
      const th = Math.PI * (j + 0.5) / 128, ph = 2 * Math.PI * i / 360;
      spharm(state.orb.l, state.orb.m, Math.cos(th), ph, Y1); spharm(state.orb2.l, state.orb2.m, Math.cos(th), ph, Y2);
      x += (Y1[0] * Y2[0] + Y1[1] * Y2[1]) * Math.sin(th);
    }
    x *= (Math.PI / 128) * (2 * Math.PI / 360) / Math.PI;
    html += `\u27e8\u03c8\u2081|\u03c8\u2082\u27e9 = ${x.toFixed(4)} ${Math.abs(x) < 0.02 ? '<span class="ok">\u2713</span>' : ''}<br>`;
  }
  let rE; if (state.model === 'h') { const a = 1 / state.z, o = state.orb; rE = a * 0.5 * (3 * o.n * o.n - o.l * (o.l + 1)); }
  else { rE = s / nR; } // <r> = int r^3 R^2 / int r^2 R^2
  html += `\u27e8r\u27e9 = ${rE.toFixed(2)} a\u2080`;
  document.getElementById('checks').innerHTML = html;
}
function fmtOrb(o) { return `${o.n}${LETTERS[o.l]}${o.l ? ` (m = ${o.m})` : ''}`; }
function updateInfo() {
  const z = state.z, sym = elByZ(z)[0];
  const ion = state.model === 'h' ? (z > 1 ? `${sym}<sup>${z - 1}+</sup>` : sym) : sym;
  document.getElementById('tBig').innerHTML = `${ion} <i>${fmtOrb(state.orb)}</i>${state.supOn ? ` <i style="color:var(--mg)">\u2295 ${fmtOrb(state.orb2)}</i>` : ''}`;
  const a1 = amp1(), a2 = amp2();
  let sub = `E\u2081 = ${chip1.E.toFixed(3)} eV`;
  if (state.supOn) {
    const dE = chip2.E - chip1.E;
    sub += ` \u00b7 E\u2082 = ${chip2.E.toFixed(3)} eV \u00b7 \u0394E = ${dE.toFixed(3)} eV \u00b7 T = ${Math.abs(dE) < 1e-6 ? '\u221e (degenerate)' : ''}`;
    if (Math.abs(dE) >= 1e-6) sub += (15.19268 / Math.abs(dE)).toFixed(2) + ' fs';
    sub += ` \u00b7 c\u2081=${a1.toFixed(2)} c\u2082=${a2.toFixed(2)}`;
  }
  document.getElementById('tSub').innerHTML = sub;
  const ze = zeffOf(state.orb);
  let mi = '';
  if (state.model === 'h') mi = `<b>one electron, nucleus Z = ${z}</b><br>a = a\u2080/Z = ${(1 / z).toFixed(3)} a\u2080 \u00b7 E = \u221213.6\u00b7Z\u00b2/n\u00b2 eV`;
  else {
    const conf = elByZ(z)[2].map(e => `${e[0]}${LETTERS[e[1]]}${e[2]}`).join(' ');
    mi = `<b>multi-electron (${z} e\u207b)</b> \u00b7 config ${conf}<br>Z_eff(${state.orb.n}${LETTERS[state.orb.l]}) = ${ze.toFixed(2)} \u00b7 \u03b6 = ${(ze / state.orb.n).toFixed(2)} a\u2080\u207b\u00b9`;
    if (state.supOn) mi += `<br>Z_eff(${state.orb2.n}${LETTERS[state.orb2.l]}) = ${zeffOf(state.orb2).toFixed(2)}`;
  }
  document.getElementById('modelInfo').innerHTML = mi;
  const dE = state.supOn ? Math.abs(chip2.E - chip1.E) : 0;
  document.getElementById('supInfo').innerHTML = state.supOn
    ? (dE < 1e-6 ? '\u0394E = 0 \u2014 degenerate pair: static shape, \u03c6\u2080 still tilts lobes.'
      : `\u0394E = ${dE.toFixed(2)} eV \u2192 beat period ${(15.19268 / dE).toFixed(2)} fs`)
    : 'off \u2014 select n\u2082 l\u2082 to mix a second orbital';
}
/* ================= UI WIRING ================= */
const $ = id => document.getElementById(id);
const elSel = $('el');
for (const [z, s] of ELEMENTS) { const o = document.createElement('option'); o.value = z; o.textContent = `${s} \u00b7 Z=${z}`; elSel.appendChild(o); }
function lButtons(box, n, l, cb) {
  box.innerHTML = '';
  for (let i = 0; i < 8; i++) {
    const b = document.createElement('button'); b.textContent = LETTERS[i];
    const dis = i >= n; b.disabled = dis; b.className = i === l ? 'on' : ''; b.onclick = () => { if (!dis) { l = i; cb(l); } };
    box.appendChild(b);
  }
}
function fixM(sel, l, out) {
  sel.min = -l; sel.max = l; if (l === 0) { sel.value = 0; sel.disabled = true; } else sel.disabled = false;
  out.textContent = sel.value; if (Math.abs(sel.value) > l) sel.value = Math.max(-l, Math.min(l, l)); out.textContent = sel.value;
}
function refreshOrb(which) {
  const o = which === 1 ? state.orb : state.orb2;
  const ns = which === 1 ? 'n1' : 'n2', ms = which === 1 ? 'm1' : 'm2', ls = which === 1 ? 'l1b' : 'l2b', vs = which === 1 ? 'n1v' : 'n2v', mo = which === 1 ? 'm1v' : 'm2v';
  $(ns).value = o.n; $(vs).textContent = o.n;
  lButtons($(ls), o.n, o.l, l => { o.l = l; o.m = Math.max(-l, Math.min(l, o.m)); $(ms).value = o.m; fixM($(ms), l, $(mo)); scheduleRebuild(); });
  fixM($(ms), o.l, $(mo));
}
let rebuildPending = false;
function scheduleRebuild() {
  if (rebuildPending) return; rebuildPending = true;
  $('busy').style.display = 'flex';
  setTimeout(() => { rebuildPending = false; rebuild(); $('busy').style.display = 'none'; }, 20);
}
function rebuild() {
  $('busy').style.display = 'flex';
  makeTexture(qualityN());
  buildGrid();
  refreshOrb(1); refreshOrb(2);
  resampleParticles();
  doRemarch();
  drawChart(); updateChecks(); updateInfo();
  $('busy').style.display = 'none';
}
$('model').onchange = e => { state.model = e.target.value; scheduleRebuild(); };
elSel.onchange = e => { state.z = +e.target.value; scheduleRebuild(); };
$('qsel').onchange = e => { state.quality = e.target.value; if (state.quality !== 'auto') state.qLevel = QL[e.target.value] === QL.low ? 0 : QL[e.target.value] === QL.med ? 1 : 2; scheduleRebuild(); };
$('n1').oninput = e => { state.orb.n = +e.target.value; $('n1v').textContent = state.orb.n; refreshOrb(1); scheduleRebuild(); };
$('m1').oninput = e => { state.orb.m = +e.target.value; $('m1v').textContent = state.orb.m; scheduleRebuild(); };
$('n2').oninput = e => { state.orb2.n = +e.target.value; $('n2v').textContent = state.orb2.n; refreshOrb(2); scheduleRebuild(); };
$('m2').oninput = e => { state.orb2.m = +e.target.value; $('m2v').textContent = state.orb2.m; scheduleRebuild(); };
$('sup').onchange = e => { state.supOn = e.target.checked; $('supInfo').style.opacity = state.supOn ? 1 : .45; scheduleRebuild(); };
$('mix').oninput = e => { state.mix = +e.target.value / 100; $('mixv').textContent = state.mix.toFixed(2); syncSuperUniforms(); if (!state.supOn) return; if (state.dIso) doRemarch(); resampleParticles(); };
$('ph0').oninput = e => { state.phi0 = +e.target.value * Math.PI / 180; $('ph0v').textContent = e.target.value + '\u00b0'; if (state.dPts) resampleParticles(); if (state.dIso) doRemarch(); };
$('dvol').onchange = e => { state.dVol = e.target.checked; volMesh.visible = state.dVol; };
$('dpts').onchange = e => { state.dPts = e.target.checked; points.visible = state.dPts; };
$('diso').onchange = e => { state.dIso = e.target.checked; isoMesh.visible = state.dIso; doRemarch(); };
$('autor').onchange = e => controls.autoRotate = e.target.checked;
$('sBright').oninput = e => { state.bright = +e.target.value / 100; volMat.uniforms.uExposure.value = state.bright; $('sBrightv').textContent = state.bright.toFixed(2); };
$('sAbsorb').oninput = e => { state.absorb = +e.target.value / 100; volMat.uniforms.uAbsorb.value = state.absorb; $('sAbsorbv').textContent = state.absorb.toFixed(2); };
$('sContrast').oninput = e => { state.contrast = +e.target.value / 100; volMat.uniforms.uContrast.value = state.contrast; $('sContrastv').textContent = state.contrast.toFixed(2); };
$('sIso').oninput = e => { state.isoLevel = +e.target.value / 100; $('sIsov').textContent = (e.target.value) + '%'; doRemarch(); };
$('sPcnt').oninput = e => { state.pCount = +e.target.value; $('sPcntv').textContent = (state.pCount / 1000) + 'k'; resampleParticles(); };
$('play').onclick = () => { state.playing = !state.playing; $('play').textContent = state.playing ? '\u275a\u275a pause' : '\u25b6 play'; };
$('reset').onclick = () => { state.t = 0; if (state.supOn) { resampleParticles(); doRemarch(); } };
$('sSpeed').oninput = e => { state.speed = +e.target.value / 100; $('sSpeedv').textContent = state.speed.toFixed(2) + ' fs'; };
$('sIsov').textContent = '4%'; $('sBrightv').textContent = '1.70'; $('sAbsorbv').textContent = '2.60'; $('sContrastv').textContent = '0.55'; $('sPcntv').textContent = '30k'; $('sSpeedv').textContent = '0.25 fs';
$('supInfo').style.opacity = .45;
$('n1v').textContent = 2; $('n2v').textContent = 1;
/* ================= MAIN LOOP ================= */
let last = performance.now(), fpsEMA = 60, frame = 0, autoTimer = 0, isoThrottle = 0;
function frame_(now) {
  requestAnimationFrame(frame_);
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  fpsEMA += (1 / Math.max(dt, 1e-4) - fpsEMA) * 0.05;
  controls.update();
  if (state.playing) {
    state.t += state.speed;
    volMat.uniforms.uPhase.value = -chip1.E * HBAR * state.t / (2 * Math.PI);
    pMat.uniforms.uPhase.value = volMat.uniforms.uPhase.value;
    pMat.uniforms.uTime.value = state.t * HBAR * 1e-3;
    if (state.supOn) {
      const th = currentTheta();
      volMat.uniforms.uCos.value = Math.cos(th); volMat.uniforms.uSin.value = Math.sin(th);
      if (state.dPts) { resampleParticles(); }
      if (state.dIso) { updateRhoSuper(); isoThrottle++; if (isoThrottle >= (fpsEMA < 40 ? 2 : 1)) { isoThrottle = 0; doRemarch(); } }
    }
    $('tOut').textContent = `t = ${state.t.toFixed(2)} fs`;
  }
  // update inverse view-projection for the raymarcher
  camera.updateMatrixWorld();
  const _v = new THREE.Matrix4().copy(camera.matrixWorld).invert();
  const _vp = new THREE.Matrix4().copy(camera.projectionMatrix).multiply(_v).invert();
  volMat.uniforms.uInvVP.value.copy(_vp);
  renderer.render(scene, camera);
  frame++;
  if (frame % 45 === 0) {
    $('status').innerHTML = `<span class="ok">WebGL2 \u2713</span> \u00b7 ${grid ? grid.N : ''}\u00b3 grid \u00b7 ${Math.round(fpsEMA)} fps${state.supOn ? ' \u00b7 \u03c8 = superposition' : ''}`;
    if (state.quality === 'auto') {
      autoTimer += Math.round(fpsEMA);
      if (autoTimer > 45 * 3) {
        autoTimer = 0;
        if (fpsEMA < 26 && state.qLevel > 0) { state.qLevel--; rebuild(); }
        else if (fpsEMA > 54 && state.qLevel < 2) { state.qLevel++; rebuild(); }
      }
    }
  }
}
/* boot */
refreshOrb(1); refreshOrb(2);
rebuild();
$('supInfo').innerHTML = 'off \u2014 select n\u2082 l\u2082 to mix a second orbital';
requestAnimationFrame(frame_);
