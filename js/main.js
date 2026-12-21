/* main.js — app glue: state, scene assembly, volumetric/particle/iso objects,
   build pipeline, UI wiring and the render loop. */
import * as THREE from 'three';
import { ELEMENTS, LETTERS, elByZ, spharm, Rhydro, Rslater, slaterZeff, nStar } from './physics.js';
import { buildCDF, sampleCDF } from './sampler.js';
import { VOLUME_VERT, VOLUME_FRAG, PARTICLE_VERT, PARTICLE_FRAG } from './shaders.js';
import { marchIso } from './marching.js';
import { createScene } from './scene.js';

const $ = id => document.getElementById(id);

/* ================= CONSTANTS ================= */
const INV_HBAR_EVFS = 1.519268; // 1/hbar in rad / (eV * fs)
const PLANCK_H_EVFS = 2 * Math.PI / INV_HBAR_EVFS; // h in eV*fs; superposition beat period = h / dE
const QL = { low: 64, med: 128, high: 160 }; // grid resolution per quality tier
const QUALITY_ORDER = ['low', 'med', 'high'];
const HUE_A = 0.55, HUE_B = 0.88; // cyan / magenta for superposition components
const PMAX = 60000; // particle buffer size (matches the "particles" slider max)
const ISO_CAP = 1200000; // isosurface vertex budget

/* ================= STATE ================= */
const state = {
  model: 'h', z: 1, // 'h' hydrogenic | 's' Slater; z = nuclear charge
  orb: { n: 2, l: 1, m: 0 }, supOn: false, orb2: { n: 1, l: 0, m: 0 }, mix: 1, phi0: 0,
  dVol: true, dPts: true, dIso: false, autoRotate: true,
  bright: 1.7, absorb: 2.6, contrast: 0.55, isoLevel: 0.04, pCount: 30000,
  playing: true, speed: 0.25, t: 0, quality: 'auto', qLevel: 1
};

/* ================= SCENE ================= */
const stage = $('stage');
const { renderer, scene, camera, controls, nucleus } = createScene(stage);
if (!renderer.capabilities.isWebGL2)
  $('status').innerHTML = '<span class="busy">WebGL2 required for 3D-texture volumes \u2014 please use a current browser.</span>';

/* ============ VOLUMETRIC RAYMARCHER ============ */
const volMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: {
    uTex: { value: null }, uInvVP: { value: new THREE.Matrix4() }, uInvModel: { value: new THREE.Matrix4() },
    uSuper: { value: 0 }, uPhase: { value: 0 }, uCos: { value: 1 }, uSin: { value: 0 },
    uA1: { value: 1 }, uA2: { value: 0 }, uM1: { value: 1 }, uM2: { value: 1 },
    uC: { value: 1 }, uRhoMax: { value: 1 },
    uContrast: { value: state.contrast }, uExposure: { value: state.bright }, uAbsorb: { value: state.absorb },
    uHueA: { value: HUE_A }, uHueB: { value: HUE_B }
  },
  vertexShader: VOLUME_VERT,
  fragmentShader: VOLUME_FRAG
});
const volMesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), volMat);
volMesh.frustumCulled = false; volMesh.renderOrder = 2; scene.add(volMesh);

/* ================= PARTICLES ================= */
const pGeo = new THREE.BufferGeometry();
const pPos = new Float32Array(PMAX * 3), pPh = new Float32Array(PMAX), pDom = new Float32Array(PMAX), pSeed = new Float32Array(PMAX);
for (let i = 0; i < PMAX; i++) pSeed[i] = Math.random(); // fixed per-slot twinkle seed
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
// eig1/eig2: cached eigenstate grids (re/im fields, radial function, energy).
// superData: packed |psi1|^2, |psi2|^2 and Re/Im(psi1 psi2*) fields for the
// superposition shader. rho: current density field (iso + CDF source).
let grid = null, eig1 = null, eig2 = null, superData = null, cdf = null, rho = null, rhoMax = 1;
let tex = null;
// superposition data is only usable once the rebuild after the toggle finished
const supActive = () => state.supOn && !!eig2 && !!superData;

function zeffOf(o) { return state.model === 'h' ? state.z : slaterZeff(state.z, elByZ(state.z)[2], o.n, o.l); }
function EOf(o) {
  const ze = zeffOf(o);
  return state.model === 'h'
    ? -13.6057 * state.z * state.z / (o.n * o.n)
    : -13.6057 * Math.pow(ze / nStar(o.n), 2);
}
function RfunOf(o) {
  const ze = zeffOf(o);
  return state.model === 'h'
    ? r => Rhydro(o.n, o.l, r, 1 / state.z)
    : r => Rslater(o.l, r, ze / nStar(o.n));
}
// half-width of the cubic sampling domain that contains the orbital
function domainOf(o) {
  const ze = zeffOf(o);
  if (state.model === 'h') {
    const a = 1 / state.z, rExpect = a * 0.5 * (3 * o.n * o.n - o.l * (o.l + 1));
    return 1.25 * rExpect + 2.25 * a;
  }
  return Math.max(5.5 / (ze / nStar(o.n)), 0.6);
}
function qualityN() {
  return QL[state.quality === 'auto' ? QUALITY_ORDER[state.qLevel] : state.quality];
}
function makeTexture(N) {
  if (tex) tex.dispose();
  tex = new THREE.Data3DTexture(new Uint8Array(N * N * N * 4), N, N, N);
  tex.format = THREE.RGBAFormat; tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter; tex.generateMipmaps = false;
  volMat.uniforms.uTex.value = tex; tex.needsUpdate = true;
}

// Samples both eigenstates on one N^3 grid, packs the 3D texture, builds the
// CDF (eigenstate mode) and the superposition cross-term fields.
function buildGrid() {
  const N = qualityN(), o1 = state.orb, o2 = state.orb2;
  const supOn = state.supOn;
  const R = Math.max(domainOf(o1), supOn ? domainOf(o2) : 0);
  const M = N * N * N;

  const re1 = new Float32Array(M), im1 = new Float32Array(M);
  const re2 = supOn ? new Float32Array(M) : null;
  const im2 = supOn ? new Float32Array(M) : null;
  // superposition packing arrays (only allocated when needed)
  const a = supOn ? new Float32Array(M) : null, b = supOn ? new Float32Array(M) : null;
  const cr = supOn ? new Float32Array(M) : null, ci = supOn ? new Float32Array(M) : null;
  let dmax1 = 0, dmax2 = 0, maxC = 0;
  rho = new Float32Array(M);

  const f1 = RfunOf(o1), f2 = supOn ? RfunOf(o2) : null;
  const Y1 = [0, 0], Y2 = [0, 0];
  for (let iz = 0; iz < N; iz++) {
    const z = (iz / (N - 1)) * 2 * R - R;
    for (let iy = 0; iy < N; iy++) {
      const y = (iy / (N - 1)) * 2 * R - R;
      for (let ix = 0; ix < N; ix++) {
        const x = (ix / (N - 1)) * 2 * R - R;
        const r = Math.sqrt(x * x + y * y + z * z);
        const cosT = r > 1e-12 ? y / r : 1, phi = Math.atan2(x, z);
        const i = (iz * N + iy) * N + ix;
        const rv1 = f1(r); spharm(o1.l, o1.m, cosT, phi, Y1);
        const c1r = rv1 * Y1[0], c1i = rv1 * Y1[1];
        re1[i] = c1r; im1[i] = c1i;
        const d1 = c1r * c1r + c1i * c1i; if (d1 > dmax1) dmax1 = d1;
        if (supOn) {
          const rv2 = f2(r); spharm(o2.l, o2.m, cosT, phi, Y2);
          const c2r = rv2 * Y2[0], c2i = rv2 * Y2[1];
          re2[i] = c2r; im2[i] = c2i;
          const d2 = c2r * c2r + c2i * c2i; if (d2 > dmax2) dmax2 = d2;
          a[i] = d1; b[i] = d2;
          cr[i] = c1r * c2r + c1i * c2i; // Re(psi1 psi2*)
          ci[i] = c1i * c2r - c1r * c2i; // Im(psi1 psi2*)
          const mc = Math.hypot(cr[i], ci[i]); if (mc > maxC) maxC = mc;
        }
      }
    }
  }
  rhoMax = Math.max(1e-12, dmax1);
  eig1 = { re: re1, im: im1, dmax: dmax1, Rfun: f1, E: EOf(o1), orb: o1 };
  if (supOn) {
    eig2 = { re: re2, im: im2, dmax: dmax2, Rfun: f2, E: EOf(o2), orb: o2 };
    superData = { a, b, cr, ci, maxA: dmax1, maxB: dmax2, maxC: Math.max(maxC, 1e-12) };
    updateRhoSuper(); // keep rho current so the iso works even while paused
  } else {
    eig2 = null; superData = null;
    for (let i = 0; i < M; i++) rho[i] = (re1[i] * re1[i] + im1[i] * im1[i]) / rhoMax;
  }

  // ---- texture bytes (channel packing documented in shaders.js) ----
  const by = tex.image.data;
  if (!supOn) {
    for (let i = 0; i < M; i++) {
      by[i * 4 + 0] = Math.min(255, (re1[i] * re1[i] + im1[i] * im1[i]) / rhoMax * 255) | 0;
      // dither the phase by half a byte step to break up banding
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
  cdf = supOn ? null : buildCDF(rho, N); // exact particle sampling, eigenstate only
  volMesh.scale.setScalar(2 * R);
  volMesh.updateMatrixWorld();
  volMat.uniforms.uInvModel.value.copy(volMesh.matrixWorld).invert();
  nucleus.scale.setScalar(Math.max(0.05, R * 0.012));
  nucleus.userData.glow.scale.setScalar(Math.max(0.25, R * 0.06));
  fitCamera(R);
  syncSuperUniforms();
}

function fitCamera(R) {
  const d = Math.max(1.6, R * 2.0);
  const dir = camera.position.clone();
  if (dir.lengthSq() < 1e-6) dir.set(1, 0.6, 1.25);
  dir.normalize().multiplyScalar(d);
  camera.position.copy(dir);
  camera.near = Math.max(0.01, d * 0.004); camera.far = d * 60;
  camera.updateProjectionMatrix();
  controls.minDistance = Math.max(0.2, R * 0.2);
  controls.maxDistance = Math.max(8, d * 6);
}

/* ---- wavefunction evaluation on the CPU (particles, checks) ---- */
const _sph = [0, 0], _pa = [0, 0], _pb = [0, 0];
// evaluate a cached eigenstate at one point; writes [re, im] into out
function psiAt(x, y, z, eig, out) {
  const r = Math.sqrt(x * x + y * y + z * z);
  const cosT = r > 1e-12 ? y / r : 1, phi = Math.atan2(x, z);
  spharm(eig.orb.l, eig.orb.m, cosT, phi, _sph);
  const rv = eig.Rfun(r);
  out[0] = rv * _sph[0]; out[1] = rv * _sph[1];
}
function psiProb(x, y, z, eig) {
  psiAt(x, y, z, eig, _pa);
  return _pa[0] * _pa[0] + _pa[1] * _pa[1];
}
// |c1 psi1 + c2 psi2|^2 at one point (cosT/sinT = cos/sin of the beat phase)
function pDensity(x, y, z, c1, c2, cosT, sinT) {
  psiAt(x, y, z, eig1, _pa);
  const d1 = _pa[0] * _pa[0] + _pa[1] * _pa[1];
  if (!supActive()) return c1 * c1 * d1;
  psiAt(x, y, z, eig2, _pb);
  const d2 = _pb[0] * _pb[0] + _pb[1] * _pb[1];
  const cr = _pa[0] * _pb[0] + _pa[1] * _pb[1]; // Re(psi1 psi2*)
  const ci = _pa[1] * _pb[0] - _pa[0] * _pb[1]; // Im(psi1 psi2*)
  return c1 * c1 * d1 + c2 * c2 * d2 + 2 * c1 * c2 * (cosT * cr + sinT * ci);
}

const amp1 = () => state.supOn ? 1 / Math.sqrt(1 + state.mix * state.mix) : 1;
const amp2 = () => state.supOn ? state.mix / Math.sqrt(1 + state.mix * state.mix) : 0;
function currentTheta() {
  const dE = eig2 ? (eig2.E - eig1.E) * INV_HBAR_EVFS * state.t : 0;
  return state.phi0 - dE;
}
// upper bound of |c1 psi1 + c2 psi2|^2, for rejection sampling
function maxRho() {
  const s = superData; if (!s) return rhoMax;
  const c1 = amp1(), c2 = amp2();
  return c1 * c1 * s.maxA + c2 * c2 * s.maxB + 2 * c1 * c2 * s.maxC;
}
function syncSuperUniforms() {
  const sup = supActive(), s = superData;
  const c1 = amp1(), c2 = amp2();
  volMat.uniforms.uSuper.value = sup ? 1 : 0;
  volMat.uniforms.uA1.value = c1; volMat.uniforms.uA2.value = c2;
  volMat.uniforms.uM1.value = sup ? s.maxA : 1;
  volMat.uniforms.uM2.value = sup ? s.maxB : 1;
  volMat.uniforms.uC.value = sup ? s.maxC : 1;
  volMat.uniforms.uRhoMax.value = sup ? maxRho() : 1;
  pMat.uniforms.uSuper.value = sup ? 1 : 0;
  if (!sup) isoMat.color.setHSL(HUE_A, 0.65, 0.55);
  else isoMat.color.setHSL(HUE_B, 0.6, 0.55);
}

/* ---- particle (re)sample: |psi|^2-distributed points ---- */
function resampleParticles() {
  const n = Math.min(state.pCount, PMAX);
  const N = grid.N, R = grid.R;
  const c1 = amp1(), c2 = amp2(), th = currentTheta();
  const cosTh = Math.cos(th), sinTh = Math.sin(th);
  const dm = maxRho();
  for (let i = 0; i < n; i++) {
    let px, py, pz, ok = false;
    if ((!state.supOn || !supActive()) && cdf) {
      // exact inverse-CDF sampling
      const [cz, cy, cx] = sampleCDF(cdf, Math.random(), Math.random(), Math.random());
      px = (2 * (cx + Math.random()) / (N - 1) - 1) * R;
      py = (2 * (cy + Math.random()) / (N - 1) - 1) * R;
      pz = (2 * (cz + Math.random()) / (N - 1) - 1) * R;
      ok = true;
    } else {
      // rejection sampling against the analytic bound
      let tries = 0;
      while (tries++ < 80) {
        px = (Math.random() * 2 - 1) * R; py = (Math.random() * 2 - 1) * R; pz = (Math.random() * 2 - 1) * R;
        if (Math.random() < pDensity(px, py, pz, c1, c2, cosTh, sinTh) / dm) { ok = true; break; }
      }
    }
    pPos[i * 3] = px; pPos[i * 3 + 1] = py; pPos[i * 3 + 2] = pz;
    if (ok) {
      if (supActive()) {
        // hue tracks which component dominates at this point
        const d1 = psiProb(px, py, pz, eig1), d2 = psiProb(px, py, pz, eig2);
        pDom[i] = c2 * c2 * d2 / (c1 * c1 * d1 + c2 * c2 * d2 + 1e-9); pPh[i] = 0;
      } else {
        psiAt(px, py, pz, eig1, _pa);
        pPh[i] = Math.atan2(_pa[1], _pa[0]) / (2 * Math.PI) + 0.5; pDom[i] = 0;
      }
    }
  }
  pGeo.attributes.position.needsUpdate = true;
  pGeo.attributes.aPhase.needsUpdate = true;
  pGeo.attributes.aDom.needsUpdate = true;
  pGeo.setDrawRange(0, n);
}

/* ---- isosurface extraction (via marching.js) ---- */
function doRemarch() {
  if (!state.dIso || !grid) { isoMesh.visible = false; return; }
  const N = grid.N, R = grid.R;
  // superposition fields oscillate fast; march a half-res copy for speed
  const subsample = supActive() ? 2 : 1;
  let field, wN;
  if (subsample > 1) {
    const Ns = Math.floor(N / subsample);
    const subField = new Float32Array(Ns * Ns * Ns);
    for (let iz = 0; iz < Ns; iz++)
      for (let iy = 0; iy < Ns; iy++)
        for (let ix = 0; ix < Ns; ix++)
          subField[(iz * Ns + iy) * Ns + ix] = rho[(iz * subsample * N + iy * subsample) * N + ix * subsample];
    field = subField; wN = Ns;
  } else { field = rho; wN = N; }
  // iso level is a percentage of the current field maximum
  let cm = 0;
  for (let i = 0; i < field.length; i++) if (field[i] > cm) cm = field[i];
  cm = Math.max(cm, 1e-12);
  const v = marchIso(field, wN, R, cm * state.isoLevel,
    isoGeo.attributes.position.array, isoGeo.attributes.normal.array, ISO_CAP);
  isoGeo.setDrawRange(0, v);
  isoGeo.attributes.position.needsUpdate = true;
  isoGeo.attributes.normal.needsUpdate = true;
  isoGeo.computeBoundingSphere();
  isoMesh.visible = v > 0 && v < ISO_CAP;
}
// rho = |c1 psi1 + c2 psi2|^2 from the packed superData fields
function updateRhoSuper() {
  const s = superData, M = rho.length;
  const c1 = amp1(), c2 = amp2(), th = currentTheta();
  const uc = Math.cos(th), us = Math.sin(th);
  for (let i = 0; i < M; i++) rho[i] = c1 * c1 * s.a[i] + c2 * c2 * s.b[i] + 2 * c1 * c2 * (uc * s.cr[i] + us * s.ci[i]);
}
// keep the iso density current, then re-extract
function refreshIso() {
  if (supActive()) updateRhoSuper();
  doRemarch();
}

/* ================= CHART / CHECKS / INFO ================= */
const chart = $('chart'), chartCtx = chart.getContext('2d');
function drawChart() {
  const W = chart.width, H = chart.height;
  chartCtx.clearRect(0, 0, W, H);
  chartCtx.strokeStyle = '#22304e'; chartCtx.strokeRect(0.5, 0.5, W - 1, H - 1);
  const R = grid.R;
  const c1 = amp1(), c2 = amp2();
  // radial distribution 4 pi r^2 R^2(r), incoherent sum for superpositions
  const f = r => c1 * c1 * 4 * Math.PI * r * r * eig1.Rfun(r) * eig1.Rfun(r)
    + (supActive() ? c2 * c2 * 4 * Math.PI * r * r * eig2.Rfun(r) * eig2.Rfun(r) : 0);
  let mx = 0; const pts = [];
  for (let i = 0; i <= W - 10; i++) {
    const r = R * 0.98 * i / (W - 12);
    const v = f(r); if (v > mx) mx = v; pts.push(v);
  }
  mx = Math.max(mx, 1e-12);
  chartCtx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const x = 5 + i, y = H - 6 - pts[i] / mx * (H - 14);
    i ? chartCtx.lineTo(x, y) : chartCtx.moveTo(x, y);
  }
  chartCtx.strokeStyle = state.supOn ? '#ff5ca8' : '#59d6ff'; chartCtx.lineWidth = 1.5; chartCtx.stroke();
  chartCtx.lineTo(W - 7, H - 4); chartCtx.lineTo(5, H - 4); chartCtx.closePath();
  chartCtx.fillStyle = state.supOn ? 'rgba(255,92,168,.12)' : 'rgba(89,214,255,.12)'; chartCtx.fill();
  chartCtx.fillStyle = '#66789a'; chartCtx.font = '9px monospace';
  chartCtx.fillText('0', 4, H - 0.5);
  chartCtx.fillText(`${R * 0.98 | 0} a\u2080`, W - 24, H - 0.5);
}

// midpoint-grid angular integrals over the sphere
const ANG_PHI = 360, ANG_THETA = 180;
function sphereIntegral(fn) { // fn(theta, phi) -> scalar
  let sum = 0;
  for (let i = 0; i < ANG_PHI; i++)
    for (let j = 0; j < ANG_THETA; j++) {
      const th = Math.PI * (j + 0.5) / ANG_THETA, ph = 2 * Math.PI * i / ANG_PHI;
      sum += fn(th, ph) * Math.sin(th);
    }
  return sum * (Math.PI / ANG_THETA) * (2 * Math.PI / ANG_PHI); // dtheta * dphi
}
// integral |Y_l^m|^2 dOmega — should be 1 for normalized harmonics
function angNorm(orb) {
  const Y = [0, 0];
  return sphereIntegral((th, ph) => {
    spharm(orb.l, orb.m, Math.cos(th), ph, Y);
    return Y[0] * Y[0] + Y[1] * Y[1];
  });
}
// <Y1|Y2> over the sphere — ~0 for different quantum numbers
function angularOverlap(o1, o2) {
  const Y1 = [0, 0], Y2 = [0, 0];
  return sphereIntegral((th, ph) => {
    spharm(o1.l, o1.m, Math.cos(th), ph, Y1);
    spharm(o2.l, o2.m, Math.cos(th), ph, Y2);
    return Y1[0] * Y2[0] + Y1[1] * Y2[1];
  });
}
// numerical sanity readout under the panel: norm, orthogonality, <r>
function updateChecks() {
  // radial trapezoid integrals out to 1.4 R (endpoints halved)
  const M = 800, dr = grid.R * 1.4 / M;
  let normR = 0, rMoment = 0;
  for (let i = 0; i <= M; i++) {
    const r = dr * i;
    const w = (i === 0 || i === M) ? 0.5 : 1;
    const v = eig1.Rfun(r);
    normR += v * v * r * r * w;
    rMoment += v * v * r * r * r * w; // extra factor r for <r>
  }
  normR *= dr; rMoment *= dr;
  const nP = normR * angNorm(state.orb);
  const okMark = '<span class="ok">\u2713</span>';
  let html = `\u222b|\u03c8|\u00b2 d\u00b3r = ${nP.toFixed(3)} ${Math.abs(nP - 1) < 0.02 ? okMark : ''}<br>`;
  if (state.supOn) {
    const ov = angularOverlap(state.orb, state.orb2);
    html += `\u27e8\u03c8\u2081|\u03c8\u2082\u27e9 = ${ov.toFixed(4)} ${Math.abs(ov) < 0.02 ? okMark : ''}<br>`;
  }
  let rE;
  if (state.model === 'h') {
    const a = 1 / state.z, o = state.orb;
    rE = a * 0.5 * (3 * o.n * o.n - o.l * (o.l + 1)); // analytic hydrogenic <r>
  } else {
    rE = rMoment / normR; // <r> = int r^3 R^2 dr / int r^2 R^2 dr
  }
  html += `\u27e8r\u27e9 = ${rE.toFixed(2)} a\u2080`;
  $('checks').innerHTML = html;
}

function fmtOrb(o) { return `${o.n}${LETTERS[o.l]}${o.l ? ` (m = ${o.m})` : ''}`; }
function updateInfo() {
  const z = state.z, sym = elByZ(z)[1]; // ELEMENTS entry: [Z, symbol, config]
  const ion = state.model === 'h' && z > 1 ? `${sym}<sup>${z - 1}+</sup>` : sym;
  $('tBig').innerHTML = `${ion} <i>${fmtOrb(state.orb)}</i>${state.supOn ? ` <i style="color:var(--mg)">\u2295 ${fmtOrb(state.orb2)}</i>` : ''}`;

  const a1 = amp1(), a2 = amp2();
  const sup = supActive();
  let sub = `E\u2081 = ${eig1.E.toFixed(3)} eV`;
  if (sup) {
    const dE = eig2.E - eig1.E;
    const period = Math.abs(dE) < 1e-6 ? '\u221e (degenerate)' : `${(PLANCK_H_EVFS / Math.abs(dE)).toFixed(2)} fs`;
    sub += ` \u00b7 E\u2082 = ${eig2.E.toFixed(3)} eV \u00b7 \u0394E = ${dE.toFixed(3)} eV \u00b7 T = ${period}`;
    sub += ` \u00b7 c\u2081=${a1.toFixed(2)} c\u2082=${a2.toFixed(2)}`;
  }
  $('tSub').innerHTML = sub;

  const ze = zeffOf(state.orb);
  let mi;
  if (state.model === 'h') {
    mi = `<b>one electron, nucleus Z = ${z}</b><br>a = a\u2080/Z = ${(1 / z).toFixed(3)} a\u2080 \u00b7 E = \u221213.6\u00b7Z\u00b2/n\u00b2 eV`;
  } else {
    const conf = elByZ(z)[2].map(e => `${e[0]}${LETTERS[e[1]]}${e[2]}`).join(' ');
    mi = `<b>multi-electron (${z} e\u207b)</b> \u00b7 config ${conf}<br>Z_eff(${state.orb.n}${LETTERS[state.orb.l]}) = ${ze.toFixed(2)} \u00b7 \u03b6 = ${(ze / nStar(state.orb.n)).toFixed(2)} a\u2080\u207b\u00b9`;
    if (state.supOn) mi += `<br>Z_eff(${state.orb2.n}${LETTERS[state.orb2.l]}) = ${zeffOf(state.orb2).toFixed(2)}`;
  }
  $('modelInfo').innerHTML = mi;

  const dE = sup ? Math.abs(eig2.E - eig1.E) : 0;
  $('supInfo').innerHTML = sup
    ? (dE < 1e-6 ? '\u0394E = 0 \u2014 degenerate pair: static shape, \u03c6\u2080 still tilts lobes.'
      : `\u0394E = ${dE.toFixed(2)} eV \u2192 beat period ${(PLANCK_H_EVFS / dE).toFixed(2)} fs`)
    : 'off \u2014 select n\u2082 l\u2082 to mix a second orbital';
}

/* ================= UI WIRING ================= */
const elSel = $('el');
for (const [z, sym] of ELEMENTS) {
  const opt = document.createElement('option');
  opt.value = z; opt.textContent = `${sym} \u00b7 Z=${z}`;
  elSel.appendChild(opt);
}
// element ids belonging to orbital selector 1 / 2
const ORB_UI = {
  1: { nSlider: 'n1', nVal: 'n1v', lBox: 'l1b', mSlider: 'm1', mVal: 'm1v' },
  2: { nSlider: 'n2', nVal: 'n2v', lBox: 'l2b', mSlider: 'm2', mVal: 'm2v' }
};
function buildLButtons(box, n, activeL, onPick) {
  box.innerHTML = '';
  for (let l = 0; l < LETTERS.length; l++) {
    const b = document.createElement('button');
    b.textContent = LETTERS[l];
    b.disabled = l >= n; // l must stay below n
    b.className = l === activeL ? 'on' : '';
    b.onclick = () => onPick(l);
    box.appendChild(b);
  }
}
// clamp the m slider to [-l, l] and disable it for l = 0
function clampMSlider(slider, l, out) {
  slider.min = -l; slider.max = l;
  slider.disabled = l === 0;
  slider.value = Math.max(-l, Math.min(l, +slider.value));
  out.textContent = slider.value;
}
function refreshOrb(which) {
  const o = which === 1 ? state.orb : state.orb2;
  const ui = ORB_UI[which];
  if (o.l >= o.n) o.l = o.n - 1; // n may have shrunk below l + 1
  o.m = Math.max(-o.l, Math.min(o.l, o.m));
  $(ui.nSlider).value = o.n;
  $(ui.nVal).textContent = o.n;
  buildLButtons($(ui.lBox), o.n, o.l, l => {
    o.l = l;
    o.m = Math.max(-l, Math.min(l, o.m));
    $(ui.mSlider).value = o.m;
    clampMSlider($(ui.mSlider), l, $(ui.mVal));
    scheduleRebuild();
  });
  clampMSlider($(ui.mSlider), o.l, $(ui.mVal));
}

let rebuildPending = false;
function scheduleRebuild() {
  if (rebuildPending) return;
  rebuildPending = true;
  // small delay lets the busy overlay paint before the synchronous build blocks
  setTimeout(() => { rebuildPending = false; rebuild(); }, 20);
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
$('qsel').onchange = e => {
  state.quality = e.target.value;
  if (state.quality !== 'auto') state.qLevel = QUALITY_ORDER.indexOf(state.quality);
  scheduleRebuild();
};
$('n1').oninput = e => { state.orb.n = +e.target.value; refreshOrb(1); scheduleRebuild(); };
$('m1').oninput = e => { state.orb.m = +e.target.value; $('m1v').textContent = state.orb.m; scheduleRebuild(); };
$('n2').oninput = e => { state.orb2.n = +e.target.value; refreshOrb(2); scheduleRebuild(); };
$('m2').oninput = e => { state.orb2.m = +e.target.value; $('m2v').textContent = state.orb2.m; scheduleRebuild(); };
$('sup').onchange = e => {
  state.supOn = e.target.checked;
  $('supInfo').style.opacity = state.supOn ? 1 : .45;
  scheduleRebuild();
};
$('mix').oninput = e => {
  state.mix = +e.target.value / 100;
  $('mixv').textContent = state.mix.toFixed(2);
  syncSuperUniforms();
  if (!supActive()) return;
  resampleParticles();
  if (state.dIso) refreshIso();
  updateInfo(); // c1/c2 readout follows the slider
};
$('ph0').oninput = e => {
  state.phi0 = +e.target.value * Math.PI / 180;
  $('ph0v').textContent = e.target.value + '\u00b0';
  if (!supActive()) return;
  updatePhaseUniforms(); // so a paused view reacts immediately
  if (state.dPts) resampleParticles();
  if (state.dIso) refreshIso();
};
$('dvol').onchange = e => { state.dVol = e.target.checked; volMesh.visible = state.dVol; };
$('dpts').onchange = e => { state.dPts = e.target.checked; points.visible = state.dPts; };
$('diso').onchange = e => { state.dIso = e.target.checked; refreshIso(); };
$('autor').onchange = e => { controls.autoRotate = e.target.checked; };
$('sBright').oninput = e => { state.bright = +e.target.value / 100; volMat.uniforms.uExposure.value = state.bright; $('sBrightv').textContent = state.bright.toFixed(2); };
$('sAbsorb').oninput = e => { state.absorb = +e.target.value / 100; volMat.uniforms.uAbsorb.value = state.absorb; $('sAbsorbv').textContent = state.absorb.toFixed(2); };
$('sContrast').oninput = e => { state.contrast = +e.target.value / 100; volMat.uniforms.uContrast.value = state.contrast; $('sContrastv').textContent = state.contrast.toFixed(2); };
$('sIso').oninput = e => { state.isoLevel = +e.target.value / 100; $('sIsov').textContent = e.target.value + '%'; doRemarch(); };
$('sPcnt').oninput = e => { state.pCount = +e.target.value; $('sPcntv').textContent = state.pCount / 1000 + 'k'; resampleParticles(); };
$('play').onclick = () => {
  state.playing = !state.playing;
  $('play').textContent = state.playing ? '\u275a\u275a pause' : '\u25b6 play';
};
$('reset').onclick = () => {
  state.t = 0;
  updatePhaseUniforms();
  $('tOut').textContent = 't = 0.00 fs';
  if (supActive()) { resampleParticles(); refreshIso(); }
};
$('sSpeed').oninput = e => { state.speed = +e.target.value / 100; $('sSpeedv').textContent = state.speed.toFixed(2) + ' fs'; };

// mirror the HTML slider defaults into the value labels
$('sIsov').textContent = '4%'; $('sBrightv').textContent = '1.70'; $('sAbsorbv').textContent = '2.60';
$('sContrastv').textContent = '0.55'; $('sPcntv').textContent = '30k'; $('sSpeedv').textContent = '0.25 fs';
$('supInfo').style.opacity = .45;
$('n1v').textContent = state.orb.n; $('n2v').textContent = state.orb2.n;

/* ================= MAIN LOOP ================= */
let lastNow = performance.now(), fpsEMA = 60, frame = 0, autoTimer = 0, isoThrottle = 0;
const _invCam = new THREE.Matrix4(), _invVP = new THREE.Matrix4();

// push the current time's phases into the volume + particle shaders
function updatePhaseUniforms() {
  const cycles = -eig1.E * INV_HBAR_EVFS * state.t / (2 * Math.PI); // global phase, in cycles
  volMat.uniforms.uPhase.value = cycles;
  pMat.uniforms.uPhase.value = cycles;
  pMat.uniforms.uTime.value = state.t * INV_HBAR_EVFS * 1e-3; // particle twinkle
  if (supActive()) {
    const th = currentTheta();
    volMat.uniforms.uCos.value = Math.cos(th);
    volMat.uniforms.uSin.value = Math.sin(th);
  }
}

function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min(0.1, (now - lastNow) / 1000); lastNow = now;
  fpsEMA += (1 / Math.max(dt, 1e-4) - fpsEMA) * 0.05;
  controls.update();
  if (state.playing) {
    state.t += state.speed;
    updatePhaseUniforms();
    if (supActive()) {
      if (state.dPts) resampleParticles();
      if (state.dIso) {
        updateRhoSuper();
        isoThrottle++; // re-march every frame, or every other frame when slow
        if (isoThrottle >= (fpsEMA < 40 ? 2 : 1)) { isoThrottle = 0; doRemarch(); }
      }
    }
    $('tOut').textContent = `t = ${state.t.toFixed(2)} fs`;
  }
  // the raymarcher needs the inverse view-projection every frame
  camera.updateMatrixWorld();
  _invCam.copy(camera.matrixWorld).invert();
  _invVP.copy(camera.projectionMatrix).multiply(_invCam).invert();
  volMat.uniforms.uInvVP.value.copy(_invVP);
  renderer.render(scene, camera);

  frame++;
  if (frame % 45 === 0) {
    $('status').innerHTML = `<span class="ok">WebGL2 \u2713</span> \u00b7 ${grid ? grid.N : ''}\u00b3 grid \u00b7 ${Math.round(fpsEMA)} fps${state.supOn ? ' \u00b7 \u03c8 = superposition' : ''}`;
    if (state.quality === 'auto') {
      autoTimer += Math.round(fpsEMA); // ~3 s of sustained fps before stepping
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
requestAnimationFrame(tick);
