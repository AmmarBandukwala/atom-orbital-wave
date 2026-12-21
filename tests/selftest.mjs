/* tests/selftest.mjs — headless numerical checks for the DOM-free modules.
   Run with: node tests/selftest.mjs  (exit code 0 = all pass) */
import { logGamma, assocLaguerre, spharm, Rhydro, Rslater, slaterZeff, elByZ, nStar } from '../js/physics.js';
import { buildCDF, sampleCDF } from '../js/sampler.js';
import { marchIso } from '../js/marching.js';

let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  (' + detail + ')' : ''}`);
  if (!ok) failures++;
}
const near = (a, b, tol) => Math.abs(a - b) <= tol;

/* ---------- physics.js ---------- */

// Lanczos g=7 is accurate to ~1e-8 absolute in our argument range
check('logGamma(5) = ln 24', near(logGamma(5), Math.log(24), 1e-7));
check('logGamma(0.5) = ln sqrt(pi)', near(logGamma(0.5), 0.5 * Math.log(Math.PI), 1e-7));
// generalized Laguerre against an independently computed recurrence
{
  const x = 1.7, L1 = 2 - x, L2 = ((3 + 1 - x) * L1 - 2) / 2; // L_1^1 = 2-x; L_2^1 by recurrence
  check('assocLaguerre(2,1,x) matches recurrence', near(assocLaguerre(2, 1, x), L2, 1e-12));
}

// ∫|Y_l^m|^2 dOmega = 1 (midpoint grid on the sphere)
{
  const PHI = 720, TH = 360, Y = [0, 0];
  const angNorm = (l, m) => {
    let s = 0;
    for (let i = 0; i < PHI; i++)
      for (let j = 0; j < TH; j++) {
        const th = Math.PI * (j + 0.5) / TH, ph = 2 * Math.PI * i / PHI;
        spharm(l, m, Math.cos(th), ph, Y);
        s += (Y[0] * Y[0] + Y[1] * Y[1]) * Math.sin(th);
      }
    return s * (Math.PI / TH) * (2 * Math.PI / PHI);
  };
  for (const [l, m] of [[0, 0], [1, 0], [1, -1], [2, 1], [3, -2], [4, 3]])
    check(`∫|Y_${l}^${m}|² dΩ = 1`, near(angNorm(l, m), 1, 3e-3), angNorm(l, m).toFixed(5));
  // orthogonality spot-check: <Y_1^0 | Y_2^0> = 0
  let ov = 0;
  for (let i = 0; i < PHI; i++)
    for (let j = 0; j < TH; j++) {
      const th = Math.PI * (j + 0.5) / TH, ph = 2 * Math.PI * i / PHI;
      const A = [0, 0], B = [0, 0];
      spharm(1, 0, Math.cos(th), ph, A); spharm(2, 0, Math.cos(th), ph, B);
      ov += (A[0] * B[0] + A[1] * B[1]) * Math.sin(th);
    }
  ov *= (Math.PI / TH) * (2 * Math.PI / PHI);
  check('<Y_1^0|Y_2^0> = 0', near(ov, 0, 3e-3), ov.toFixed(5));
}

// hydrogenic radial normalization ∫R²r²dr = 1 (trapezoid, generous domain)
for (const [n, l, Z] of [[1, 0, 1], [2, 1, 1], [3, 2, 1], [4, 0, 2], [3, 1, 3]]) {
  const M = 6000, R = 1.5 * 0.5 * (3 * n * n) / Z * 4;
  let s = 0;
  for (let i = 0; i <= M; i++) {
    const r = R * i / M, w = (i === 0 || i === M) ? 0.5 : 1;
    const v = Rhydro(n, l, r, 1 / Z);
    s += v * v * r * r * w;
  }
  check(`∫R_${n}${l}² r² dr = 1 (Z=${Z})`, near(s * R / M, 1, 5e-3), (s * R / M).toFixed(5));
}

// Slater radial normalization ∫R²r²dr = 1
for (const [l, zeta] of [[0, 1], [1, 1.625], [2, 2.2], [3, 1.1]]) {
  const M = 6000, R = 30 / zeta;
  let s = 0;
  for (let i = 0; i <= M; i++) {
    const r = R * i / M, w = (i === 0 || i === M) ? 0.5 : 1;
    const v = Rslater(l, r, zeta);
    s += v * v * r * r * w;
  }
  check(`Slater ∫R_l² r² dr = 1 (l=${l}, ζ=${zeta})`, near(s * R / M, 1, 5e-3), (s * R / M).toFixed(5));
}

// Slater Z_eff sanity anchors
check('Zeff C 2p = 3.25', near(slaterZeff(6, elByZ(6)[2], 2, 1), 3.25, 1e-9));
check('Zeff K 4s = 2.20', near(slaterZeff(19, elByZ(19)[2], 4, 0), 2.20, 1e-9));
check('Zeff Sc 3d = 3.00', near(slaterZeff(21, elByZ(21)[2], 3, 2), 3.00, 1e-9));
check('Zeff Fe 3d = 6.25', near(slaterZeff(26, elByZ(26)[2], 3, 2), 6.25, 1e-9));
check('Zeff H 1s = 1.00 (no other electrons)', near(slaterZeff(1, elByZ(1)[2], 1, 0), 1.00, 1e-9));
check('nStar(4) = 3.7', nStar(4) === 3.7);

/* ---------- sampler.js ---------- */
{
  // density = Gaussian bump at the grid center (no edge truncation bias);
  // sampled cell means must land on the bump center
  const N = 16;
  const dens = new Float32Array(N * N * N);
  const c = [8, 8, 8];
  for (let z = 0; z < N; z++)
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++)
        dens[(z * N + y) * N + x] = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 4);
  const cdf = buildCDF(dens, N);
  check('CDF total = 1', near(cdf.cum[N * N * N - 1], 1, 1e-5));
  let mx = 0, my = 0, mz = 0; const NS = 40000;
  for (let i = 0; i < NS; i++) {
    const [cz, cy, cx] = sampleCDF(cdf, Math.random(), Math.random(), Math.random());
    mx += cx; my += cy; mz += cz;
  }
  mx /= NS; my /= NS; mz /= NS;
  check('sampled mean x ≈ bump x', near(mx, c[0], 0.5), mx.toFixed(3));
  check('sampled mean y ≈ bump y', near(my, c[1], 0.5), my.toFixed(3));
  check('sampled mean z ≈ bump z', near(mz, c[2], 0.5), mz.toFixed(3));
}

/* ---------- marching.js ---------- */
{
  // Gaussian field: the iso surface is a sphere of radius sigma*sqrt(2 ln(1/iso))
  const wN = 32, R = 4, sigma = 1.2, iso = 0.3;
  const r0 = sigma * Math.sqrt(2 * Math.log(1 / iso));
  const field = new Float32Array(wN * wN * wN);
  for (let iz = 0; iz < wN; iz++)
    for (let iy = 0; iy < wN; iy++)
      for (let ix = 0; ix < wN; ix++) {
        const x = (2 * ix / wN - 1) * R, y = (2 * iy / wN - 1) * R, z = (2 * iz / wN - 1) * R;
        field[(iz * wN + iy) * wN + ix] = Math.exp(-(x * x + y * y + z * z) / (2 * sigma * sigma));
      }
  const CAP = 200000;
  const P = new Float32Array(CAP * 3), Nm = new Float32Array(CAP * 3);
  const v = marchIso(field, wN, R, iso, P, Nm, CAP);
  let nan = 0, rMin = Infinity, rMax = -Infinity;
  for (let i = 0; i < v; i++) {
    const r = Math.hypot(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]);
    if (!Number.isFinite(r)) { nan++; continue; }
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
  }
  check('iso: emits triangles', v > 1000 && v % 3 === 0, `${v} verts`);
  check('iso: no NaN vertices', nan === 0);
  check('iso: vertices on the analytic sphere', rMin > r0 - 0.15 && rMax < r0 + 0.15,
    `r∈[${rMin.toFixed(3)}, ${rMax.toFixed(3)}] vs ${r0.toFixed(3)}`);
  // normals should be unit length
  let badN = 0;
  for (let i = 0; i < v; i++) {
    const nl = Math.hypot(Nm[i * 3], Nm[i * 3 + 1], Nm[i * 3 + 2]);
    if (!near(nl, 1, 1e-4)) badN++;
  }
  check('iso: unit normals', badN === 0);
}

console.log(failures ? `\n${failures} check(s) FAILED` : '\nAll checks passed.');
process.exit(failures ? 1 : 0);
