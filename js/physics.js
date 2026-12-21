/* physics.js — pure quantum-mechanics core (no DOM, no three.js).

   Hydrogenic + Slater radial functions, complex spherical harmonics
   (Condon-Shortley phase), element data and Slater's shielding rules.
   Units: lengths in Bohr radii (a0), energies in eV, zeta in a0^-1. */

/* ---------- special functions ---------- */

// ln Gamma(z) via the Lanczos approximation (g = 7, n = 9 coefficients).
export function logGamma(z) {
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  const COEFF = [0.99999999999980993, 676.5203686603313, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  let x = COEFF[0];
  for (let i = 1; i < COEFF.length; i++) x += COEFF[i] / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

// Generalized Laguerre polynomial L_k^alpha(x), three-term recurrence.
export function assocLaguerre(k, alpha, x) {
  if (k === 0) return 1;
  let prev = 1;            // L_0
  let curr = 1 + alpha - x; // L_1
  if (k === 1) return curr;
  for (let i = 1; i < k; i++) {
    const next = ((2 * i + 1 + alpha - x) * curr - (i + alpha) * prev) / (i + 1);
    prev = curr; curr = next;
  }
  return curr;
}

/* ---------- angular part ---------- */

// Complex spherical harmonic Y_l^m (Condon-Shortley phase, orthonormal on the
// unit sphere). Writes [re, im] into `out`. `cosT` = cos(theta), `phi` = azimuth.
export function spharm(l, m, cosT, phi, out) {
  const absM = Math.abs(m);
  const x = Math.min(1, Math.max(-1, cosT));
  let plm; // associated Legendre P_l^{|m|}(x), without the normalization factor
  if (absM === 0) {
    // plain Legendre polynomials P_l(x)
    if (l === 0) plm = 1;
    else {
      let prev = 1, curr = x; // P_0, P_1
      if (l === 1) plm = curr;
      else {
        for (let n = 2; n <= l; n++) {
          const next = ((2 * n - 1) * x * curr - (n - 1) * prev) / n;
          prev = curr; curr = next;
        }
        plm = curr;
      }
    }
  } else {
    // start from P_m^m = (-1)^m (2m-1)!! (1-x^2)^{m/2}, then recur in l
    const sin2 = Math.max(0, 1 - x * x);
    plm = Math.pow(sin2, absM / 2) * (absM % 2 ? -1 : 1);
    for (let i = 1; i <= absM; i++) plm *= (2 * i - 1);
    if (l !== absM) {
      let prev = plm, curr = x * (2 * absM + 1) * prev; // P_m^m, P_{m+1}^m
      if (l === absM + 1) plm = curr;
      else {
        for (let n = absM + 2; n <= l; n++) {
          const next = ((2 * n - 1) * x * curr - (n + absM - 1) * prev) / (n - absM);
          prev = curr; curr = next;
        }
        plm = curr;
      }
    }
  }
  const norm = Math.exp(0.5 * (Math.log((2 * l + 1) / (4 * Math.PI))
    + logGamma(l - absM + 1) - logGamma(l + absM + 1)));
  const mPhi = m * phi;
  out[0] = norm * plm * Math.cos(mPhi);
  out[1] = norm * plm * Math.sin(mPhi);
  // negative m: Y_l^{-m} = (-1)^m * conj(Y_l^{m})
  if (m < 0) {
    const sign = absM % 2 ? -1 : 1;
    out[0] *= sign; out[1] *= -sign;
  }
}

/* ---------- radial parts ---------- */

// Exact hydrogenic radial function R_nl(r); `a` = a0/Z (Bohr radius / charge).
export function Rhydro(n, l, r, a) {
  const x = 2 * r / (n * a);
  const lag = assocLaguerre(n - l - 1, 2 * l + 1, x);
  const logNorm = 0.5 * (3 * Math.log(2 / (n * a)) + logGamma(n - l)
    - Math.log(2 * n) - logGamma(n + l + 1));
  let v = Math.exp(logNorm - 0.5 * x);
  if (l > 0) v *= Math.pow(x, l);
  return v * lag;
}

// Slater-type radial R_nl(r) = N r^l e^{-zeta r}, normalized against our
// Y_l^m convention: N = (2 zeta)^{l+3/2} / sqrt((2l+2)!).
export function Rslater(l, r, zeta) {
  const logNorm = 0.5 * ((2 * l + 3) * Math.log(2 * zeta) - logGamma(2 * l + 3));
  let v = Math.exp(logNorm - zeta * r);
  if (l > 0) v *= Math.pow(r, l);
  return v;
}

// Slater's effective principal quantum number n* (used for the orbital
// exponent zeta = Zeff/n* and the energy -13.6 (Zeff/n*)^2 eV).
// n = 1..6 are Slater's published values; n = 7, 8 are linear extrapolations
// (the UI allows them for exploration beyond the real valence shells).
export const N_STAR = { 1: 1, 2: 2, 3: 3, 4: 3.7, 5: 4.0, 6: 4.2, 7: 4.4, 8: 4.5 };
export const nStar = n => N_STAR[n] ?? n;

/* ---------- element data ---------- */

export const LETTERS = ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'j'];

// Ground-state configurations for Z = 1..36 as [Z, symbol, [[n, l, electrons], ...]].
// Cr and Cu use their real (exceptional) configurations.
export const ELEMENTS = [
  [1, "H", [[1, 0, 1]]],
  [2, "He", [[1, 0, 2]]],
  [3, "Li", [[1, 0, 2], [2, 0, 1]]],
  [4, "Be", [[1, 0, 2], [2, 0, 2]]],
  [5, "B", [[1, 0, 2], [2, 0, 2], [2, 1, 1]]],
  [6, "C", [[1, 0, 2], [2, 0, 2], [2, 1, 2]]],
  [7, "N", [[1, 0, 2], [2, 0, 2], [2, 1, 3]]],
  [8, "O", [[1, 0, 2], [2, 0, 2], [2, 1, 4]]],
  [9, "F", [[1, 0, 2], [2, 0, 2], [2, 1, 5]]],
  [10, "Ne", [[1, 0, 2], [2, 0, 2], [2, 1, 6]]],
  [11, "Na", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 1]]],
  [12, "Mg", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2]]],
  [13, "Al", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 1]]],
  [14, "Si", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 2]]],
  [15, "P", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 3]]],
  [16, "S", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 4]]],
  [17, "Cl", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 5]]],
  [18, "Ar", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6]]],
  [19, "K", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [4, 0, 1]]],
  [20, "Ca", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [4, 0, 2]]],
  [21, "Sc", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 1], [4, 0, 2]]],
  [22, "Ti", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 2], [4, 0, 2]]],
  [23, "V", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 3], [4, 0, 2]]],
  [24, "Cr", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 5], [4, 0, 1]]],
  [25, "Mn", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 5], [4, 0, 2]]],
  [26, "Fe", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 6], [4, 0, 2]]],
  [27, "Co", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 7], [4, 0, 2]]],
  [28, "Ni", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 8], [4, 0, 2]]],
  [29, "Cu", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 1]]],
  [30, "Zn", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2]]],
  [31, "Ga", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 1]]],
  [32, "Ge", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 2]]],
  [33, "As", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 3]]],
  [34, "Se", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 4]]],
  [35, "Br", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 5]]],
  [36, "Kr", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 6]]]
];
export const elByZ = z => ELEMENTS[z - 1];

/* ---------- Slater's rules ---------- */

// Slater group ordering: (1s)(2s,2p)(3s,3p)(3d)(4s,4p)(4d)(4f)(5s,5p)...
// s/p groups get key n, d groups n+0.5, f groups n+0.75, so numeric order of
// the keys matches the group order above.
function slaterGroup(n, l) { return l <= 1 ? n : n + (l === 2 ? 0.5 : 0.75); }

// Effective nuclear charge Z_eff = Z - S felt by one electron of subshell
// (n, l) in a neutral atom with configuration `conf` = [[n, l, count], ...]:
//   - each other electron in the same group shields 0.35 (0.30 within 1s)
//   - groups to the RIGHT of the electron's group shield nothing (0.00)
//   - for an s/p electron: the (n-1) shell shields 0.85 each, deeper shells 1.00
//   - for a d/f electron: every group to the LEFT shields 1.00 each
// Sanity anchors: C 2p -> 3.25, K 4s -> 2.20, Sc 3d -> 3.00.
export function slaterZeff(Z, conf, n, l) {
  const group = slaterGroup(n, l);
  const isSP = l <= 1;
  const sameGroupShield = group === 1 ? 0.30 : 0.35; // only the 1s group uses 0.30
  let S = 0;
  for (const [cn, cl, count] of conf) {
    const g = slaterGroup(cn, cl);
    let perElectron;
    if (g === group) perElectron = sameGroupShield;
    else if (g > group) perElectron = 0.00;
    else if (isSP && cn === n - 1) perElectron = 0.85;
    else perElectron = 1.00;
    S += count * perElectron;
  }
  // the electron itself was counted in its own group — remove its share
  if (conf.some(([cn, cl]) => slaterGroup(cn, cl) === group)) S -= sameGroupShield;
  return Math.max(0.22, Z - S); // floor keeps exotic selections numerically sane
}
