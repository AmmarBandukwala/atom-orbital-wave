/* physics.js — pure quantum-mechanics core (no DOM, no three.js).
   Hydrogenic + Slater orbitals, complex spherical harmonics, element data. */

export function logGamma(z) {
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  const C = [0.99999999999980993, 676.5203686603313, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  let x = C[0]; for (let i = 1; i < 9; i++) x += C[i] / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}
export function assocLaguerre(k, alpha, x) {
  if (k === 0) return 1;
  let lm1 = 1, lm = 1 + alpha - x;
  if (k === 1) return lm;
  for (let i = 1; i < k; i++) { const ln = ((2 * i + 1 + alpha - x) * lm - (i + alpha) * lm1) / (i + 1); lm1 = lm; lm = ln; }
  return lm;
}
// complex spherical harmonic Y_l^m (Condon–Shortley), writes [re, im] into out
export function spharm(l, m, cosT, phi, out) {
  const mm = Math.abs(m), x = Math.min(1, Math.max(-1, cosT));
  let p;
  if (mm === 0) {
    if (l === 0) p = 1;
    else {
      let pm = 1, pml = x;
      if (l === 1) p = pml;
      else { for (let n = 2; n <= l; n++) { const pn = ((2 * n - 1) * x * pml - (n - 1) * pm) / n; pm = pml; pml = pn; } p = pml; }
    }
  } else {
    const base = Math.max(0, 1 - x * x);
    p = Math.pow(base, mm / 2) * (mm % 2 ? -1 : 1);
    for (let i = 1; i <= mm; i++) p *= (2 * i - 1);
    if (l === mm) { /* p done */ }
    else {
      let pm = p, pml = x * (2 * mm + 1) * pm;
      if (l === mm + 1) p = pml;
      else { for (let n = mm + 2; n <= l; n++) { const pn = ((2 * n - 1) * x * pml - (n + mm - 1) * pm) / (n - mm); pm = pml; pml = pn; } p = pml; }
    }
  }
  const N = Math.exp(0.5 * (Math.log((2 * l + 1) / (4 * Math.PI)) + logGamma(l - mm + 1) - logGamma(l + mm + 1)));
  const mp = m * phi;
  out[0] = N * p * Math.cos(mp); out[1] = N * p * Math.sin(mp);
  if (m < 0) { const s = mm % 2 ? -1 : 1; out[0] *= s; out[1] *= -s; }
}
// hydrogenic radial R_nl (exact), a = a0/Z
export function Rhydro(n, l, r, a) {
  const x = 2 * r / (n * a);
  const L = assocLaguerre(n - l - 1, 2 * l + 1, x);
  const logN = 0.5 * (3 * Math.log(2 / (n * a)) + logGamma(n - l) - Math.log(2 * n) - logGamma(n + l + 1));
  let v = Math.exp(logN - 0.5 * x);
  if (l > 0) v *= Math.pow(x, l);
  return v * L;
}
// Slater-type radial R = N r^l e^{-zeta r}, normalized with our Y_l^m convention
export function Rslater(l, r, zeta) {
  const logN = 0.5 * ((2 * l + 3) * Math.log(2 * zeta) - logGamma(2 * l + 3));
  let v = Math.exp(logN - zeta * r);
  if (l > 0) v *= Math.pow(r, l);
  return v;
}
export const LETTERS = ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'j'];
export const ELEMENTS = [
  [1, "H", [[1, 0, 1]]], [2, "He", [[1, 0, 2]]], [3, "Li", [[1, 0, 2], [2, 0, 1]]], [4, "Be", [[1, 0, 2], [2, 0, 2]]],
  [5, "B", [[1, 0, 2], [2, 0, 2], [2, 1, 1]]], [6, "C", [[1, 0, 2], [2, 0, 2], [2, 1, 2]]], [7, "N", [[1, 0, 2], [2, 0, 2], [2, 1, 3]]],
  [8, "O", [[1, 0, 2], [2, 0, 2], [2, 1, 4]]], [9, "F", [[1, 0, 2], [2, 0, 2], [2, 1, 5]]], [10, "Ne", [[1, 0, 2], [2, 0, 2], [2, 1, 6]]],
  [11, "Na", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 1]]], [12, "Mg", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2]]],
  [13, "Al", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 1]]], [14, "Si", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 2]]],
  [15, "P", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 3]]], [16, "S", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 4]]],
  [17, "Cl", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 5]]], [18, "Ar", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6]]],
  [19, "K", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [4, 0, 1]]], [20, "Ca", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [4, 0, 2]]],
  [21, "Sc", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 1], [4, 0, 2]]], [22, "Ti", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 2], [4, 0, 2]]],
  [23, "V", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 3], [4, 0, 2]]], [24, "Cr", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 5], [4, 0, 1]]],
  [25, "Mn", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 5], [4, 0, 2]]], [26, "Fe", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 6], [4, 0, 2]]],
  [27, "Co", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 7], [4, 0, 2]]], [28, "Ni", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 8], [4, 0, 2]]],
  [29, "Cu", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 1]]], [30, "Zn", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2]]],
  [31, "Ga", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 1]]], [32, "Ge", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 2]]],
  [33, "As", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 3]]], [34, "Se", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 4]]],
  [35, "Br", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 5]]], [36, "Kr", [[1, 0, 2], [2, 0, 2], [2, 1, 6], [3, 0, 2], [3, 1, 6], [3, 2, 10], [4, 0, 2], [4, 1, 6]]]
];
export const elByZ = z => ELEMENTS[z - 1];
export function slaterZeff(Z, conf, n, l) {
  let S = 0;
  for (const [cn, cl, cnt] of conf) {
    let per;
    if (cn === n && cl === l) per = (cn === 1 && cl === 0) ? 0.30 : 0.35;
    else if (cn === n) per = (l <= 1 || cl <= 1) ? 0.35 : 1.00;
    else if (cn === n - 1) per = (l <= 1) ? 0.85 : 1.00;
    else per = 1.00;
    S += cnt * per;
  }
  const self = conf.find(e => e[0] === n && e[1] === l);
  if (self) S -= (n === 1 && l === 0) ? 0.30 : 0.35;
  return Math.max(0.22, Z - S);
}
