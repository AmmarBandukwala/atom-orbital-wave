/* sampler.js — prefix-sum CDF over a 3D density grid + exact |psi|^2 sampling.
   buildCDF's prefix is over flattened (z,y) rows: c[i] = mass of all prior slabs
   + rows <= y in slab z, cumulative over x. All samplers take the cdf object as arg. */

export function buildCDF(dens, N) {
  const M = N * N * N, c = new Float32Array(M);
  for (let z = 0; z < N; z++)for (let y = 0; y < N; y++)for (let x = 0; x < N; x++) {
    const i = (z * N + y) * N + x;
    const l = x ? c[i - 1] : 0, bl = (y > 0 || z > 0) ? c[i - N] : 0, d = (x > 0 && (y > 0 || z > 0)) ? c[i - N - 1] : 0;
    c[i] = dens[i] + l + bl - d;
  }
  const total = c[M - 1] || 1; for (let i = 0; i < M; i++) c[i] /= total;
  const sm = new Float32Array(N), sc = new Float32Array(N); let acc = 0;
  for (let z = 0; z < N; z++) { const pe = c[(z * N + N - 1) * N + N - 1]; const pb = z ? c[((z - 1) * N + N - 1) * N + N - 1] : 0; sm[z] = pe - pb; acc += sm[z]; sc[z] = acc; }
  return { c, sm, sc, N };
}
function bsearch(arr, target) { let lo = 0, hi = arr.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < target) lo = mid + 1; else hi = mid; } return lo; }
function marginY(cdf, z, y) {
  const c = cdf.c, N = cdf.N; // cumulative mass over y within slab z (a CDF)
  const i = (z * N + y) * N + N - 1;
  return z > 0 ? c[i] - c[i - (y + 1) * N] : c[i];
}
function ycMass(cdf, z, y) { const m = marginY(cdf, z, y); return y > 0 ? m - marginY(cdf, z, y - 1) : m; } // single row (z,y) mass
function marginX(cdf, z, y, x) {
  const c = cdf.c, N = cdf.N; // cumulative mass over x within row (z,y) (a CDF)
  const i = (z * N + y) * N + x;
  return (y > 0 || z > 0) ? c[i] - c[i - N] : c[i];
} // c is a 2D prefix over (flattened row, x): row CDF = c[r,x]-c[r-1,x]
// draws one |psi|^2 sample for uniform inputs z,y,x in [0,1); returns [zc,yc,xl] cell
export function sampleCDF(cdf, z, y, x) {
  const N = cdf.N;
  let zc = bsearch(cdf.sc, z * cdf.sc[N - 1]);
  const sm = cdf.sm[zc]; if (sm <= 0) return [N >> 1, N >> 1, N >> 1];
  let lo = 0, hi = N - 1; // y margin search
  while (lo < hi) { const mid = (lo + hi) >> 1; const m = marginY(cdf, zc, mid); if (m < y * sm) lo = mid + 1; else hi = mid; }
  const yc = lo;
  let xl = 0, xh = N - 1;
  while (xl < xh) { const mid = (xl + xh) >> 1; const m = marginX(cdf, zc, yc, mid); if (m < x * ycMass(cdf, zc, yc)) xl = mid + 1; else xh = mid; }
  return [zc, yc, xl];
}
