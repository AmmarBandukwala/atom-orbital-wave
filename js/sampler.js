/* sampler.js — exact |psi|^2 sampling from a 3D density grid.

   buildCDF() turns a density grid into a 2D prefix sum over the flattened
   grid: rows of length N, rows flattened across slabs (row index = z*N + y).
   sampleCDF() then inverts the marginals with three binary searches (z slab,
   then y row inside the slab, then x inside the row), so each cell is drawn
   with probability proportional to its density. */

export function buildCDF(dens, N) {
  const M = N * N * N;
  const cum = new Float32Array(M); // 2D prefix over (flattened row, x)
  for (let z = 0; z < N; z++)
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        const i = (z * N + y) * N + x;
        const left = x > 0 ? cum[i - 1] : 0;
        const above = (y > 0 || z > 0) ? cum[i - N] : 0;
        const diag = (x > 0 && (y > 0 || z > 0)) ? cum[i - N - 1] : 0;
        cum[i] = dens[i] + left + above - diag;
      }
  const total = cum[M - 1] || 1; // guard against an all-zero grid
  for (let i = 0; i < M; i++) cum[i] /= total;

  // marginal mass of each z slab + its running sum (a CDF over z)
  const slabMass = new Float32Array(N), slabCum = new Float32Array(N);
  let acc = 0;
  for (let z = 0; z < N; z++) {
    const slabEnd = cum[(z * N + N - 1) * N + N - 1];
    const prevEnd = z > 0 ? cum[((z - 1) * N + N - 1) * N + N - 1] : 0;
    slabMass[z] = slabEnd - prevEnd;
    acc += slabMass[z];
    slabCum[z] = acc;
  }
  return { cum, slabMass, slabCum, N };
}

// smallest index with arr[i] >= target (arr must be non-decreasing)
function lowerBound(arr, target) {
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < target) lo = mid + 1; else hi = mid;
  }
  return lo;
}

// cumulative mass over rows 0..y within slab z (a CDF over y)
function rowMargin(cdf, z, y) {
  const i = (z * cdf.N + y) * cdf.N + cdf.N - 1; // last cell of row (z, y)
  return z > 0 ? cdf.cum[i] - cdf.cum[i - (y + 1) * cdf.N] : cdf.cum[i];
}

// mass of the single row (z, y)
function rowMass(cdf, z, y) {
  const m = rowMargin(cdf, z, y);
  return y > 0 ? m - rowMargin(cdf, z, y - 1) : m;
}

// cumulative mass over cells 0..x within row (z, y) (a CDF over x)
function cellMargin(cdf, z, y, x) {
  const i = (z * cdf.N + y) * cdf.N + x;
  return (y > 0 || z > 0) ? cdf.cum[i] - cdf.cum[i - cdf.N] : cdf.cum[i];
}

// Draws one |psi|^2 sample from three uniform inputs z, y, x in [0, 1).
// Returns the chosen cell [zCell, yCell, xCell]; falls back to the grid
// center if the slab has (numerically) zero mass.
export function sampleCDF(cdf, z, y, x) {
  const N = cdf.N;
  const zCell = lowerBound(cdf.slabCum, z * cdf.slabCum[N - 1]);
  const slab = cdf.slabMass[zCell];
  if (slab <= 0) return [N >> 1, N >> 1, N >> 1];

  let lo = 0, hi = N - 1; // binary search the y marginal inside the slab
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rowMargin(cdf, zCell, mid) < y * slab) lo = mid + 1; else hi = mid;
  }
  const yCell = lo;

  let xLo = 0, xHi = N - 1; // binary search the x marginal inside the row
  while (xLo < xHi) {
    const mid = (xLo + xHi) >> 1;
    if (cellMargin(cdf, zCell, yCell, mid) < x * rowMass(cdf, zCell, yCell)) xLo = mid + 1; else xHi = mid;
  }
  return [zCell, yCell, xLo];
}
