/* marching.js — marching-tetrahedra isosurface extraction (no three.js dependency).
   marchIso() writes non-indexed triangles + field-gradient normals into the given
   Float32Arrays and returns the emitted vertex count. */
const TSET_A = [[1, 5, 6, 4], [1, 2, 5, 3], [1, 3, 2, 4], [1, 6, 5, 3], [1, 2, 6, 3], [1, 4, 2, 3]];
const TSET_B = [[0, 1, 5, 4], [0, 3, 2, 5], [0, 4, 2, 3], [0, 5, 6, 3], [0, 6, 2, 5], [0, 4, 6, 3]];
// field: Float32Array(wN^3) on [-R,R]^3; P/Nm: vertex + normal buffers; cap: max verts
export function marchIso(field, wN, R, iso, P, Nm, cap) {
  const wp = u => (2 * u / wN - 1) * R;
  const gv = new Float32Array(8), pv = new Float32Array(24);
  const CO = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  let v = 0;
  for (let iz = 0; iz < wN - 1 && v < cap - 3; iz++)
    for (let iy = 0; iy < wN - 1 && v < cap - 3; iy++)
      for (let ix = 0; ix < wN - 1 && v < cap - 3; ix++) {
        let nb = 0;
        for (let c = 0; c < 8; c++) { const ii = ((iz + CO[c][2]) * wN + (iy + CO[c][1])) * wN + (ix + CO[c][0]); gv[c] = field[ii]; if (gv[c] < iso) nb++; }
        if (nb === 0 || nb === 8) continue;
        const tets = (gv[1] < iso) !== (gv[4] < iso) ? TSET_B : TSET_A;
        for (let t = 0; t < 6; t++) {
          const T = tets[t]; let tb = 0;
          for (let c = 0; c < 4; c++) if (gv[T[c]] < iso) tb++;
          if (tb === 0 || tb === 3) continue;
          for (let c = 0; c < 4; c++) { pv[c * 3] = wp(ix + CO[T[c]][0]); pv[c * 3 + 1] = wp(iy + CO[T[c]][1]); pv[c * 3 + 2] = wp(iz + CO[T[c]][2]); }
          let apex = -1;
          if (tb === 1) {
            for (let c = 0; c < 4; c++) if (gv[T[c]] < iso) { apex = T[c]; break; }
            for (const o of T) if (o !== apex) {
              const f = (iso - gv[apex]) / (gv[o] - gv[apex]);
              P[v * 3] = pv[apex * 3] + (pv[o * 3] - pv[apex * 3]) * f; P[v * 3 + 1] = pv[apex * 3 + 1] + (pv[o * 3 + 1] - pv[apex * 3 + 1]) * f; P[v * 3 + 2] = pv[apex * 3 + 2] + (pv[o * 3 + 2] - pv[apex * 3 + 2]) * f; v++;
            }
          }
          else {
            for (let c = 0; c < 4; c++) if (gv[T[c]] >= iso) { apex = T[c]; break; }
            for (const o of T) if (o !== apex) {
              const f = (iso - gv[o]) / (gv[apex] - gv[o]);
              P[v * 3] = pv[o * 3] + (pv[apex * 3] - pv[o * 3]) * f; P[v * 3 + 1] = pv[o * 3 + 1] + (pv[apex * 3 + 1] - pv[o * 3 + 1]) * f; P[v * 3 + 2] = pv[o * 3 + 2] + (pv[apex * 3 + 2] - pv[o * 3 + 2]) * f; v++;
            }
          }
          // normals from field gradient at each of the 3 emitted verts
          for (let c = 0; c < 3; c++) {
            const vi = v - 3 + c;
            const x = P[vi * 3] / R * 0.5 + 0.5, y = P[vi * 3 + 1] / R * 0.5 + 0.5, z = P[vi * 3 + 2] / R * 0.5 + 0.5;
            const gx = x * wN - 0.5, gy = y * wN - 0.5, gz = z * wN - 0.5;
            const g = (ox, oy, oz) => {
              const i = (((gz + oz) | 0) * wN + ((gy + oy) | 0)) * wN + ((gx + ox) | 0);
              const i2 = Math.min(Math.max(i, 0), wN * wN * wN - 1); return field[i2];
            };
            let nx = g(1, 0, 0) - g(-1, 0, 0), ny = g(0, 1, 0) - g(0, -1, 0), nz = g(0, 0, 1) - g(0, 0, -1);
            const nl = Math.hypot(nx, ny, nz) || 1;
            Nm[vi * 3] = nx / nl; Nm[vi * 3 + 1] = ny / nl; Nm[vi * 3 + 2] = nz / nl;
          }
        }
      }
  return v;
}
