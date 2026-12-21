/* marching.js — marching-tetrahedra isosurface extraction (no three.js dependency).

   marchIso() writes non-indexed triangles + field-gradient normals into the
   given Float32Arrays and returns the emitted vertex count. Each cube is split
   into 6 tetrahedra; the two tetrahedralizations alternate so shared faces
   stay watertight. Per tetrahedron the surface is: nothing (0 or 4 corners
   below the level), one triangle around the lone corner (1 or 3 below), or a
   quad cut into two triangles (2 below). */

// vertex indices of the 6 tetrahedra for the two alternating cube splits
const TSET_A = [[1, 5, 6, 4], [1, 2, 5, 3], [1, 3, 2, 4], [1, 6, 5, 3], [1, 2, 6, 3], [1, 4, 2, 3]];
const TSET_B = [[0, 1, 5, 4], [0, 3, 2, 5], [0, 4, 2, 3], [0, 5, 6, 3], [0, 6, 2, 5], [0, 4, 6, 3]];
// cube corner offsets, ordered as the TSET indices expect
const CORNER = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];

// field: Float32Array(wN^3) sampled on [-R, R]^3; posOut/nrmOut: vertex +
// normal buffers; maxVerts: capacity of those buffers in vertices.
export function marchIso(field, wN, R, iso, posOut, nrmOut, maxVerts) {
  const toWorld = u => (2 * u / wN - 1) * R; // grid index -> world coordinate
  const cornerVal = new Float32Array(8);  // field values at the 8 cube corners
  const cornerPos = new Float32Array(24); // world positions of the 8 corners
  const quad = new Float32Array(12);      // 4 crossing points of a 2-2 split
  const belowCorners = [], aboveCorners = [];
  let v = 0; // vertices emitted so far

  // clamped field lookup at (fractional) grid coords + integer offset
  const sample = (gx, gy, gz, ox, oy, oz) => {
    const i = (((gz + oz) | 0) * wN + ((gy + oy) | 0)) * wN + ((gx + ox) | 0);
    return field[Math.min(Math.max(i, 0), wN * wN * wN - 1)];
  };

  // append the point where edge cA -> cB crosses `iso`
  const emitCrossing = (cA, cB) => {
    const f = (iso - cornerVal[cA]) / (cornerVal[cB] - cornerVal[cA]);
    posOut[v * 3] = cornerPos[cA * 3] + (cornerPos[cB * 3] - cornerPos[cA * 3]) * f;
    posOut[v * 3 + 1] = cornerPos[cA * 3 + 1] + (cornerPos[cB * 3 + 1] - cornerPos[cA * 3 + 1]) * f;
    posOut[v * 3 + 2] = cornerPos[cA * 3 + 2] + (cornerPos[cB * 3 + 2] - cornerPos[cA * 3 + 2]) * f;
    v++;
  };

  // crossing point of edge cA -> cB into quad[slot]
  const quadCrossing = (cA, cB, slot) => {
    const f = (iso - cornerVal[cA]) / (cornerVal[cB] - cornerVal[cA]);
    quad[slot * 3] = cornerPos[cA * 3] + (cornerPos[cB * 3] - cornerPos[cA * 3]) * f;
    quad[slot * 3 + 1] = cornerPos[cA * 3 + 1] + (cornerPos[cB * 3 + 1] - cornerPos[cA * 3 + 1]) * f;
    quad[slot * 3 + 2] = cornerPos[cA * 3 + 2] + (cornerPos[cB * 3 + 2] - cornerPos[cA * 3 + 2]) * f;
  };

  for (let iz = 0; iz < wN - 1 && v < maxVerts - 6; iz++)
    for (let iy = 0; iy < wN - 1 && v < maxVerts - 6; iy++)
      for (let ix = 0; ix < wN - 1 && v < maxVerts - 6; ix++) {
        // classify the 8 corners against the iso level
        let below = 0;
        for (let c = 0; c < 8; c++) {
          const ii = ((iz + CORNER[c][2]) * wN + (iy + CORNER[c][1])) * wN + (ix + CORNER[c][0]);
          cornerVal[c] = field[ii];
          if (cornerVal[c] < iso) below++;
        }
        if (below === 0 || below === 8) continue; // cube entirely on one side

        // pick the split whose diagonal crosses the surface (keeps faces sealed)
        const tets = (cornerVal[1] < iso) !== (cornerVal[4] < iso) ? TSET_B : TSET_A;

        for (let t = 0; t < 6; t++) {
          const T = tets[t];
          belowCorners.length = aboveCorners.length = 0;
          for (let c = 0; c < 4; c++) (cornerVal[T[c]] < iso ? belowCorners : aboveCorners).push(T[c]);
          const nBelow = belowCorners.length;
          if (nBelow === 0 || nBelow === 4) continue; // tet wholly on one side

          // store corner positions indexed by CUBE corner number (0..7), the
          // same keys used in cornerVal and in the crossing helpers below
          for (let c = 0; c < 4; c++) {
            const ci = T[c];
            cornerPos[ci * 3] = toWorld(ix + CORNER[ci][0]);
            cornerPos[ci * 3 + 1] = toWorld(iy + CORNER[ci][1]);
            cornerPos[ci * 3 + 2] = toWorld(iz + CORNER[ci][2]);
          }

          const start = v;
          if (nBelow === 1 || nBelow === 3) {
            // lone corner on one side: one triangle fanning to the other three
            const lone = nBelow === 1 ? belowCorners[0] : aboveCorners[0];
            const others = nBelow === 1 ? aboveCorners : belowCorners;
            for (const o of others) emitCrossing(lone, o);
          } else {
            // 2 below / 2 above: quad through the 4 crossing edges, as 2 triangles
            const [b0, b1] = belowCorners, [a0, a1] = aboveCorners;
            quadCrossing(b0, a0, 0); // quad corners in fan order around the cut
            quadCrossing(b0, a1, 1);
            quadCrossing(b1, a1, 2);
            quadCrossing(b1, a0, 3);
            for (const k of [0, 1, 2, 0, 2, 3]) {
              posOut[v * 3] = quad[k * 3];
              posOut[v * 3 + 1] = quad[k * 3 + 1];
              posOut[v * 3 + 2] = quad[k * 3 + 2];
              v++;
            }
          }

          // normals from the field gradient (central differences) at each
          // vertex emitted for this tetrahedron
          for (let vi = start; vi < v; vi++) {
            const gx = (posOut[vi * 3] / R + 1) * 0.5 * wN - 0.5;
            const gy = (posOut[vi * 3 + 1] / R + 1) * 0.5 * wN - 0.5;
            const gz = (posOut[vi * 3 + 2] / R + 1) * 0.5 * wN - 0.5;
            const nx = sample(gx, gy, gz, 1, 0, 0) - sample(gx, gy, gz, -1, 0, 0);
            const ny = sample(gx, gy, gz, 0, 1, 0) - sample(gx, gy, gz, 0, -1, 0);
            const nz = sample(gx, gy, gz, 0, 0, 1) - sample(gx, gy, gz, 0, 0, -1);
            const nl = Math.hypot(nx, ny, nz) || 1;
            nrmOut[vi * 3] = nx / nl; nrmOut[vi * 3 + 1] = ny / nl; nrmOut[vi * 3 + 2] = nz / nl;
          }
        }
      }
  return v;
}
