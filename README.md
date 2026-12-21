# ψ·orbital — quantum wave-function visualizer

![Screenshot](screenshot.png)

Interactive three.js visualizer for hydrogenic / Slater electron orbitals:
volumetric |ψ|² raymarching, phase-colored probability particles, isosurface
shell, and real-time superposition time evolution.

## Run

Browsers block ES-module imports over `file://`, so serve the repository root
over HTTP:

```sh
python3 -m http.server 8005
# open http://localhost:8005/index.html
```

(VS Code “Open with Live Server” or `npx serve` work equally well.)
Internet access is required: three.js 0.160.0 loads from the jsDelivr CDN via
the import map in the HTML.

## Layout

| file | contents |
|---|---|
| `index.html` | markup + import map + module entry only |
| `styles.css` | all styling |
| `js/physics.js` | pure quantum math: spherical harmonics, radial functions, Slater rules, element data |
| `js/sampler.js` | prefix-sum CDF + exact \|ψ\|² particle sampling |
| `js/shaders.js` | GLSL sources (volume raymarcher, particles) |
| `js/marching.js` | marching-tetrahedra isosurface extraction |
| `js/scene.js` | three.js stage factory (renderer, camera, controls, nucleus, starfield) |
| `js/main.js` | app glue: state, build pipeline, UI wiring, render loop |
| `tests/selftest.mjs` | headless numerical checks (no browser needed) |

## Test

The pure-math modules (physics, sampler, marching) are DOM-free, so their
correctness is checked with plain Node:

```sh
node tests/selftest.mjs
```
