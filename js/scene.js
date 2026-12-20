/* scene.js — three.js stage factory: renderer, camera, controls, lights,
   starfield, glowing nucleus and the 1 a0 reference ring. */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export function createScene(stage) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  stage.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x030509);
  const camera = new THREE.PerspectiveCamera(55, stage.clientWidth / stage.clientHeight, 0.05, 300);
  camera.position.set(4.4, 2.6, 5.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.autoRotate = true; controls.autoRotateSpeed = 0.55;
  controls.minDistance = 0.35; controls.maxDistance = 120;
  scene.add(new THREE.HemisphereLight(0x8fb4ff, 0x141018, 0.9));
  const pl = new THREE.PointLight(0xffffff, 120, 0, 2); pl.position.set(6, 8, 5); scene.add(pl);
  // starfield
  {
    const g = new THREE.BufferGeometry(); const P = new Float32Array(1400 * 3);
    for (let i = 0; i < 1400; i++) { const v = new THREE.Vector3(Math.random() * 2 - 1, Math.random() * 2 - 1, Math.random() * 2 - 1).normalize().multiplyScalar(35 + Math.random() * 45); P.set([v.x, v.y, v.z], i * 3); }
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    const s = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8fa8cc, size: 0.07, transparent: true, opacity: 0.4, depthWrite: false }));
    scene.add(s);
  }
  // nucleus + 1 a0 ring
  const nucleus = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshBasicMaterial({ color: 0xffe9c4 })); scene.add(nucleus);
  {
    const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
    const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    gr.addColorStop(0, 'rgba(255,235,200,0.9)'); gr.addColorStop(0.35, 'rgba(255,190,120,0.28)'); gr.addColorStop(1, 'rgba(255,190,120,0)');
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
    sp.scale.setScalar(1); nucleus.add(sp); nucleus.userData.glow = sp;
  }
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.985, 1.015, 128),
    new THREE.MeshBasicMaterial({ color: 0x57e6a8, transparent: true, opacity: 0.16, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2; scene.add(ring);
  addEventListener('resize', () => {
    const w = stage.clientWidth, h = stage.clientHeight;
    camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.setSize(w, h);
  });
  return { renderer, scene, camera, controls, nucleus, ring };
}
