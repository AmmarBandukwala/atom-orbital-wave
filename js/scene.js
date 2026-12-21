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
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.autoRotate = true; controls.autoRotateSpeed = 0.55;
  controls.minDistance = 0.35; controls.maxDistance = 120;

  scene.add(new THREE.HemisphereLight(0x8fb4ff, 0x141018, 0.9));
  const keyLight = new THREE.PointLight(0xffffff, 120, 0, 2);
  keyLight.position.set(6, 8, 5);
  scene.add(keyLight);

  // starfield: points on a distant spherical shell
  {
    const STAR_COUNT = 1400;
    const geo = new THREE.BufferGeometry();
    const positions = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) {
      const dir = new THREE.Vector3(Math.random() * 2 - 1, Math.random() * 2 - 1, Math.random() * 2 - 1)
        .normalize().multiplyScalar(35 + Math.random() * 45);
      positions.set([dir.x, dir.y, dir.z], i * 3);
    }
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const stars = new THREE.Points(geo, new THREE.PointsMaterial({
      color: 0x8fa8cc, size: 0.07, transparent: true, opacity: 0.4, depthWrite: false
    }));
    scene.add(stars);
  }

  // nucleus: small emissive sphere + additive radial-gradient glow sprite
  const nucleus = new THREE.Mesh(
    new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshBasicMaterial({ color: 0xffe9c4 }));
  scene.add(nucleus);
  {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext('2d');
    const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    grad.addColorStop(0, 'rgba(255,235,200,0.9)');
    grad.addColorStop(0.35, 'rgba(255,190,120,0.28)');
    grad.addColorStop(1, 'rgba(255,190,120,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(canvas), blending: THREE.AdditiveBlending,
      depthWrite: false, transparent: true
    }));
    glow.scale.setScalar(1);
    nucleus.add(glow);
    nucleus.userData.glow = glow;
  }

  // reference ring marking 1 a0 in the xz-plane
  const a0Ring = new THREE.Mesh(
    new THREE.RingGeometry(0.985, 1.015, 128),
    new THREE.MeshBasicMaterial({ color: 0x57e6a8, transparent: true, opacity: 0.16, side: THREE.DoubleSide }));
  a0Ring.rotation.x = -Math.PI / 2;
  scene.add(a0Ring);

  addEventListener('resize', () => {
    const w = stage.clientWidth, h = stage.clientHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });

  return { renderer, scene, camera, controls, nucleus, ring: a0Ring };
}
