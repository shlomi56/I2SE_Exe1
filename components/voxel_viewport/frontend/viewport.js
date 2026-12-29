import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

// ----------------------------------------------------------------------------- Streamlit bridge
function postToStreamlit(type, payload = {}) {
  window.parent.postMessage({ isStreamlitMessage: true, type, ...payload }, "*");
}

function setFrameHeight(height) {
  postToStreamlit("streamlit:setFrameHeight", { height });
}

function setComponentValue(value) {
  postToStreamlit("streamlit:setComponentValue", { value, dataType: "json" });
}

// ----------------------------------------------------------------------------- base64 binary decoders
function decodeBase64Bytes(b64) {
  if (!b64) return new Uint8Array(0);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function decodeUint16Array(b64) {
  const bytes = decodeBase64Bytes(b64);
  return new Uint16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
}

// ----------------------------------------------------------------------------- Three.js scene setup
const rootEl = document.getElementById("viewport-root");
const hostEl = document.getElementById("canvas-host");
const badgeModeEl = document.getElementById("badge-mode");
const badgeInfoEl = document.getElementById("badge-info");
const btnLookNormal = document.getElementById("btn-look-normal");
const btnResetView = document.getElementById("btn-reset-view");

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1.0, 0.5, 4000);
camera.up.set(0, 0, 1);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.localClippingEnabled = true;
renderer.sortObjects = true;
hostEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.rotateSpeed = 0.75;
controls.zoomSpeed = 1.0;

// Balanced 3-point lighting for crisp cubic voxel shading
const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.75);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
keyLight.position.set(1, 0.85, 1.15);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.42);
fillLight.position.set(-1.1, -0.7, -0.5);
scene.add(fillLight);

// Scene object groups
const voxelGroup = new THREE.Group();
const boundsGroup = new THREE.Group();
const trajectoryGroup = new THREE.Group();
const planeGroup = new THREE.Group();
const fixedBoxGroup = new THREE.Group();
scene.add(voxelGroup, boundsGroup, trajectoryGroup, planeGroup, fixedBoxGroup);

// Dynamic WebGL clipping plane for Slice Mode
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);

// Persistent state across Streamlit re-renders
let currentState = null;
let currentMeshKey = null;
let currentVolumeShapeKey = null;
let currentTrajectoryKey = null;
let voxelMesh = null;
let voxelMaterial = null;
let cameraInitialized = false;
let lastCameraCommandId = null;
let lastSentEventId = 0;

// ----------------------------------------------------------------------------- helpers
function clearGroup(group) {
  while (group.children.length > 0) {
    const child = group.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
}

function makeAxisSprite(text, colorHex) {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.font = "bold 40px -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = colorHex;
  ctx.fillText(text, 32, 34);
  const tex = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
  const sprite = new THREE.Sprite(mat);
  sprite.renderOrder = 30;
  return sprite;
}

function buildBounds(shape) {
  clearGroup(boundsGroup);
  const [sx, sy, sz] = shape;
  const dx = Math.max(sx - 1, 1);
  const dy = Math.max(sy - 1, 1);
  const dz = Math.max(sz - 1, 1);

  const boxGeo = new THREE.BoxGeometry(dx, dy, dz);
  const edgesGeo = new THREE.EdgesGeometry(boxGeo);
  boxGeo.dispose();
  const lines = new THREE.LineSegments(
    edgesGeo,
    new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.45 })
  );
  lines.position.set(dx * 0.5, dy * 0.5, dz * 0.5);
  boundsGroup.add(lines);

  // Axis arrows + labels from origin (0,0,0)
  const axisLen = Math.max(dx, dy, dz) * 0.16;
  const axes = [
    { dir: [axisLen, 0, 0], color: 0xef4444, hex: "#ef4444", label: "X" },
    { dir: [0, axisLen, 0], color: 0x22c55e, hex: "#22c55e", label: "Y" },
    { dir: [0, 0, axisLen], color: 0x3b82f6, hex: "#3b82f6", label: "Z" },
  ];
  const labelScale = Math.max(dx, dy, dz) * 0.06;
  for (const ax of axes) {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(...ax.dir),
    ]);
    boundsGroup.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: ax.color })));
    const sprite = makeAxisSprite(ax.label, ax.hex);
    sprite.position.set(ax.dir[0] * 1.16, ax.dir[1] * 1.16, ax.dir[2] * 1.16);
    sprite.scale.set(labelScale, labelScale, 1);
    boundsGroup.add(sprite);
  }
}

function buildTrajectory(points) {
  clearGroup(trajectoryGroup);
  if (!points || points.length < 2) return;
  const vecs = points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  const geo = new THREE.BufferGeometry().setFromPoints(vecs);
  const mat = new THREE.LineDashedMaterial({
    color: 0x3b82f6,
    dashSize: 3.0,
    gapSize: 2.0,
    transparent: true,
    opacity: 0.7,
  });
  const line = new THREE.Line(geo, mat);
  line.computeLineDistances();
  trajectoryGroup.add(line);
}

function buildVoxels(voxelData, opacity, sliceMode) {
  clearGroup(voxelGroup);
  voxelMesh = null;
  voxelMaterial = null;

  const count = voxelData.count || 0;
  if (count <= 0) return;

  const stride = Math.max(1, voxelData.stride || 1);
  const coords = decodeUint16Array(voxelData.coords_b64);
  const intensities = decodeBase64Bytes(voxelData.intensities_b64);
  const cutCaps = decodeBase64Bytes(voxelData.cut_cap_b64);

  const geo = new THREE.BoxGeometry(stride, stride, stride);
  const isTransparent = opacity < 0.999;
  voxelMaterial = new THREE.MeshLambertMaterial({
    color: 0xffffff,
    transparent: isTransparent,
    opacity: opacity,
    depthWrite: !isTransparent,
    clippingPlanes: sliceMode ? [clipPlane] : [],
  });

  voxelMesh = new THREE.InstancedMesh(geo, voxelMaterial, count);
  const dummy = new THREE.Matrix4();
  const color = new THREE.Color();

  for (let i = 0; i < count; i++) {
    const x = coords[i * 3];
    const y = coords[i * 3 + 1];
    const z = coords[i * 3 + 2];
    dummy.makeTranslation(x, y, z);
    voxelMesh.setMatrixAt(i, dummy);

    const norm = intensities[i] / 255.0;
    const lum = 0.24 + 0.74 * norm;
    if (cutCaps[i] === 1) {
      // Distinct warm amber-coral cross-section tint preserving intensity contrast
      color.setRGB(
        Math.min(1.0, lum * 1.12 + 0.2),
        Math.min(1.0, lum * 0.72 + 0.08),
        Math.min(1.0, lum * 0.36)
      );
    } else {
      // Crisp bone/ivory shading so anatomical & mechanical structures stand out
      color.setRGB(lum, lum * 0.97, lum * 0.93);
    }
    voxelMesh.setColorAt(i, color);
  }

  voxelMesh.instanceMatrix.needsUpdate = true;
  if (voxelMesh.instanceColor) voxelMesh.instanceColor.needsUpdate = true;
  voxelMesh.frustumCulled = false;
  voxelGroup.add(voxelMesh);
}

function updateVoxelMaterial(opacity, sliceMode) {
  if (!voxelMaterial) return;
  const isTransparent = opacity < 0.999;
  voxelMaterial.opacity = opacity;
  voxelMaterial.transparent = isTransparent;
  voxelMaterial.depthWrite = !isTransparent;
  voxelMaterial.clippingPlanes = sliceMode ? [clipPlane] : [];
  voxelMaterial.needsUpdate = true;
}

function buildActivePlane(corners, showXray) {
  clearGroup(planeGroup);
  if (!corners || corners.length !== 4) return;
  const [a1, a2, b, c] = corners.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  const isTriangle = a1.distanceTo(a2) < 1e-6;
  const poly = isTriangle ? [a1, b, c] : [a1, b, c, a2];

  // Semi-transparent X-ray surface fill (depthTest: false keeps internal plane visible!)
  const positions = [];
  if (isTriangle) {
    positions.push(a1.x, a1.y, a1.z, b.x, b.y, b.z, c.x, c.y, c.z);
  } else {
    positions.push(
      a1.x, a1.y, a1.z, b.x, b.y, b.z, c.x, c.y, c.z,
      a1.x, a1.y, a1.z, c.x, c.y, c.z, a2.x, a2.y, a2.z
    );
  }
  const fillGeo = new THREE.BufferGeometry();
  fillGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  fillGeo.computeVertexNormals();
  const fillMat = new THREE.MeshBasicMaterial({
    color: 0xf97316,
    transparent: true,
    opacity: 0.24,
    side: THREE.DoubleSide,
    depthTest: !showXray,
    depthWrite: false,
  });
  const fillMesh = new THREE.Mesh(fillGeo, fillMat);
  fillMesh.renderOrder = 20;
  planeGroup.add(fillMesh);

  // Crisp X-ray plane outline loop
  const loopPts = [...poly, poly[0]];
  const outlineGeo = new THREE.BufferGeometry().setFromPoints(loopPts);
  const outlineMat = new THREE.LineBasicMaterial({
    color: 0xff9248,
    depthTest: !showXray,
    transparent: true,
    opacity: 0.98,
  });
  const outline = new THREE.Line(outlineGeo, outlineMat);
  outline.renderOrder = 21;
  planeGroup.add(outline);

  // Subtle corner points
  const dotGeo = new THREE.BufferGeometry().setFromPoints(poly);
  const dotMat = new THREE.PointsMaterial({
    color: 0xfdba74,
    size: 6,
    sizeAttenuation: false,
    depthTest: !showXray,
  });
  const dots = new THREE.Points(dotGeo, dotMat);
  dots.renderOrder = 22;
  planeGroup.add(dots);
}

function buildFixedExtendingBox(extBox, visible) {
  clearGroup(fixedBoxGroup);
  if (!visible || !extBox || !extBox.corners || extBox.corners.length !== 4) return;
  const pts = extBox.corners.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  const loop = [pts[0], pts[1], pts[2], pts[3], pts[0]];

  const geo = new THREE.BufferGeometry().setFromPoints(loop);
  const mat = new THREE.LineDashedMaterial({
    color: 0x38bdf8,
    dashSize: 6.0,
    gapSize: 3.5,
    depthTest: false,
    transparent: true,
    opacity: 0.9,
  });
  const frame = new THREE.Line(geo, mat);
  frame.computeLineDistances();
  frame.renderOrder = 18;
  fixedBoxGroup.add(frame);

  // Subtle center crosshair on the fixed reference frame
  const mid01 = pts[0].clone().add(pts[1]).multiplyScalar(0.5);
  const mid23 = pts[2].clone().add(pts[3]).multiplyScalar(0.5);
  const mid12 = pts[1].clone().add(pts[2]).multiplyScalar(0.5);
  const mid30 = pts[3].clone().add(pts[0]).multiplyScalar(0.5);
  const center = mid01.clone().add(mid23).multiplyScalar(0.5);
  const tickLen = (extBox.span || 50) * 0.04;
  const dirU = mid12.clone().sub(mid30).normalize();
  const dirV = mid23.clone().sub(mid01).normalize();

  const crossPts = [
    center.clone().addScaledVector(dirU, -tickLen),
    center.clone().addScaledVector(dirU, tickLen),
    center.clone().addScaledVector(dirV, -tickLen),
    center.clone().addScaledVector(dirV, tickLen),
  ];
  const crossGeo = new THREE.BufferGeometry().setFromPoints(crossPts);
  const crossMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    depthTest: false,
    transparent: true,
    opacity: 0.65,
  });
  const cross = new THREE.LineSegments(crossGeo, crossMat);
  cross.renderOrder = 18;
  fixedBoxGroup.add(cross);
}

// ----------------------------------------------------------------------------- camera & clipping helpers
function getDefaultCameraPos(shape) {
  const [sx, sy, sz] = shape;
  const cx = (sx - 1) * 0.5;
  const cy = (sy - 1) * 0.5;
  const cz = (sz - 1) * 0.5;
  const diag = Math.hypot(sx, sy, sz);
  return {
    target: new THREE.Vector3(cx, cy, cz),
    eye: new THREE.Vector3(cx + diag * 0.95, cy + diag * 0.85, cz + diag * 0.55),
  };
}

function resetCameraToVolume(shape, orbitTarget) {
  const def = getDefaultCameraPos(shape);
  const target = orbitTarget
    ? new THREE.Vector3(orbitTarget[0], orbitTarget[1], orbitTarget[2])
    : def.target;
  camera.position.copy(def.eye);
  controls.target.copy(target);
  camera.near = Math.max(0.5, def.eye.distanceTo(target) * 0.002);
  camera.far = Math.max(2000, def.eye.distanceTo(target) * 12);
  camera.updateProjectionMatrix();
  controls.update();
}

function alignCameraNormalToPlane() {
  if (!currentState) return;
  const p0 = new THREE.Vector3(...currentState.plane_center);
  const n = new THREE.Vector3(...currentState.plane_normal).normalize();
  const [sx, sy, sz] = currentState.volume_shape;
  const dist = Math.max(Math.hypot(sx, sy, sz) * 1.15, 40);
  // Preserve whichever side of the plane the camera is currently on
  const currentDot = camera.position.clone().sub(p0).dot(n);
  const sign = currentDot >= 0 ? 1 : -1;
  camera.position.copy(p0).addScaledVector(n, sign * dist);
  controls.target.copy(p0);
  controls.update();
  notifyViewerSideIfChanged();
}

function computeCameraSideSign() {
  if (!currentState) return 1;
  const p0 = new THREE.Vector3(...currentState.plane_center);
  const n = new THREE.Vector3(...currentState.plane_normal).normalize();
  return camera.position.clone().sub(p0).dot(n) >= 0 ? 1 : -1;
}

function updateLiveClipPlane() {
  if (!currentState || !currentState.slice_mode) return;
  const p0 = new THREE.Vector3(...currentState.plane_center);
  const n = new THREE.Vector3(...currentState.plane_normal).normalize();
  const stride = Math.max(1, (currentState.voxels && currentState.voxels.stride) || 1);
  const sideSign = computeCameraSideSign();
  const flipMul = currentState.flip_cut_side ? -1 : 1;
  // nView points toward removed side; keep normal is -nView
  const nKeep = n.clone().multiplyScalar(-sideSign * flipMul);
  // Offset by +0.5*stride so intact discrete cut-cap voxels centered on d<=0 stay unclipped
  const constant = -nKeep.dot(p0) + 0.52 * stride;
  clipPlane.set(nKeep, constant);
}

function notifyViewerSideIfChanged() {
  if (!currentState || !currentState.slice_mode) return;
  const sideSign = computeCameraSideSign();
  if (sideSign !== currentState.viewer_side) {
    currentState.viewer_side = sideSign;
    lastSentEventId += 1;
    setComponentValue({
      event_id: lastSentEventId,
      type: "viewer_side_change",
      viewer_side: sideSign,
      camera_eye: [camera.position.x, camera.position.y, camera.position.z],
    });
  }
}

controls.addEventListener("end", () => {
  notifyViewerSideIfChanged();
});

btnLookNormal.addEventListener("click", () => alignCameraNormalToPlane());
btnResetView.addEventListener("click", () => {
  if (!currentState) return;
  resetCameraToVolume(currentState.volume_shape, currentState.orbit_target);
  notifyViewerSideIfChanged();
});

// ----------------------------------------------------------------------------- resize & render loop
function resizeRenderer() {
  const width = Math.max(hostEl.clientWidth, 100);
  const height = Math.max(hostEl.clientHeight, 100);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}

const resizeObserver = new ResizeObserver(() => resizeRenderer());
resizeObserver.observe(hostEl);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  updateLiveClipPlane();
  // Keep key light anchored relative to camera so voxel faces stay well-lit when orbiting
  keyLight.position.copy(camera.position).add(new THREE.Vector3(30, 40, 60));
  renderer.render(scene, camera);
}
animate();

// ----------------------------------------------------------------------------- Streamlit render handler
function updateHud(args) {
  const count = (args.voxels && args.voxels.count) || 0;
  const stride = (args.voxels && args.voxels.stride) || 1;
  const span = args.extending_box ? args.extending_box.span.toFixed(1) : "—";
  if (args.slice_mode) {
    badgeModeEl.textContent = "SLICE CUTOUT";
    badgeModeEl.className = "hud-pill pill-slice";
  } else {
    badgeModeEl.textContent = "SOLID VOXELS";
    badgeModeEl.className = "hud-pill pill-solid";
  }
  const resTag = stride === 1 ? "1:1 native" : `1:${stride} stride`;
  badgeInfoEl.textContent = `${count.toLocaleString()} voxels (${resTag}) · ref box ${span} vox`;
}

function onRender(args) {
  const height = args.height || 540;
  if (rootEl.style.height !== `${height}px`) {
    rootEl.style.height = `${height}px`;
    setFrameHeight(height);
    resizeRenderer();
  }

  const prevShapeKey = currentVolumeShapeKey;
  const shapeKey = (args.volume_shape || []).join("x");
  currentState = args;

  if (shapeKey !== prevShapeKey) {
    currentVolumeShapeKey = shapeKey;
    buildBounds(args.volume_shape);
    resetCameraToVolume(args.volume_shape, args.orbit_target);
    cameraInitialized = true;
  } else if (!cameraInitialized) {
    resetCameraToVolume(args.volume_shape, args.orbit_target);
    cameraInitialized = true;
  }

  const trajKey = `${shapeKey}:${(args.trajectory || []).length}`;
  if (trajKey !== currentTrajectoryKey) {
    currentTrajectoryKey = trajKey;
    buildTrajectory(args.trajectory);
  }

  if (args.mesh_key !== currentMeshKey) {
    currentMeshKey = args.mesh_key;
    buildVoxels(args.voxels, args.model_opacity, args.slice_mode);
  } else {
    updateVoxelMaterial(args.model_opacity, args.slice_mode);
  }

  buildActivePlane(args.active_plane, args.show_xray_plane !== false);
  buildFixedExtendingBox(args.extending_box, args.show_extending_box !== false);
  updateLiveClipPlane();
  updateHud(args);

  if (args.camera_command && args.camera_command.id !== lastCameraCommandId) {
    lastCameraCommandId = args.camera_command.id;
    if (args.camera_command.type === "look_normal") {
      alignCameraNormalToPlane();
    } else if (args.camera_command.type === "reset_camera") {
      resetCameraToVolume(args.volume_shape, args.orbit_target);
    }
  }
}

window.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "streamlit:render") return;
  onRender(event.data.args || {});
});

// Signal readiness to Streamlit
postToStreamlit("streamlit:componentReady", { apiVersion: 1 });
setFrameHeight(540);
resizeRenderer();
