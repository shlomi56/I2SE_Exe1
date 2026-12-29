import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { TransformControls } from "./vendor/TransformControls.js";

// ----------------------------------------------------------------------------- Streamlit bridge
function postToStreamlit(type, payload = {}) {
  window.parent.postMessage({ isStreamlitMessage: true, type, ...payload }, "*");
}

function setFrameHeight(height) {
  postToStreamlit("streamlit:setFrameHeight", { height });
}

let lastSentEventId = 0;
let lastSentPlaneEventId = 0;
function emitEvent(type, extra = {}) {
  lastSentEventId += 1;
  if (type === "plane_update" || type === "plane_preview" || type === "snap_to_focal" || type === "undo" || type === "redo") {
    lastSentPlaneEventId = lastSentEventId;
  }
  postToStreamlit("streamlit:setComponentValue", {
    value: { event_id: lastSentEventId, type, ...extra },
    dataType: "json",
  });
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

// ----------------------------------------------------------------------------- pure plane math (matching src/geometry.py)
function cloneCorners(corners) {
  return corners.map((c) => new THREE.Vector3(c.x, c.y, c.z));
}

function cornersFromArray(arr) {
  return arr.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
}

function cornersToArray(corners) {
  return corners.map((c) => [c.x, c.y, c.z]);
}

function planeCentroidVec(corners) {
  const [a1, a2, b, c] = corners;
  if (a1.distanceTo(a2) < 1e-6) {
    return a1.clone().add(b).add(c).multiplyScalar(1 / 3);
  }
  return a1.clone().add(a2).add(b).add(c).multiplyScalar(0.25);
}

function planeBasisVecs(corners) {
  const [a1, a2, b, c] = corners;
  const u = c.clone().sub(b);
  if (u.length() < 1e-9) return null;
  u.normalize();
  const topMid = a1.clone().add(a2).multiplyScalar(0.5);
  const botMid = b.clone().add(c).multiplyScalar(0.5);
  const vRaw = botMid.sub(topMid);
  const v = vRaw.sub(u.clone().multiplyScalar(vRaw.dot(u)));
  if (v.length() < 1e-9) return null;
  v.normalize();
  const n = new THREE.Vector3().crossVectors(u, v).normalize();
  return { u, v, n };
}

function basisMatrix(basis) {
  const m = new THREE.Matrix4();
  m.makeBasis(basis.u, basis.v, basis.n);
  return m;
}

function rodriguesVec(vec, axis, theta) {
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  const cross = new THREE.Vector3().crossVectors(axis, vec);
  const dot = axis.dot(vec);
  return vec
    .clone()
    .multiplyScalar(cos)
    .addScaledVector(cross, sin)
    .addScaledVector(axis, dot * (1 - cos));
}

function applyTransformToBase(baseCorners, xform) {
  const c0 = planeCentroidVec(baseCorners);
  const euler = new THREE.Euler(
    THREE.MathUtils.degToRad(xform.rx_deg || 0),
    THREE.MathUtils.degToRad(xform.ry_deg || 0),
    THREE.MathUtils.degToRad(xform.rz_deg || 0),
    "XYZ"
  );
  // Match R = Rz @ Ry @ Rx (Three.js 'ZYX' intrinsic == 'XYZ' extrinsic!)
  const mRot = new THREE.Matrix4().makeRotationFromEuler(
    new THREE.Euler(euler.x, euler.y, euler.z, "ZYX")
  );
  const k = Math.max(0.05, Number(xform.scale) || 1.0);
  const shift = new THREE.Vector3(xform.tx || 0, xform.ty || 0, xform.tz || 0);
  return baseCorners.map((p) => {
    const rel = p.clone().sub(c0).multiplyScalar(k).applyMatrix4(mRot);
    return c0.clone().add(rel).add(shift);
  });
}

function decomposeCornersVsBase(baseCorners, curCorners) {
  const baseW = baseCorners[3].distanceTo(baseCorners[2]);
  const curW = curCorners[3].distanceTo(curCorners[2]);
  const scale = baseW > 1e-9 ? curW / baseW : 1.0;
  const bBase = planeBasisVecs(baseCorners);
  const bCur = planeBasisVecs(curCorners);
  let rx = 0, ry = 0, rz = 0;
  if (bBase && bCur) {
    const mBase = basisMatrix(bBase);
    const mCur = basisMatrix(bCur);
    const mR = mCur.clone().multiply(mBase.clone().transpose());
    const e = mR.elements; // column-major
    // R = Rz @ Ry @ Rx => R[2,0] = e[2], R[2,1] = e[6], R[2,2] = e[10], R[1,0] = e[1], R[0,0] = e[0]
    const sy = Math.max(-1, Math.min(1, -e[2]));
    const ryRad = Math.asin(sy);
    let rxRad = 0;
    let rzRad = 0;
    if (Math.abs(Math.cos(ryRad)) > 1e-8) {
      rxRad = Math.atan2(e[6], e[10]);
      rzRad = Math.atan2(e[1], e[0]);
    } else {
      rzRad = 0;
      rxRad = Math.atan2(-e[9], e[5]);
    }
    rx = THREE.MathUtils.radToDeg(rxRad);
    ry = THREE.MathUtils.radToDeg(ryRad);
    rz = THREE.MathUtils.radToDeg(rzRad);
  }
  const d = planeCentroidVec(curCorners).sub(planeCentroidVec(baseCorners));
  return { tx: d.x, ty: d.y, tz: d.z, rx_deg: rx, ry_deg: ry, rz_deg: rz, scale };
}

function buildFixedBoxCorners(center, basis, span) {
  const half = 0.5 * span;
  return [
    center.clone().addScaledVector(basis.u, -half).addScaledVector(basis.v, -half),
    center.clone().addScaledVector(basis.u, half).addScaledVector(basis.v, -half),
    center.clone().addScaledVector(basis.u, half).addScaledVector(basis.v, half),
    center.clone().addScaledVector(basis.u, -half).addScaledVector(basis.v, half),
  ];
}

// ----------------------------------------------------------------------------- DOM & Three.js setup
const rootEl = document.getElementById("viewport-root");
const hostEl = document.getElementById("canvas-host");
const badgeModeEl = document.getElementById("badge-mode");
const badgeInfoEl = document.getElementById("badge-info");
const btnSpace = document.getElementById("btn-space");
const spaceLabelEl = document.getElementById("space-label");
const btnLive = document.getElementById("btn-live");
const btnUndo = document.getElementById("btn-undo");
const btnRedo = document.getElementById("btn-redo");
const btnLookNormal = document.getElementById("btn-look-normal");
const btnFocusZoom = document.getElementById("btn-focus-zoom");
const btnSnapFocal = document.getElementById("btn-snap-focal");
const btnResetView = document.getElementById("btn-reset-view");
const btnRollM90 = document.getElementById("btn-roll-m90");
const btnRoll0 = document.getElementById("btn-roll-0");
const btnRollP90 = document.getElementById("btn-roll-p90");
const btnToggleHud = document.getElementById("btn-toggle-hud");
const hudBody = document.getElementById("hud-xform-body");
const modeButtons = Array.from(document.querySelectorAll("[data-mode]"));
const scrubChips = Array.from(document.querySelectorAll(".scrub-chip"));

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

// Balanced 3-point lighting
const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.75);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
keyLight.position.set(1, 0.85, 1.15);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.42);
fillLight.position.set(-1.1, -0.7, -0.5);
scene.add(fillLight);

// Scene groups
const voxelGroup = new THREE.Group();
const boundsGroup = new THREE.Group();
const trajectoryGroup = new THREE.Group();
const planeGroup = new THREE.Group();
const fixedBoxGroup = new THREE.Group();
const edgeHandlesGroup = new THREE.Group();
const focalGroup = new THREE.Group();
const mirrorGroup = new THREE.Group();
scene.add(
  voxelGroup,
  boundsGroup,
  trajectoryGroup,
  planeGroup,
  fixedBoxGroup,
  edgeHandlesGroup,
  focalGroup,
  mirrorGroup
);

// Virtual proxy objects for Blender-style TransformControls
const planeProxy = new THREE.Object3D();
const focalProxy = new THREE.Object3D();
scene.add(planeProxy, focalProxy);

const transformControls = new TransformControls(camera, renderer.domElement);
transformControls.setSize(0.85);
scene.add(transformControls);

const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();

// Runtime state
let currentState = null;
let currentMeshKey = null;
let currentVolumeShapeKey = null;
let currentTrajectoryKey = null;
let voxelMesh = null;
let voxelMaterial = null;
let cameraInitialized = false;
let lastCameraCommandId = null;

let liveCorners = null;       // 4 THREE.Vector3s of active plane
let baseCorners = null;       // 4 THREE.Vector3s of base CSV plane
let liveFocal = new THREE.Vector3(15, 15, 15);
let liveGizmoMode = "translate";
let liveGizmoSpace = "global";
let liveUpdateEnabled = true;
let cameraRollDeg = 0.0;
let fixedBoxSpan = 100.0;
let activeScrubCount = 0;
let livePreviewTimer = null;
let lastLivePreviewMs = 0;
let lastReportedCameraSide = null;

function isUserDragging() {
  return transformControls.dragging || activeEdgeDrag !== null || activeScrubCount > 0;
}

function scheduleLivePreview() {
  if (!liveUpdateEnabled || !liveCorners) return;
  const now = performance.now();
  const elapsed = now - lastLivePreviewMs;
  const emitNow = () => {
    livePreviewTimer = null;
    if (!liveUpdateEnabled || !liveCorners) return;
    lastLivePreviewMs = performance.now();
    emitEvent("plane_preview", { active_plane: cornersToArray(liveCorners) });
  };
  if (elapsed >= 140) {
    if (livePreviewTimer) { clearTimeout(livePreviewTimer); livePreviewTimer = null; }
    emitNow();
  } else if (!livePreviewTimer) {
    livePreviewTimer = setTimeout(emitNow, 140 - elapsed);
  }
}

function clearLivePreviewTimer() {
  if (livePreviewTimer) {
    clearTimeout(livePreviewTimer);
    livePreviewTimer = null;
  }
}

// Modifiers
let shiftDown = false;
let ctrlDown = false;

// Gizmo drag session state
let gizmoDragStartCorners = null;
let gizmoDragStartCenter = null;
let gizmoDragStartQuat = null;
let gizmoDragStartFocal = null;
let gizmoDragCancelled = false;

// Edge-hinge drag session state
let edgeHandleMeshes = [];
let activeEdgeDrag = null;
let hoveredHandle = null;

// Alt + Right-Drag roll session state
let activeRollDrag = null;

// ----------------------------------------------------------------------------- scene builders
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
    new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.4 })
  );
  lines.position.set(dx * 0.5, dy * 0.5, dz * 0.5);
  boundsGroup.add(lines);

  const axisLen = Math.max(dx, dy, dz) * 0.14;
  const labelScale = Math.max(dx, dy, dz) * 0.055;
  const axes = [
    { dir: [axisLen, 0, 0], color: 0xef4444, hex: "#ef4444", label: "X" },
    { dir: [0, axisLen, 0], color: 0x22c55e, hex: "#22c55e", label: "Y" },
    { dir: [0, 0, axisLen], color: 0x3b82f6, hex: "#3b82f6", label: "Z" },
  ];
  for (const ax of axes) {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(...ax.dir),
    ]);
    boundsGroup.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: ax.color })));
    const sprite = makeAxisSprite(ax.label, ax.hex);
    sprite.position.set(ax.dir[0] * 1.18, ax.dir[1] * 1.18, ax.dir[2] * 1.18);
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
    opacity: 0.65,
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
    dummy.makeTranslation(coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2]);
    voxelMesh.setMatrixAt(i, dummy);
    const norm = intensities[i] / 255.0;
    const lum = 0.24 + 0.74 * norm;
    if (cutCaps[i] === 1) {
      color.setRGB(
        Math.min(1.0, lum * 1.12 + 0.2),
        Math.min(1.0, lum * 0.72 + 0.08),
        Math.min(1.0, lum * 0.36)
      );
    } else {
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

function buildActivePlaneMeshes(corners, showXray) {
  clearGroup(planeGroup);
  if (!corners || corners.length !== 4) return;
  const [a1, a2, b, c] = corners;
  const isTriangle = a1.distanceTo(a2) < 1e-6;
  const poly = isTriangle ? [a1, b, c] : [a1, b, c, a2];

  const positions = isTriangle
    ? [a1.x, a1.y, a1.z, b.x, b.y, b.z, c.x, c.y, c.z]
    : [
        a1.x, a1.y, a1.z, b.x, b.y, b.z, c.x, c.y, c.z,
        a1.x, a1.y, a1.z, c.x, c.y, c.z, a2.x, a2.y, a2.z,
      ];
  const fillGeo = new THREE.BufferGeometry();
  fillGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  fillGeo.computeVertexNormals();
  const fillMat = new THREE.MeshBasicMaterial({
    color: 0xf97316,
    transparent: true,
    opacity: 0.22,
    side: THREE.DoubleSide,
    depthTest: !showXray,
    depthWrite: false,
  });
  const fillMesh = new THREE.Mesh(fillGeo, fillMat);
  fillMesh.renderOrder = 20;
  planeGroup.add(fillMesh);

  const outlineGeo = new THREE.BufferGeometry().setFromPoints([...poly, poly[0]]);
  const outlineMat = new THREE.LineBasicMaterial({
    color: 0xff9248,
    depthTest: !showXray,
    transparent: true,
    opacity: 0.98,
  });
  const outline = new THREE.Line(outlineGeo, outlineMat);
  outline.renderOrder = 21;
  planeGroup.add(outline);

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

function buildFixedExtendingBoxMeshes(corners, visible) {
  clearGroup(fixedBoxGroup);
  if (!visible || !corners || corners.length !== 4) return;
  const center = planeCentroidVec(corners);
  const basis = planeBasisVecs(corners);
  if (!basis) return;
  const pts = buildFixedBoxCorners(center, basis, fixedBoxSpan);
  const loop = [pts[0], pts[1], pts[2], pts[3], pts[0]];

  const geo = new THREE.BufferGeometry().setFromPoints(loop);
  const mat = new THREE.LineDashedMaterial({
    color: 0x38bdf8,
    dashSize: 6.0,
    gapSize: 3.5,
    depthTest: false,
    transparent: true,
    opacity: 0.88,
  });
  const frame = new THREE.Line(geo, mat);
  frame.computeLineDistances();
  frame.renderOrder = 18;
  fixedBoxGroup.add(frame);

  const tickLen = fixedBoxSpan * 0.035;
  const crossPts = [
    center.clone().addScaledVector(basis.u, -tickLen),
    center.clone().addScaledVector(basis.u, tickLen),
    center.clone().addScaledVector(basis.v, -tickLen),
    center.clone().addScaledVector(basis.v, tickLen),
  ];
  const cross = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(crossPts),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, depthTest: false, transparent: true, opacity: 0.65 })
  );
  cross.renderOrder = 18;
  fixedBoxGroup.add(cross);
}

function buildFocalCrosshair(pos, shape, emphasized) {
  clearGroup(focalGroup);
  const arm = Math.max(...shape) * (emphasized ? 0.075 : 0.045);
  const color = emphasized ? 0xfacc15 : 0x22d3ee;
  const pts = [
    new THREE.Vector3(-arm, 0, 0), new THREE.Vector3(arm, 0, 0),
    new THREE.Vector3(0, -arm, 0), new THREE.Vector3(0, arm, 0),
    new THREE.Vector3(0, 0, -arm), new THREE.Vector3(0, 0, arm),
  ];
  const cross = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: emphasized ? 1.0 : 0.72 })
  );
  cross.position.copy(pos);
  cross.renderOrder = 26;
  focalGroup.add(cross);

  const r = Math.max(1.5, Math.max(...shape) * (emphasized ? 0.016 : 0.01));
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(r, 14, 14),
    new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.92 })
  );
  sphere.position.copy(pos);
  sphere.renderOrder = 27;
  focalGroup.add(sphere);
}

function buildEdgeHandles(corners, shape, visible) {
  clearGroup(edgeHandlesGroup);
  edgeHandleMeshes = [];
  if (!visible || !corners || corners.length !== 4) return;
  const [a1, a2, b, c] = corners;
  const isTriangle = a1.distanceTo(a2) < 1e-6;
  const radius = Math.max(2.5, Math.max(...shape) * 0.022);

  const defs = [
    { edge: "top", p0: a1, p1: a2, h0: b, h1: c, enabled: true },
    { edge: "bottom", p0: b, p1: c, h0: a1, h1: a2, enabled: !isTriangle },
    { edge: "left", p0: a1, p1: b, h0: a2, h1: c, enabled: true },
    { edge: "right", p0: a2, p1: c, h0: a1, h1: b, enabled: true },
  ];

  for (const d of defs) {
    if (!d.enabled) continue;
    const mid = d.p0.clone().add(d.p1).multiplyScalar(0.5);
    const mat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      depthTest: false,
      transparent: true,
      opacity: 0.95,
    });
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 16), mat);
    mesh.position.copy(mid);
    mesh.renderOrder = 28;
    mesh.userData = { edge: d.edge };
    edgeHandlesGroup.add(mesh);
    edgeHandleMeshes.push(mesh);

    // Subtle dark ring around each edge handle so it pops on bright voxels
    const ring = new THREE.Mesh(
      new THREE.SphereGeometry(radius * 1.25, 14, 14),
      new THREE.MeshBasicMaterial({
        color: 0x0f172a,
        wireframe: true,
        depthTest: false,
        transparent: true,
        opacity: 0.7,
      })
    );
    ring.position.copy(mid);
    ring.renderOrder = 27;
    edgeHandlesGroup.add(ring);
  }
}

function buildMirrorVisuals(mirrorPayload, shape) {
  clearGroup(mirrorGroup);
  if (!mirrorPayload) return;
  const m0 = new THREE.Vector3(...mirrorPayload.point);
  const mn = new THREE.Vector3(...mirrorPayload.normal).normalize();
  const ref = Math.abs(mn.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
  const t1 = new THREE.Vector3().crossVectors(mn, ref).normalize();
  const t2 = new THREE.Vector3().crossVectors(mn, t1).normalize();
  const half = Math.max(...shape) * 0.58;
  const c0 = m0.clone().addScaledVector(t1, -half).addScaledVector(t2, -half);
  const c1 = m0.clone().addScaledVector(t1, half).addScaledVector(t2, -half);
  const c2 = m0.clone().addScaledVector(t1, half).addScaledVector(t2, half);
  const c3 = m0.clone().addScaledVector(t1, -half).addScaledVector(t2, half);

  const pos = [
    c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z,
    c0.x, c0.y, c0.z, c2.x, c2.y, c2.z, c3.x, c3.y, c3.z,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  const mesh = new THREE.Mesh(
    geo,
    new THREE.MeshBasicMaterial({
      color: 0x14b8a6,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  mesh.renderOrder = 15;
  mirrorGroup.add(mesh);

  // Mirroring intersection line drawn directly on the 3D cutting plane (X-ray)
  if (mirrorPayload.intersection_line && mirrorPayload.intersection_line.length === 2) {
    const [pA, pB] = mirrorPayload.intersection_line.map((p) => new THREE.Vector3(...p));
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([pA, pB]),
      new THREE.LineBasicMaterial({ color: 0x2dd4bf, depthTest: false, transparent: true, opacity: 1.0 })
    );
    line.renderOrder = 29;
    mirrorGroup.add(line);
  }
}

// ----------------------------------------------------------------------------- Gizmo proxy sync
function syncGizmoAttachment() {
  if (!liveCorners || !currentState) return;
  const center = planeCentroidVec(liveCorners);
  const basis = planeBasisVecs(liveCorners);
  if (basis) {
    planeProxy.position.copy(center);
    planeProxy.quaternion.setFromRotationMatrix(basisMatrix(basis));
    planeProxy.scale.set(1, 1, 1);
  }
  focalProxy.position.copy(liveFocal);
  focalProxy.quaternion.identity();
  focalProxy.scale.set(1, 1, 1);

  transformControls.setSpace(liveGizmoSpace === "local" ? "local" : "world");

  if (liveGizmoMode === "translate" || liveGizmoMode === "rotate" || liveGizmoMode === "scale") {
    transformControls.setMode(liveGizmoMode);
    transformControls.attach(planeProxy);
    transformControls.visible = true;
    transformControls.enabled = true;
  } else if (liveGizmoMode === "focal") {
    transformControls.setMode("translate");
    transformControls.setSpace("world");
    transformControls.attach(focalProxy);
    transformControls.visible = true;
    transformControls.enabled = true;
  } else {
    transformControls.detach();
    transformControls.visible = false;
    transformControls.enabled = false;
  }

  buildEdgeHandles(liveCorners, currentState.volume_shape, liveGizmoMode === "edge_drag");
  buildFocalCrosshair(liveFocal, currentState.volume_shape, liveGizmoMode === "focal" || currentState.focal_active);
  updateToolbarButtons();
}

function refreshPlaneVisualsFromLive() {
  if (!liveCorners || !currentState) return;
  buildActivePlaneMeshes(liveCorners, currentState.show_xray_plane !== false);
  buildFixedExtendingBoxMeshes(liveCorners, currentState.show_extending_box !== false);
  if (liveGizmoMode === "edge_drag") {
    buildEdgeHandles(liveCorners, currentState.volume_shape, true);
  }
  updateLiveClipPlane();
  updateNumericHudValues();
}

// ----------------------------------------------------------------------------- TransformControls events
transformControls.addEventListener("dragging-changed", (event) => {
  controls.enabled = !event.value;
  if (event.value) {
    gizmoDragCancelled = false;
    gizmoDragStartCorners = cloneCorners(liveCorners);
    gizmoDragStartCenter = planeCentroidVec(liveCorners);
    gizmoDragStartQuat = planeProxy.quaternion.clone();
    gizmoDragStartFocal = liveFocal.clone();
  } else {
    if (gizmoDragCancelled) {
      gizmoDragCancelled = false;
      syncGizmoAttachment();
      refreshPlaneVisualsFromLive();
      return;
    }
    if (liveGizmoMode === "focal") {
      clampFocalInPlace(liveFocal, currentState.volume_shape);
      controls.target.copy(liveFocal);
      syncGizmoAttachment();
      emitEvent("focal_update", { focal_point: [liveFocal.x, liveFocal.y, liveFocal.z] });
    } else if (liveGizmoMode === "translate" || liveGizmoMode === "rotate" || liveGizmoMode === "scale") {
      clearLivePreviewTimer();
      syncGizmoAttachment();
      emitEvent("plane_update", { active_plane: cornersToArray(liveCorners) });
    }
  }
});

transformControls.addEventListener("objectChange", () => {
  if (!transformControls.dragging || gizmoDragCancelled || !gizmoDragStartCorners) return;

  if (liveGizmoMode === "focal") {
    const rawDelta = focalProxy.position.clone().sub(gizmoDragStartFocal);
    if (shiftDown) rawDelta.multiplyScalar(0.1);
    if (ctrlDown) {
      rawDelta.set(Math.round(rawDelta.x), Math.round(rawDelta.y), Math.round(rawDelta.z));
    }
    liveFocal.copy(gizmoDragStartFocal).add(rawDelta);
    clampFocalInPlace(liveFocal, currentState.volume_shape);
    controls.target.copy(liveFocal);
    buildFocalCrosshair(liveFocal, currentState.volume_shape, true);
    return;
  }

  if (liveGizmoMode === "translate") {
    const delta = planeProxy.position.clone().sub(gizmoDragStartCenter);
    if (shiftDown) delta.multiplyScalar(0.1);
    if (ctrlDown) {
      if (liveGizmoSpace === "local") {
        const b = planeBasisVecs(gizmoDragStartCorners);
        if (b) {
          const du = Math.round(delta.dot(b.u));
          const dv = Math.round(delta.dot(b.v));
          const dn = Math.round(delta.dot(b.n));
          delta.copy(b.u).multiplyScalar(du).addScaledVector(b.v, dv).addScaledVector(b.n, dn);
        }
      } else {
        delta.set(Math.round(delta.x), Math.round(delta.y), Math.round(delta.z));
      }
    }
    liveCorners = gizmoDragStartCorners.map((p) => p.clone().add(delta));
    refreshPlaneVisualsFromLive();
    scheduleLivePreview();
  } else if (liveGizmoMode === "rotate") {
    const qRel = planeProxy.quaternion.clone().multiply(gizmoDragStartQuat.clone().invert());
    const wClamped = Math.max(-1, Math.min(1, qRel.w));
    let angle = 2 * Math.acos(wClamped);
    const s = Math.sqrt(Math.max(0, 1 - wClamped * wClamped));
    const axis = s > 1e-6 ? new THREE.Vector3(qRel.x / s, qRel.y / s, qRel.z / s).normalize() : new THREE.Vector3(0, 0, 1);
    if (angle > Math.PI) {
      angle = 2 * Math.PI - angle;
      axis.negate();
    }
    if (shiftDown) angle *= 0.1;
    if (ctrlDown) {
      const step = THREE.MathUtils.degToRad(5);
      angle = Math.round(angle / step) * step;
    }
    const qApp = new THREE.Quaternion().setFromAxisAngle(axis, angle);
    liveCorners = gizmoDragStartCorners.map((p) =>
      gizmoDragStartCenter.clone().add(p.clone().sub(gizmoDragStartCenter).applyQuaternion(qApp))
    );
    refreshPlaneVisualsFromLive();
    scheduleLivePreview();
  } else if (liveGizmoMode === "scale") {
    const sx = planeProxy.scale.x;
    const sy = planeProxy.scale.y;
    const sz = planeProxy.scale.z;
    // Uniform scale driven by whichever axis stem (or center uniform handle) changed most
    const devs = [
      { v: sx, d: Math.abs(sx - 1) },
      { v: sy, d: Math.abs(sy - 1) },
      { v: sz, d: Math.abs(sz - 1) },
    ].sort((a, b) => b.d - a.d);
    let k = devs[0].v;
    if (shiftDown) k = 1 + (k - 1) * 0.1;
    if (ctrlDown) k = Math.round(k / 0.05) * 0.05;
    k = Math.max(0.1, Math.min(5.0, k));
    liveCorners = gizmoDragStartCorners.map((p) =>
      gizmoDragStartCenter.clone().add(p.clone().sub(gizmoDragStartCenter).multiplyScalar(k))
    );
    refreshPlaneVisualsFromLive();
    scheduleLivePreview();
  }
});

function cancelActiveDrag() {
  clearLivePreviewTimer();
  if (transformControls.dragging && gizmoDragStartCorners) {
    gizmoDragCancelled = true;
    liveCorners = cloneCorners(gizmoDragStartCorners);
    if (gizmoDragStartFocal) liveFocal.copy(gizmoDragStartFocal);
    try {
      transformControls.reset();
    } catch (_) {}
    refreshPlaneVisualsFromLive();
    if (liveUpdateEnabled) {
      emitEvent("plane_preview", { active_plane: cornersToArray(liveCorners) });
    }
    return true;
  }
  if (activeEdgeDrag) {
    liveCorners = cloneCorners(activeEdgeDrag.startCorners);
    activeEdgeDrag = null;
    controls.enabled = true;
    refreshPlaneVisualsFromLive();
    if (liveUpdateEnabled) {
      emitEvent("plane_preview", { active_plane: cornersToArray(liveCorners) });
    }
    return true;
  }
  if (activeRollDrag) {
    cameraRollDeg = activeRollDrag.startRoll;
    activeRollDrag = null;
    controls.enabled = true;
    updateNumericHudValues();
    return true;
  }
  return false;
}

// ----------------------------------------------------------------------------- Direct 4-Edge Hinge Dragging + Alt+RDrag Roll
const EDGE_INDICES = {
  top: { drag: [0, 1], hinge: [2, 3] },
  bottom: { drag: [2, 3], hinge: [0, 1] },
  left: { drag: [0, 2], hinge: [1, 3] },
  right: { drag: [1, 3], hinge: [0, 2] },
};

function setPointerNDCFromEvent(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}

renderer.domElement.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  cancelActiveDrag();
});

renderer.domElement.addEventListener("pointerdown", (e) => {
  rootEl.focus({ preventScroll: true });

  // Right-click mid-drag cancels
  if (e.button === 2) {
    if (cancelActiveDrag()) {
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    // Alt + Right-Drag rolls camera around its viewing axis
    if (e.altKey) {
      e.preventDefault();
      e.stopPropagation();
      controls.enabled = false;
      activeRollDrag = { startX: e.clientX, startY: e.clientY, startRoll: cameraRollDeg };
      return;
    }
  }

  if (e.button !== 0 || liveGizmoMode !== "edge_drag" || !edgeHandleMeshes.length) return;
  setPointerNDCFromEvent(e);
  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObjects(edgeHandleMeshes, false);
  if (!hits.length) return;

  const edge = hits[0].object.userData.edge;
  const spec = EDGE_INDICES[edge];
  if (!spec) return;
  const startCorners = cloneCorners(liveCorners);
  const h0 = startCorners[spec.hinge[0]];
  const h1 = startCorners[spec.hinge[1]];
  const hingeVec = h1.clone().sub(h0);
  if (hingeVec.length() < 1e-6) return;
  const hingeDir = hingeVec.clone().normalize();
  const basis = planeBasisVecs(startCorners);
  if (!basis) return;
  const mEdge = startCorners[spec.drag[0]].clone().add(startCorners[spec.drag[1]]).multiplyScalar(0.5);
  const pProj = h0.clone().addScaledVector(hingeDir, mEdge.clone().sub(h0).dot(hingeDir));
  const r0 = mEdge.clone().sub(pProj);
  const span = r0.length();
  if (span < 1e-6) return;
  const r0Hat = r0.clone().divideScalar(span);
  const axis = new THREE.Vector3().crossVectors(r0Hat, basis.n).normalize();

  // Drag plane perpendicular to hinge axis (or camera-facing fallback if nearly edge-on)
  const camDir = new THREE.Vector3();
  camera.getWorldDirection(camDir);
  const planeNormalForDrag = Math.abs(camDir.dot(axis)) > 0.2 ? axis.clone() : camDir.clone().negate();
  const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(planeNormalForDrag, mEdge);

  controls.enabled = false;
  activeEdgeDrag = {
    edge,
    spec,
    startCorners,
    h0,
    axis,
    pProj,
    r0Hat,
    n0: basis.n.clone(),
    span,
    dragPlane,
  };
  e.preventDefault();
  e.stopPropagation();
});

window.addEventListener("pointermove", (e) => {
  if (activeRollDrag) {
    const dx = e.clientX - activeRollDrag.startX;
    const dy = e.clientY - activeRollDrag.startY;
    const sens = shiftDown ? 0.05 : 0.45;
    let roll = activeRollDrag.startRoll + (dx - dy) * sens;
    if (ctrlDown) roll = Math.round(roll / 5) * 5;
    setCameraRoll(roll, false);
    return;
  }

  if (activeEdgeDrag) {
    setPointerNDCFromEvent(e);
    raycaster.setFromCamera(pointerNDC, camera);
    const hitPt = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(activeEdgeDrag.dragPlane, hitPt)) return;

    const vNew = hitPt.sub(activeEdgeDrag.pProj);
    const r1 = vNew.sub(activeEdgeDrag.axis.clone().multiplyScalar(vNew.dot(activeEdgeDrag.axis)));
    if (r1.length() < Math.max(1e-4, 0.05 * activeEdgeDrag.span)) return; // degenerate guard
    const r1Hat = r1.normalize();
    let theta = Math.atan2(r1Hat.dot(activeEdgeDrag.n0), r1Hat.dot(activeEdgeDrag.r0Hat));
    if (shiftDown) theta *= 0.1;
    if (ctrlDown) {
      const step = THREE.MathUtils.degToRad(5);
      theta = Math.round(theta / step) * step;
    }

    const next = cloneCorners(activeEdgeDrag.startCorners);
    for (const idx of activeEdgeDrag.spec.drag) {
      const rel = activeEdgeDrag.startCorners[idx].clone().sub(activeEdgeDrag.h0);
      next[idx] = activeEdgeDrag.h0.clone().add(rodriguesVec(rel, activeEdgeDrag.axis, theta));
    }
    liveCorners = next;
    refreshPlaneVisualsFromLive();
    scheduleLivePreview();
    return;
  }

  // Hover highlight for edge handles
  if (liveGizmoMode === "edge_drag" && edgeHandleMeshes.length) {
    setPointerNDCFromEvent(e);
    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObjects(edgeHandleMeshes, false);
    const nextHover = hits.length ? hits[0].object : null;
    if (nextHover !== hoveredHandle) {
      if (hoveredHandle) hoveredHandle.material.color.setHex(0xfacc15);
      hoveredHandle = nextHover;
      if (hoveredHandle) hoveredHandle.material.color.setHex(0x22d3ee);
      renderer.domElement.style.cursor = hoveredHandle ? "grab" : "";
    }
  }
});

window.addEventListener("pointerup", () => {
  if (activeRollDrag) {
    activeRollDrag = null;
    controls.enabled = true;
    emitEvent("camera_roll", { camera_roll_deg: cameraRollDeg });
  }
  if (activeEdgeDrag) {
    activeEdgeDrag = null;
    controls.enabled = true;
    renderer.domElement.style.cursor = "";
    clearLivePreviewTimer();
    emitEvent("plane_update", { active_plane: cornersToArray(liveCorners) });
  }
});

// ----------------------------------------------------------------------------- Click-and-Drag Scrubbable Numeric HUD
function getHudNumericValues() {
  const xform = baseCorners && liveCorners
    ? decomposeCornersVsBase(baseCorners, liveCorners)
    : { tx: 0, ty: 0, tz: 0, rx_deg: 0, ry_deg: 0, rz_deg: 0, scale: 1 };
  return { ...xform, roll_deg: cameraRollDeg };
}

function updateNumericHudValues() {
  const vals = getHudNumericValues();
  for (const chip of scrubChips) {
    if (chip.classList.contains("editing")) continue;
    const field = chip.dataset.field;
    const inp = chip.querySelector("input");
    if (!inp || vals[field] === undefined) continue;
    inp.value = field === "scale" ? vals[field].toFixed(2) : vals[field].toFixed(1);
  }
}

function commitNumericField(field, value, emitToPython) {
  if (field === "roll_deg") {
    setCameraRoll(value, emitToPython);
    return;
  }
  if (!baseCorners || !liveCorners) return;
  const xform = decomposeCornersVsBase(baseCorners, liveCorners);
  xform[field] = value;
  if (xform.scale < 0.1) xform.scale = 0.1;
  liveCorners = applyTransformToBase(baseCorners, xform);
  refreshPlaneVisualsFromLive();
  syncGizmoAttachment();
  if (emitToPython) {
    emitEvent("plane_update", { active_plane: cornersToArray(liveCorners) });
  }
}

const chipByField = new Map();
const HUD_FIELD_ORDER = ["tx", "ty", "tz", "rx_deg", "ry_deg", "rz_deg", "scale", "roll_deg"];

function enterChipEdit(chip) {
  if (!chip) return;
  const inp = chip.querySelector("input");
  if (!inp) return;
  chip.classList.add("editing");
  inp.focus();
  inp.select();
}

for (const chip of scrubChips) {
  const field = chip.dataset.field;
  chipByField.set(field, chip);
  const sens = parseFloat(chip.dataset.sens || "0.5");
  const snap = parseFloat(chip.dataset.snap || "1");
  const minVal = chip.dataset.min !== undefined ? parseFloat(chip.dataset.min) : -Infinity;
  const maxVal = chip.dataset.max !== undefined ? parseFloat(chip.dataset.max) : Infinity;
  const inp = chip.querySelector("input");

  let scrubSession = null;

  chip.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || chip.classList.contains("editing")) return;
    e.preventDefault();
    e.stopPropagation();
    try { chip.setPointerCapture(e.pointerId); } catch (_) {}
    const curVals = getHudNumericValues();
    activeScrubCount += 1;
    scrubSession = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startVal: curVals[field] ?? 0,
      startCorners: liveCorners ? cloneCorners(liveCorners) : null,
      dragged: false,
      cancelled: false,
    };
  });

  window.addEventListener("pointermove", (e) => {
    if (!scrubSession) return;
    const dx = e.clientX - scrubSession.startX;
    const dy = e.clientY - scrubSession.startY;
    if (!scrubSession.dragged && Math.hypot(dx, dy) < 3) return;
    scrubSession.dragged = true;
    chip.classList.add("scrubbing");
    // Up (-y) and Right (+x) => positive; Down (+y) and Left (-x) => negative
    const signed = dx - dy;
    const effSens = sens * (e.shiftKey || shiftDown ? 0.1 : 1.0);
    let next = scrubSession.startVal + signed * effSens;
    if (e.ctrlKey || ctrlDown) next = Math.round(next / snap) * snap;
    next = Math.max(minVal, Math.min(maxVal, next));
    commitNumericField(field, next, false);
    if (field !== "roll_deg") scheduleLivePreview();
  });

  window.addEventListener("pointerup", (e) => {
    if (!scrubSession) return;
    try { chip.releasePointerCapture(scrubSession.pointerId); } catch (_) {}
    chip.classList.remove("scrubbing");
    activeScrubCount = Math.max(0, activeScrubCount - 1);
    const session = scrubSession;
    scrubSession = null;
    if (session.cancelled) return;
    if (!session.dragged) {
      // Click without dragging -> exact keyboard numeric entry
      enterChipEdit(chip);
    } else {
      clearLivePreviewTimer();
      const curVals = getHudNumericValues();
      commitNumericField(field, curVals[field], true);
    }
  });

  chip.addEventListener("contextmenu", (e) => {
    if (scrubSession) {
      e.preventDefault();
      scrubSession.cancelled = true;
      chip.classList.remove("scrubbing");
      clearLivePreviewTimer();
      if (field === "roll_deg") setCameraRoll(scrubSession.startVal, false);
      else if (scrubSession.startCorners) {
        liveCorners = cloneCorners(scrubSession.startCorners);
        refreshPlaneVisualsFromLive();
        syncGizmoAttachment();
        if (liveUpdateEnabled) {
          emitEvent("plane_preview", { active_plane: cornersToArray(liveCorners) });
        }
      }
    }
  });

  function finishEdit(apply) {
    if (!chip.classList.contains("editing")) return;
    chip.classList.remove("editing");
    clearLivePreviewTimer();
    if (apply) {
      const parsed = parseFloat(inp.value);
      if (Number.isFinite(parsed)) {
        const clamped = Math.max(minVal, Math.min(maxVal, parsed));
        commitNumericField(field, clamped, true);
        return;
      }
    }
    updateNumericHudValues();
  }

  inp.addEventListener("input", () => {
    if (!chip.classList.contains("editing")) return;
    const parsed = parseFloat(inp.value);
    if (!Number.isFinite(parsed)) return;
    const clamped = Math.max(minVal, Math.min(maxVal, parsed));
    commitNumericField(field, clamped, false);
    if (field !== "roll_deg") scheduleLivePreview();
  });

  inp.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Tab") {
      e.preventDefault();
      finishEdit(true);
      const curIdx = HUD_FIELD_ORDER.indexOf(field);
      const nextIdx = (curIdx + (e.shiftKey ? -1 : 1) + HUD_FIELD_ORDER.length) % HUD_FIELD_ORDER.length;
      const nextChip = chipByField.get(HUD_FIELD_ORDER[nextIdx]);
      if (nextChip) enterChipEdit(nextChip);
    } else if (e.key === "Enter") {
      e.preventDefault();
      finishEdit(true);
      inp.blur();
    } else if (e.key === "Escape") {
      e.preventDefault();
      finishEdit(false);
      inp.blur();
    }
  });
  inp.addEventListener("blur", () => finishEdit(true));
}

btnToggleHud.addEventListener("click", () => {
  const collapsed = hudBody.classList.toggle("collapsed");
  btnToggleHud.textContent = collapsed ? "▸" : "▾";
});

// ----------------------------------------------------------------------------- Camera, Roll, Focal & Clipping
function clampFocalInPlace(vec, shape) {
  vec.x = Math.max(0, Math.min(shape[0] - 1, vec.x));
  vec.y = Math.max(0, Math.min(shape[1] - 1, vec.y));
  vec.z = Math.max(0, Math.min(shape[2] - 1, vec.z));
}

function normalizeRoll(deg) {
  let r = ((deg + 180) % 360 + 360) % 360 - 180;
  if (Math.abs(r + 180) < 1e-6) r = 180;
  return r;
}

function setCameraRoll(deg, emitToPython) {
  cameraRollDeg = normalizeRoll(deg);
  updateNumericHudValues();
  if (emitToPython) {
    emitEvent("camera_roll", { camera_roll_deg: cameraRollDeg });
  }
}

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
  cameraRollDeg = 0.0;
  camera.near = Math.max(0.5, def.eye.distanceTo(target) * 0.002);
  camera.far = Math.max(2000, def.eye.distanceTo(target) * 12);
  camera.updateProjectionMatrix();
  controls.update();
  updateNumericHudValues();
}

function alignCameraNormalToPlane() {
  if (!liveCorners || !currentState) return;
  const p0 = planeCentroidVec(liveCorners);
  const basis = planeBasisVecs(liveCorners);
  if (!basis) return;
  const [sx, sy, sz] = currentState.volume_shape;
  const dist = Math.max(Math.hypot(sx, sy, sz) * 1.15, 40);
  const sign = camera.position.clone().sub(p0).dot(basis.n) >= 0 ? 1 : -1;
  camera.position.copy(p0).addScaledVector(basis.n, sign * dist);
  controls.target.copy(p0);
  controls.update();
  notifyViewerSideIfChanged();
}

function focusZoomOnFocalPoint() {
  if (!currentState) return;
  const [sx, sy, sz] = currentState.volume_shape;
  const diag = Math.hypot(sx, sy, sz);
  const dir = camera.position.clone().sub(controls.target);
  if (dir.length() < 1e-3) dir.set(1, 1, 0.7);
  dir.normalize();
  controls.target.copy(liveFocal);
  camera.position.copy(liveFocal).addScaledVector(dir, diag * 0.48);
  controls.update();
}

function computeCameraSideSign() {
  if (!liveCorners) return 1;
  const p0 = planeCentroidVec(liveCorners);
  const basis = planeBasisVecs(liveCorners);
  if (!basis) return 1;
  return camera.position.clone().sub(p0).dot(basis.n) >= 0 ? 1 : -1;
}

function updateLiveClipPlane() {
  if (!currentState || !currentState.slice_mode || !liveCorners) return;
  const p0 = planeCentroidVec(liveCorners);
  const basis = planeBasisVecs(liveCorners);
  if (!basis) return;
  const stride = Math.max(1, (currentState.voxels && currentState.voxels.stride) || 1);
  const sideSign = computeCameraSideSign();
  const flipMul = currentState.flip_cut_side ? -1 : 1;
  const nKeep = basis.n.clone().multiplyScalar(-sideSign * flipMul);
  const constant = -nKeep.dot(p0) + 0.52 * stride;
  clipPlane.set(nKeep, constant);
}

function notifyViewerSideIfChanged() {
  if (!currentState) return;
  const sideSign = computeCameraSideSign();
  if (sideSign !== lastReportedCameraSide || (currentState.slice_mode && sideSign !== currentState.viewer_side)) {
    lastReportedCameraSide = sideSign;
    currentState.viewer_side = sideSign;
    emitEvent("viewer_side_change", {
      viewer_side: sideSign,
      camera_eye: [camera.position.x, camera.position.y, camera.position.z],
    });
  }
}

controls.addEventListener("end", () => notifyViewerSideIfChanged());

// ----------------------------------------------------------------------------- Toolbar & Keyboard bindings
function updateToolbarButtons() {
  for (const btn of modeButtons) {
    btn.classList.toggle("active", btn.dataset.mode === liveGizmoMode);
  }
  if (spaceLabelEl) spaceLabelEl.textContent = liveGizmoSpace === "local" ? "Local" : "Global";
  else btnSpace.textContent = liveGizmoSpace === "local" ? "Local" : "Global";
  btnSpace.classList.toggle("active-blue", liveGizmoSpace === "local");
  btnLive.textContent = liveUpdateEnabled ? "Live: On" : "Live: Off";
  btnLive.classList.toggle("active-green", liveUpdateEnabled);
  if (currentState) {
    btnUndo.disabled = !currentState.can_undo;
    btnRedo.disabled = !currentState.can_redo;
  }
}

function setGizmoMode(mode, notifyPython = true) {
  liveGizmoMode = mode;
  syncGizmoAttachment();
  if (notifyPython) emitEvent("gizmo_mode_change", { gizmo_mode: mode });
}

function toggleGizmoSpace(notifyPython = true) {
  liveGizmoSpace = liveGizmoSpace === "local" ? "global" : "local";
  syncGizmoAttachment();
  if (notifyPython) emitEvent("gizmo_space_change", { gizmo_space: liveGizmoSpace });
}

for (const btn of modeButtons) {
  btn.addEventListener("click", () => setGizmoMode(btn.dataset.mode, true));
}
btnSpace.addEventListener("click", () => toggleGizmoSpace(true));
btnLive.addEventListener("click", () => {
  liveUpdateEnabled = !liveUpdateEnabled;
  if (!liveUpdateEnabled) clearLivePreviewTimer();
  updateToolbarButtons();
  emitEvent("live_update_change", { live_update: liveUpdateEnabled });
});
btnUndo.addEventListener("click", () => emitEvent("undo"));
btnRedo.addEventListener("click", () => emitEvent("redo"));
btnLookNormal.addEventListener("click", () => alignCameraNormalToPlane());
btnFocusZoom.addEventListener("click", () => focusZoomOnFocalPoint());
btnSnapFocal.addEventListener("click", () => emitEvent("snap_to_focal"));
btnResetView.addEventListener("click", () => {
  if (!currentState) return;
  resetCameraToVolume(currentState.volume_shape, currentState.orbit_target);
  emitEvent("camera_roll", { camera_roll_deg: 0.0 });
  notifyViewerSideIfChanged();
});
btnRollM90.addEventListener("click", () => setCameraRoll(cameraRollDeg - 90, true));
btnRoll0.addEventListener("click", () => setCameraRoll(0, true));
btnRollP90.addEventListener("click", () => setCameraRoll(cameraRollDeg + 90, true));

window.addEventListener("keydown", (e) => {
  shiftDown = e.shiftKey;
  ctrlDown = e.ctrlKey || e.metaKey;
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;

  if (e.key === "Escape") {
    cancelActiveDrag();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    emitEvent(e.shiftKey ? "redo" : "undo");
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
    e.preventDefault();
    emitEvent("redo");
    return;
  }

  const k = e.key.toLowerCase();
  if (k === "g") setGizmoMode("translate", true);
  else if (k === "r") setGizmoMode("rotate", true);
  else if (k === "s") setGizmoMode("scale", true);
  else if (k === "h") setGizmoMode("edge_drag", true);
  else if (k === "p") setGizmoMode("focal", true);
  else if (k === "l") toggleGizmoSpace(true);
  else if (k === "f" || e.code === "NumpadDecimal") focusZoomOnFocalPoint();
  else if (k === "q") setCameraRoll(cameraRollDeg - (e.shiftKey ? 5 : 15), true);
  else if (k === "e") setCameraRoll(cameraRollDeg + (e.shiftKey ? 5 : 15), true);
});

window.addEventListener("keyup", (e) => {
  shiftDown = e.shiftKey;
  ctrlDown = e.ctrlKey || e.metaKey;
});

// ----------------------------------------------------------------------------- resize & render loop
function resizeRenderer() {
  const width = Math.max(hostEl.clientWidth, 100);
  const height = Math.max(hostEl.clientHeight, 100);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}

new ResizeObserver(() => resizeRenderer()).observe(hostEl);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  // Apply optical-axis camera roll after OrbitControls.update() (zero gimbal lock / drift)
  if (Math.abs(cameraRollDeg) > 1e-6) {
    camera.rotateZ(THREE.MathUtils.degToRad(cameraRollDeg));
  }
  camera.updateMatrixWorld();
  updateLiveClipPlane();
  keyLight.position.copy(camera.position).add(new THREE.Vector3(30, 40, 60));
  renderer.render(scene, camera);
}
animate();

// ----------------------------------------------------------------------------- Streamlit render handler
function updateHudBadge(args) {
  const count = (args.voxels && args.voxels.count) || 0;
  const stride = (args.voxels && args.voxels.stride) || 1;
  const span = fixedBoxSpan.toFixed(1);
  if (args.slice_mode) {
    badgeModeEl.textContent = "SLICE CUTOUT";
    badgeModeEl.className = "hud-pill pill-slice";
  } else {
    badgeModeEl.textContent = "SOLID VOXELS";
    badgeModeEl.className = "hud-pill pill-solid";
  }
  const resTag = stride === 1 ? "1:1 native" : `1:${stride}`;
  badgeInfoEl.textContent = `${count.toLocaleString()} voxels (${resTag}) · ref box ${span} vox`;
}

function onRender(args) {
  const height = args.height || 580;
  if (rootEl.style.height !== `${height}px`) {
    rootEl.style.height = `${height}px`;
    setFrameHeight(height);
    resizeRenderer();
  }

  const prevShapeKey = currentVolumeShapeKey;
  const shapeKey = (args.volume_shape || []).join("x");
  currentState = args;

  fixedBoxSpan = (args.extending_box && args.extending_box.span) || 1.15 * Math.max(...(args.volume_shape || [32]));
  const handledId = Number(args.last_handled_event_id || 0);
  const dragging = isUserDragging();
  const serverCaughtUp = handledId >= lastSentPlaneEventId;

  if (!dragging && serverCaughtUp) {
    liveCorners = cornersFromArray(args.active_plane);
    baseCorners = cornersFromArray(args.base_plane || args.active_plane);
  }
  if (!dragging && args.focal_point && args.focal_point.length === 3) {
    liveFocal.set(args.focal_point[0], args.focal_point[1], args.focal_point[2]);
  }
  liveGizmoMode = args.gizmo_mode || "translate";
  liveGizmoSpace = args.gizmo_space || "global";
  if (typeof args.live_update === "boolean") {
    liveUpdateEnabled = args.live_update;
  }
  if (!activeRollDrag && typeof args.camera_roll_deg === "number" && Number.isFinite(args.camera_roll_deg)) {
    cameraRollDeg = normalizeRoll(args.camera_roll_deg);
  }
  if (lastReportedCameraSide === null && typeof args.viewer_side === "number") {
    lastReportedCameraSide = args.viewer_side;
  }

  if (shapeKey !== prevShapeKey) {
    currentVolumeShapeKey = shapeKey;
    buildBounds(args.volume_shape);
    resetCameraToVolume(args.volume_shape, args.orbit_target);
    cameraInitialized = true;
  } else if (!cameraInitialized) {
    resetCameraToVolume(args.volume_shape, args.orbit_target);
    cameraInitialized = true;
  } else if (!dragging && args.focal_active && args.orbit_target) {
    controls.target.set(args.orbit_target[0], args.orbit_target[1], args.orbit_target[2]);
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

  buildMirrorVisuals(args.mirror_plane, args.volume_shape);
  if (!dragging && serverCaughtUp) {
    refreshPlaneVisualsFromLive();
    syncGizmoAttachment();
  } else {
    updateLiveClipPlane();
    updateToolbarButtons();
  }
  updateHudBadge(args);

  if (args.camera_command && args.camera_command.id !== lastCameraCommandId) {
    lastCameraCommandId = args.camera_command.id;
    if (args.camera_command.type === "look_normal") alignCameraNormalToPlane();
    else if (args.camera_command.type === "focus_zoom") focusZoomOnFocalPoint();
    else if (args.camera_command.type === "reset_camera") resetCameraToVolume(args.volume_shape, args.orbit_target);
  }
}

window.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "streamlit:render") return;
  onRender(event.data.args || {});
});

postToStreamlit("streamlit:componentReady", { apiVersion: 1 });
setFrameHeight(580);
resizeRenderer();
