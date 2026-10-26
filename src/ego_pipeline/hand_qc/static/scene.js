import * as THREE from './vendor/three.module.js';
import {OrbitControls} from './vendor/OrbitControls.js';
import {
  BONES, finitePoint, finiteRotation, add, distance, centeredHand,
  axisSegments, frustumSegments, transform, trajectorySegments, unitLabel, perspectiveFit, handExtent, handSlotLayout,
} from './scene_math.js';

const COLORS = {left: '#46b5ff', right: '#ff786c', camera: '#f2f6fa', between: '#ffcf68', axes: ['#ff7773', '#78db95', '#72adff']};
const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const v3 = (p) => new THREE.Vector3(...p);

function removeObjects(group) {
  for (const object of [...group.children]) {
    object.traverse((child) => {
      child.geometry?.dispose();
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material?.dispose();
    });
    group.remove(object);
  }
}

function lineObject(color, dashed = false, size = 1) {
  const geometry = new THREE.BufferGeometry();
  const material = dashed
    ? new THREE.LineDashedMaterial({color, dashSize: size * 0.035, gapSize: size * 0.022})
    : new THREE.LineBasicMaterial({color});
  const object = new THREE.LineSegments(geometry, material);
  object.frustumCulled = false;
  return object;
}

// Keep the GPU buffers while a video is playing. Only a larger frame/window needs new buffers.
function updatePositions(object, points, dashed = false) {
  const geometry = object.geometry;
  let position = geometry.getAttribute('position');
  if (!position || position.count < points.length) {
    if (position) geometry.dispose();
    const capacity = Math.max(2, 2 ** Math.ceil(Math.log2(Math.max(points.length, 1))));
    position = new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', position);
    if (dashed) geometry.setAttribute('lineDistance',
      new THREE.BufferAttribute(new Float32Array(capacity), 1).setUsage(THREE.DynamicDrawUsage));
  }
  for (let i = 0; i < points.length; i++) position.setXYZ(i, ...points[i]);
  position.needsUpdate = true;
  geometry.setDrawRange(0, points.length);
  if (dashed) {
    const distances = geometry.getAttribute('lineDistance');
    let length = 0;
    for (let i = 0; i < points.length; i += 2) {
      distances.setX(i, length);
      length += distance(points[i], points[i + 1]);
      distances.setX(i + 1, length);
    }
    distances.needsUpdate = true;
  }
}

function createViewport(container, {direction = [0, -0.05, -1], fill = .76} = {}) {
  if (!container) throw new Error('没有提供 3D 容器');
  container.style.position = 'relative';
  container.style.minHeight = '220px';
  container.style.overflow = 'hidden';
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, powerPreference: 'low-power'});
  renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
  renderer.setClearColor('#111b25', 1);
  renderer.domElement.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;';
  renderer.domElement.setAttribute('aria-label', '三维标注，可拖动旋转、滚轮缩放、右键平移');
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.0001, 10000);
  // The data stays in OpenCV's right/down/forward axes. Only the inspection camera looks along -Z.
  camera.up.set(0, -1, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.minDistance = 0.005;
  const content = new THREE.Group(), environment = new THREE.Group();
  scene.add(environment, content);
  let labels = [], labelCount = 0, frameId = null, disposed = false, fitted = false;
  const objectPools = new Map();
  let gridKey = null;
  let bounds = new THREE.Box3(), initial = null;
  const badge = document.createElement('div');
  badge.style.cssText = 'position:absolute;left:10px;top:8px;right:10px;font:12px/1.6 system-ui;color:#b9cddd;pointer-events:none;z-index:1;';
  const message = document.createElement('div');
  message.style.cssText = 'position:absolute;left:15px;right:15px;top:46%;text-align:center;color:#bdcddd;font:13px/1.6 system-ui;pointer-events:none;';
  container.append(badge, message);

  function render() {
    frameId = null;
    if (disposed) return;
    renderer.render(scene, camera);
    const width = renderer.domElement.clientWidth, height = renderer.domElement.clientHeight;
    camera.updateMatrixWorld();
    for (const label of labels.slice(0, labelCount)) {
      const projected = v3(label.position).project(camera);
      const visible = projected.z >= -1 && projected.z <= 1 && Math.abs(projected.x) < 1 && Math.abs(projected.y) < 1;
      label.element.hidden = !visible;
      label.element.style.left = `${(projected.x + 1) * width / 2}px`;
      label.element.style.top = `${(1 - projected.y) * height / 2}px`;
    }
  }
  function schedule() { if (!disposed && frameId === null) frameId = requestAnimationFrame(render); }
  function resize() {
    const width = Math.max(container.clientWidth, 1), height = Math.max(container.clientHeight, 220);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    schedule();
  }
  controls.addEventListener('change', schedule);
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();

  function label(text, position, color = '#dce8f2') {
    let item = labels[labelCount++];
    if (!item) {
      const element = document.createElement('span');
      element.style.cssText = 'position:absolute;transform:translate(-50%,-100%);padding:2px 5px;border-radius:4px;background:#101b25d9;white-space:nowrap;font:11px/1.5 ui-monospace,monospace;pointer-events:none;';
      container.append(element);
      item = {element};
      labels.push(item);
    }
    if (item.element.textContent !== text) item.element.textContent = text;
    if (item.color !== color) { item.element.style.color = color; item.color = color; }
    item.position = position;
    item.element.hidden = false;
  }
  function clearContent(release = false) {
    if (release) {
      removeObjects(content);
      objectPools.clear();
      for (const label of labels) label.element.remove();
      labels = [];
    } else {
      for (const pool of objectPools.values()) {
        pool.used = 0;
        for (const entry of pool.entries) entry.object.visible = false;
      }
      for (const label of labels) label.element.hidden = true;
    }
    labelCount = 0;
    bounds.makeEmpty();
    message.textContent = '';
  }
  function pooledObject(key, create) {
    let pool = objectPools.get(key);
    if (!pool) { pool = {entries: [], used: 0}; objectPools.set(key, pool); }
    let entry = pool.entries[pool.used++];
    if (!entry) {
      entry = {object: create(), source: null};
      pool.entries.push(entry);
      content.add(entry.object);
    }
    entry.object.visible = true;
    return entry;
  }
  function lines(segments, color, dashed = false, scale = 1) {
    const entry = pooledObject(`lines:${color}:${dashed}`, () => lineObject(color, dashed, scale));
    if (entry.source !== segments) {
      const good = segments.filter((segment) => segment?.length === 2 && segment.every(finitePoint));
      updatePositions(entry.object, good.flat(), dashed);
      entry.source = segments;
    }
    if (dashed) {
      entry.object.material.dashSize = scale * .035;
      entry.object.material.gapSize = scale * .022;
    }
    for (const point of segments.flat()) if (finitePoint(point)) bounds.expandByPoint(v3(point));
  }
  function points(items, color) {
    const good = items.filter(finitePoint);
    if (!good.length) return;
    const entry = pooledObject(`points:${color}`, () => {
      const object = new THREE.Points(new THREE.BufferGeometry(),
        new THREE.PointsMaterial({color, size: 4, sizeAttenuation: false}));
      object.frustumCulled = false;
      return object;
    });
    updatePositions(entry.object, good);
    good.forEach((p) => bounds.expandByPoint(v3(p)));
  }
  function axes(position, rotation, size) {
    axisSegments(position, rotation, size).forEach((segment, i) => {
      lines([segment], COLORS.axes[i]);
      label(['X', 'Y', 'Z'][i], segment[1], COLORS.axes[i]);
    });
  }
  function grid(size, unit) {
    const step = 10 ** Math.floor(Math.log10(Math.max(size, 1e-5))) / 2;
    if (gridKey === step) {
      const text = `${unit} · 网格 ${Number(step.toPrecision(3))} · XYZ 右/下/前`;
      if (badge.textContent !== text) badge.textContent = text;
      return;
    }
    removeObjects(environment);
    gridKey = step;
    const divisions = 10, gridSize = step * divisions;
    const object = new THREE.GridHelper(gridSize, divisions, '#496276', '#263b4d');
    object.material.transparent = true;
    object.material.opacity = 0.55;
    environment.add(object);
    badge.textContent = `${unit} · 网格 ${Number(step.toPrecision(3))} · XYZ 右/下/前`;
  }
  function includeBounds(points) {
    for (const point of points) if (finitePoint(point)) bounds.expandByPoint(v3(point));
  }
  function fit(force = false) {
    if ((fitted && !force) || bounds.isEmpty()) return;
    const fittedBounds = perspectiveFit(bounds.min.toArray(), bounds.max.toArray(), {
      direction, verticalFov: camera.fov, aspect: camera.aspect, fill,
    });
    const center = v3(fittedBounds.center), range = fittedBounds.distance;
    camera.position.copy(v3(fittedBounds.position));
    controls.target.copy(center);
    camera.near = Math.max(range / 10000, 0.000001);
    camera.far = Math.max(range * 1000, 100);
    camera.updateProjectionMatrix();
    controls.update();
    controls.saveState();
    initial = {position: camera.position.clone(), target: center.clone()};
    fitted = true;
  }
  return {
    clearContent, lines, points, axes, label, grid, fit, includeBounds, schedule,
    setMessage(text) { message.textContent = text; },
    reset() {
      if (initial) { camera.position.copy(initial.position); controls.target.copy(initial.target); controls.update(); }
      else fit(true);
      schedule();
    },
    clear() { clearContent(true); removeObjects(environment); gridKey = null; badge.textContent = ''; fitted = false; initial = null; schedule(); },
    dispose() {
      disposed = true;
      if (frameId !== null) cancelAnimationFrame(frameId);
      observer.disconnect(); controls.dispose(); clearContent(true); removeObjects(environment);
      renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove(); badge.remove(); message.remove();
    },
  };
}

function skeleton(view, joints, handIndex, inferred, scale) {
  if (!Array.isArray(joints) || joints.length !== 21 || !joints.every(finitePoint)) return;
  const color = handIndex ? COLORS.right : COLORS.left;
  view.lines(BONES.map(([a, b]) => [joints[a], joints[b]]), color, inferred, scale);
  view.points(joints, color);
}

function cameraIcon(view, position, rotation, size, intrinsics, showAxes) {
  if (!finitePoint(position) || !finiteRotation(rotation)) return;
  const local = [[-size, -size * .65, 0], [size, -size * .65, 0], [size, size * .65, 0], [-size, size * .65, 0]];
  const outline = local.map((p, i) => [p, local[(i + 1) % 4]]);
  const forward = [[0, 0, 0], [0, 0, size * 4]];
  const arrow = [forward, [[-size * .4, 0, size * 3.3], forward[1]], [[size * .4, 0, size * 3.3], forward[1]]];
  view.lines([...outline, ...arrow, ...frustumSegments(intrinsics, size * 5)].map((segment) =>
    segment.map((point) => transform(rotation, position, point))), COLORS.camera);
  view.points([position], COLORS.camera);
  view.label('相机', position, COLORS.camera);
  if (showAxes) view.axes(position, rotation, size * 2.7);
}

/**
 * metadata: {geometry: report.geometry, projection: report.vision.projection, frames: currentWindowFrames}.
 * options.variant is "exported" (the inspected file) or "raw" (explicit optional comparison file).
 */
export function createGeometryViews({handContainer, sceneContainer, onStatus = () => {}}) {
  let hands, scene;
  try {
    hands = createViewport(handContainer, {direction: [0, -0.05, -1], fill: .76});
    // A side/overhead inspection angle separates the camera and wrists along +Z.
    scene = createViewport(sceneContainer, {direction: [1, -.55, -.65], fill: .72});
  } catch (error) {
    hands?.dispose(); scene?.dispose();
    for (const container of [handContainer, sceneContainer]) {
      if (!container) continue;
      const element = document.createElement('p');
      element.textContent = '当前浏览器无法启动 3D；视频、数值和统计仍可使用。';
      element.style.cssText = 'padding:30px 16px;color:#bccddd;text-align:center;';
      container.append(element);
    }
    onStatus({available: false, message: 'WebGL 不可用', detail: String(error)});
    return {available: false, update() {}, setMode() {}, setOptions() {}, reset() {}, clear() {}, dispose() {}};
  }
  let mode = 'camera', frame = null, metadata = {}, lastSegment = null;
  let trajectoryCache = null, handWindowCache = null, handLayoutSize = 0;
  const options = {skeleton: true, axes: true, trajectory: true, distances: true, variant: 'exported'};

  function pathsFor(segment, maxGap) {
    if (!trajectoryCache || trajectoryCache.frames !== metadata.frames || trajectoryCache.segment !== segment ||
        trajectoryCache.variant !== options.variant || trajectoryCache.maxGap !== maxGap) {
      trajectoryCache = {frames: metadata.frames, segment, variant: options.variant, maxGap,
        paths: trajectorySegments(metadata.frames, segment, options.variant, maxGap)};
    }
    return trajectoryCache.paths;
  }

  function redraw() {
    hands.clearContent(); scene.clearContent();
    if (!frame?.geometry) {
      hands.setMessage('当前时刻没有可显示的 3D 关节'); scene.setMessage('当前时刻没有可显示的相机位姿与测距');
      hands.schedule(); scene.schedule(); return;
    }
    const base = frame.geometry, raw = options.variant === 'raw';
    const g = raw ? base.raw : base;
    const info = metadata.geometry || metadata;
    const scale = raw ? (info.raw_hand_scale || info.hand_scale) : info.hand_scale;
    const valid = raw ? g?.valid : frame.hands?.map((h) => h.valid);
    const inferred = raw ? g?.inferred : frame.hands?.map((h) => h.inferred);
    const joints = g?.joints_camera;
    if (!handWindowCache || handWindowCache.frames !== metadata.frames || handWindowCache.variant !== options.variant) {
      let extent = 0;
      for (const row of metadata.frames || []) extent = Math.max(extent, handExtent(row, options.variant));
      handWindowCache = {frames: metadata.frames, variant: options.variant, extent};
    }
    const layout = handSlotLayout(Math.max(handWindowCache.extent, handExtent(frame, options.variant)), handLayoutSize);
    handLayoutSize = layout.size;
    const handSize = layout.size;
    hands.grid(handSize, `${unitLabel(scale)} · 腕部居中，仅比较手形`);
    // Bounds only: no fake hand or invisible geometry is added to the scene.
    hands.includeBounds(layout.bounds);
    if (!g) hands.setMessage('此来源未提供原始对照版本');
    let drawn = 0;
    for (let h = 0; h < 2; h++) {
      if (!valid?.[h]) continue;
      const centered = centeredHand(joints?.[h], [(h ? 1 : -1) * handSize * 1.1, 0, 0]);
      if (!centered) continue;
      if (options.skeleton) skeleton(hands, centered, h, inferred?.[h], handSize);
      if (options.axes) hands.axes(centered[0], g.wrist_rotations_camera?.[h] || IDENTITY, handSize * .35);
      hands.label(h ? '右手' : '左手', add(centered[0], [0, handSize * .18, 0]), h ? COLORS.right : COLORS.left);
      drawn++;
    }
    if (!drawn && g) hands.setMessage('当前帧没有有效手部标注');
    hands.fit(layout.grows); hands.schedule();

    const c = base.camera;
    const worldMode = mode !== 'camera';
    const cameraValid = c?.valid && finitePoint(c.position) && finiteRotation(c.rotation);
    const worldHands = mode === 'fused' ? g?.world_joints : null;
    const useWorld = mode === 'fused' && Array.isArray(worldHands) && cameraValid;
    const position = worldMode ? c?.position : [0, 0, 0];
    const rotation = worldMode ? c?.rotation : IDENTITY;
    const rightJoints = mode === 'camera' ? joints : useWorld ? worldHands : null;
    const points = (rightJoints || []).flatMap((p) => p || []).filter(finitePoint);
    const paths = options.trajectory && worldMode && cameraValid
      ? pathsFor(c.segment_id, info.max_gap_s || .2)
      : {camera: [], left: [], right: []};
    const trailPoints = paths.camera.flat();
    // Relative camera tracks may have any scale. Size the icon/grid from the current segment,
    // rather than accidentally drawing a millimetre-sized icon on a large relative trajectory.
    const origin = finitePoint(position) ? position : [0, 0, 0];
    const rightSize = Math.max(...points.map((p) => distance(p, origin)),
      ...trailPoints.map((p) => distance(p, origin)), 0.3);
    const worldScale = info.camera_scale;
    scene.grid(rightSize, worldMode ? `${unitLabel(worldScale)} · ${mode === 'fused' ? '共同世界' : '相机世界轨迹'}` : `${unitLabel(scale)} · 相机坐标测距`);
    if (worldMode && !cameraValid) scene.setMessage('当前帧没有有效相机位姿');
    else if (mode === 'fused' && !useWorld) scene.setMessage('相机与所选手部版本未建立共同尺度');
    else if (mode === 'camera' && !g) scene.setMessage('此来源未提供原始对照版本');
    if (!worldMode || cameraValid) {
      const intrinsics = metadata.projection?.enabled ? metadata.projection.intrinsics : null;
      cameraIcon(scene, position, rotation, rightSize * .035, intrinsics, options.axes);
    }
    if (options.skeleton && rightJoints) for (let h = 0; h < 2; h++) {
      if (valid?.[h]) skeleton(scene, rightJoints[h], h, inferred?.[h], rightSize);
    }
    if (options.axes && !worldMode) scene.axes([0, 0, 0], IDENTITY, rightSize * .2);
    if (options.distances && rightJoints && finitePoint(position)) {
      const wrists = rightJoints.map((j, h) => valid?.[h] && finitePoint(j?.[0]) ? j[0] : null);
      const d = g?.distances || {};
      const unit = unitLabel(scale);
      const items = [
        {a: position, b: wrists[0], value: d.camera_left, color: COLORS.left, inferred: inferred?.[0], title: '相机→左腕'},
        {a: position, b: wrists[1], value: d.camera_right, color: COLORS.right, inferred: inferred?.[1], title: '相机→右腕'},
        {a: wrists[0], b: wrists[1], value: d.left_right, color: COLORS.between, inferred: inferred?.some(Boolean), title: '双腕'},
      ];
      for (const item of items) if (finitePoint(item.a) && finitePoint(item.b) && Number.isFinite(item.value)) {
        scene.lines([[item.a, item.b]], item.color, item.inferred, rightSize);
        scene.label(`${item.title} ${item.value.toFixed(3)} ${unit}${item.inferred ? ' · 补全' : ''}`,
          item.a.map((v, i) => (v + item.b[i]) / 2), item.color);
      }
    }
    if (options.trajectory && worldMode && cameraValid) {
      scene.lines(paths.camera, '#9babb9');
      if (useWorld) { scene.lines(paths.left, COLORS.left); scene.lines(paths.right, COLORS.right); }
    }
    if (worldMode && cameraValid && lastSegment !== c.segment_id) {
      scene.fit(true); lastSegment = c.segment_id;
    } else scene.fit();
    scene.schedule();
  }
  onStatus({available: true, message: '3D 已就绪'});
  return {
    available: true,
    update(nextFrame, nextMetadata = {}) { frame = nextFrame; metadata = nextMetadata; redraw(); },
    setMode(next) {
      if (!['camera', 'world', 'fused'].includes(next)) return;
      if (mode !== next) { scene.clear(); lastSegment = null; }
      mode = next; redraw();
    },
    setOptions(next = {}) {
      const variantChanged = next.variant && next.variant !== options.variant;
      for (const key of Object.keys(options)) if (key in next) options[key] = next[key];
      if (variantChanged) { hands.clear(); scene.clear(); lastSegment = null; handLayoutSize = 0; handWindowCache = null; }
      redraw();
    },
    reset() { hands.fit(true); scene.fit(true); hands.reset(); scene.reset(); },
    clear() { frame = null; metadata = {}; lastSegment = null; trajectoryCache = null; handWindowCache = null; handLayoutSize = 0; hands.clear(); scene.clear(); },
    dispose() { hands.dispose(); scene.dispose(); },
  };
}
