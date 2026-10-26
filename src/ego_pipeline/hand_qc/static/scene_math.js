/** Geometry helpers keep OpenCV coordinates: +X right, +Y down, +Z forward. */
export const BONES = Array.from({length: 5}, (_, finger) => {
  const start = finger * 4 + 1;
  return [[0, start], [start, start + 1], [start + 1, start + 2], [start + 2, start + 3]];
}).flat();

export const finitePoint = (point) => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
export const finiteRotation = (rotation) => Array.isArray(rotation) && rotation.length === 3 && rotation.every(finitePoint);
export const add = (a, b) => a.map((v, i) => v + b[i]);
export const subtract = (a, b) => a.map((v, i) => v - b[i]);
export const distance = (a, b) => Math.hypot(...subtract(a, b));
export const rotate = (rotation, point) => rotation.map((row) => row.reduce((sum, value, i) => sum + value * point[i], 0));
export const transform = (rotation, position, point) => add(rotate(rotation, point), position);

/** Fit all projected box corners, accounting for perspective depth and viewport aspect. */
export function perspectiveFit(minimum, maximum, {
  direction = [0, -0.05, -1], up = [0, -1, 0], verticalFov = 40, aspect = 1, fill = 0.75,
} = {}) {
  if (!finitePoint(minimum) || !finitePoint(maximum)) return null;
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const normalized = (p) => { const length = Math.hypot(...p); return p.map((v) => v / length); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const backward = normalized(direction), right = normalized(cross(up, backward));
  const screenUp = cross(backward, right);
  const center = minimum.map((value, i) => (value + maximum[i]) / 2);
  const tanVertical = Math.tan(verticalFov * Math.PI / 360), tanHorizontal = tanVertical * Math.max(aspect, 0.01);
  let range = 0.02;
  for (let mask = 0; mask < 8; mask++) {
    const relative = minimum.map((value, i) => ((mask & (1 << i)) ? maximum[i] : value) - center[i]);
    const depth = dot(relative, backward);
    range = Math.max(range, depth + Math.abs(dot(relative, right)) / (tanHorizontal * fill),
      depth + Math.abs(dot(relative, screenUp)) / (tanVertical * fill));
  }
  return {center, position: add(center, backward.map((value) => value * range)), distance: range,
    right, screenUp, backward};
}

export function centeredHand(points, offset = [0, 0, 0]) {
  if (!Array.isArray(points) || points.length !== 21 || !points.every(finitePoint)) return null;
  return points.map((point) => add(subtract(point, points[0]), offset));
}

/** Actual wrist-centred extent; invalid hands never contribute invented points. */
export function handExtent(frame, variant = 'exported') {
  const g = variant === 'raw' ? frame?.geometry?.raw : frame?.geometry;
  const valid = variant === 'raw' ? g?.valid : frame?.hands?.map(hand => hand.valid);
  let extent = 0;
  for (let h = 0; h < 2; h++) {
    if (!valid?.[h]) continue;
    const points = centeredHand(g?.joints_camera?.[h]);
    if (points) for (const point of points) extent = Math.max(extent, Math.hypot(...point));
  }
  return extent;
}

/** Reserve both hand slots in camera bounds, even when only one is observed. */
export function handSlotLayout(observedSize, previousSize = 0) {
  const measured = Number.isFinite(observedSize) && observedSize > .06 ? observedSize : .06;
  const previous = Number.isFinite(previousSize) && previousSize > 0 ? previousSize : 0;
  const grows = previous > 0 && measured > previous * 1.25;
  const size = !previous || grows ? measured : previous;
  return {size, grows, bounds: [[-2.1 * size, -size, -size], [2.1 * size, size, size]]};
}

export function axisSegments(position, rotation, size) {
  if (!finitePoint(position) || !finiteRotation(rotation)) return [];
  return [0, 1, 2].map((axis) => [position, transform(rotation, position, [0, 1, 2].map((j) => j === axis ? size : 0))]);
}

export function frustumSegments(intrinsics, depth) {
  const k = intrinsics;
  if (!k || ![k.width, k.height, k.fx, k.fy, k.cx, k.cy, depth].every(Number.isFinite) ||
      Math.min(k.width, k.height, k.fx, k.fy, depth) <= 0) return [];
  const corners = [[0, 0], [k.width, 0], [k.width, k.height], [0, k.height]]
    .map(([u, v]) => [(u - k.cx) / k.fx * depth, (v - k.cy) / k.fy * depth, depth]);
  return corners.flatMap((point, i) => [[[0, 0, 0], point], [point, corners[(i + 1) % 4]]]);
}

export function trajectorySegments(frames, segmentId, variant = 'exported', maxGap = 0.2) {
  const result = {camera: [], left: [], right: []};
  for (let i = 1; i < (frames || []).length; i++) {
    const a = frames[i - 1], b = frames[i];
    const ca = a.geometry?.camera, cb = b.geometry?.camera;
    if (!ca?.valid || !cb?.valid || cb.break_before || ca.segment_id !== segmentId || cb.segment_id !== segmentId ||
        b.frame_index !== a.frame_index + 1 || b.timestamp_s <= a.timestamp_s ||
        b.timestamp_s - a.timestamp_s > maxGap) continue;
    if (finitePoint(ca.position) && finitePoint(cb.position)) result.camera.push([ca.position, cb.position]);
    const ga = variant === 'raw' ? a.geometry?.raw : a.geometry;
    const gb = variant === 'raw' ? b.geometry?.raw : b.geometry;
    for (let h = 0; h < 2; h++) {
      const side = h ? 'right' : 'left';
      const ha = variant === 'raw' ? {valid: ga?.valid?.[h], inferred: ga?.inferred?.[h]} : a.hands?.[h];
      const hb = variant === 'raw' ? {valid: gb?.valid?.[h], inferred: gb?.inferred?.[h]} : b.hands?.[h];
      const p = ga?.world_joints?.[h]?.[0], q = gb?.world_joints?.[h]?.[0];
      if (!ha?.valid || !hb?.valid || ha.inferred !== hb.inferred ||
          a.hands?.[h]?.segment_id !== b.hands?.[h]?.segment_id ||
          (variant === 'raw' && ga?.segment_ids?.[h] !== gb?.segment_ids?.[h]) ||
          (variant === 'raw' && gb?.motion?.[`${side}_speed`] == null) ||
          (ha.segment_id !== undefined && ha.segment_id !== hb.segment_id) ||
          !finitePoint(p) || !finitePoint(q)) continue;
      result[side].push([p, q]);
    }
  }
  return result;
}

export function unitLabel(scale) {
  if (scale?.status === 'metric_calibrated') return '标定米';
  if (scale?.status === 'metric_estimated') return '模型估计米';
  return '相对单位';
}
