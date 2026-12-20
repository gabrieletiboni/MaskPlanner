// Powder deposition, as an illustration. Every waypoint is a gun spraying a cone along its direction. The cone's
// footprint on the surface is a disc of radius R around the waypoint; powder lands inside it, most at the centre
// and none at the rim. Powder only adds up: it never moves once it has landed.
//
// A surface point is usually reached by a few passes of the gun (neighbouring lines of a raster overlap). For each
// mesh vertex we keep up to three passes, each with the moment the gun goes by and the amount it leaves. The
// shader adds up the passes that have already happened. An amount of 1 is full cover; anything above looks the same.

export interface Deposition {
  /** per vertex, the time (0..1 along the playback) of up to three passes */
  time: Float32Array;
  /** per vertex, the amount each pass leaves */
  amount: Float32Array;
  /** half the time a pass takes to cross a point, in playback units */
  halfWidth: number;
}

const PASSES = 3;

class Passes {
  count: Uint8Array;
  last: Float32Array;
  amount: Float32Array;
  timeSum: Float32Array;
  reached = 0;
  constructor(
    n: number,
    private gap: number,
  ) {
    this.count = new Uint8Array(n);
    this.last = new Float32Array(n);
    this.amount = new Float32Array(n * PASSES);
    this.timeSum = new Float32Array(n * PASSES);
  }
  add(v: number, u: number, w: number) {
    let c = this.count[v];
    if (c === 0) this.reached++;
    if (c === 0 || (u - this.last[v] > this.gap && c < PASSES)) c = ++this.count[v];
    this.last[v] = u;
    const k = v * PASSES + c - 1;
    this.amount[k] += w;
    this.timeSum[k] += w * u;
  }
  finish(halfWidth: number): Deposition {
    const time = new Float32Array(this.amount.length).fill(2);
    for (let k = 0; k < time.length; k++) if (this.amount[k] > 0) time[k] = this.timeSum[k] / this.amount[k];
    return { time, amount: this.amount, halfWidth };
  }
}

/**
 * @param pos     mesh vertex positions (xyz)
 * @param nrm     mesh vertex normals (xyz)
 * @param path    waypoints, 6 values each: position and unit spray direction
 * @param ids     path id of every waypoint
 * @param u       playback time of every waypoint, ascending
 * @param radius  radius of the cone's footprint on the surface
 */
export function deposit(
  pos: Float32Array,
  nrm: Float32Array,
  path: Float32Array,
  ids: Uint8Array,
  u: Float32Array,
  radius: number,
): Deposition {
  const n = pos.length / 3;
  const m = ids.length;

  // uniform grid over the vertices, cells as wide as the footprint radius
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i++) {
    const k = i % 3;
    if (pos[i] < min[k]) min[k] = pos[i];
    if (pos[i] > max[k]) max[k] = pos[i];
  }
  const dim = [0, 1, 2].map((k) => Math.max(1, Math.floor((max[k] - min[k]) / radius) + 1));
  const cellOf = (x: number, y: number, z: number) =>
    (Math.floor((z - min[2]) / radius) * dim[1] + Math.floor((y - min[1]) / radius)) * dim[0] + Math.floor((x - min[0]) / radius);
  const start = new Uint32Array(dim[0] * dim[1] * dim[2] + 1);
  const cell = new Uint32Array(n);
  for (let v = 0; v < n; v++) start[(cell[v] = cellOf(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2])) + 1]++;
  for (let c = 0; c < start.length - 1; c++) start[c + 1] += start[c];
  const fill = start.slice(0, -1);
  const order = new Uint32Array(n);
  for (let v = 0; v < n; v++) order[fill[cell[v]]++] = v;

  // length of path each waypoint stands for, so that sparse and dense paths leave the same amount
  const step = new Float32Array(m);
  let total = 0;
  for (let i = 0; i + 1 < m; i++) {
    if (ids[i] !== ids[i + 1]) continue;
    const d = Math.hypot(path[i * 6 + 6] - path[i * 6], path[i * 6 + 7] - path[i * 6 + 1], path[i * 6 + 8] - path[i * 6 + 2]);
    step[i] += d / 2;
    step[i + 1] += d / 2;
    total += d;
  }
  const halfWidth = Math.max(0.002, radius / Math.max(total, 1e-6));
  // with this profile, a point right under a straight pass receives 16R/15 in total: that is full cover
  const full = (16 * radius) / 15;
  const r2max = radius * radius;
  const reach = radius * 1.2;

  // Mesh normals are not always consistently oriented, so powder is also accumulated ignoring which way the
  // surface faces; that version is used when the oriented one misses much of the surface.
  const facing = new Passes(n, 4 * halfWidth);
  const either = new Passes(n, 4 * halfWidth);
  for (let i = 0; i < m; i++) {
    const px = path[i * 6];
    const py = path[i * 6 + 1];
    const pz = path[i * 6 + 2];
    const dx = path[i * 6 + 3];
    const dy = path[i * 6 + 4];
    const dz = path[i * 6 + 5];
    const cx = Math.floor((px - min[0]) / radius);
    const cy = Math.floor((py - min[1]) / radius);
    const cz = Math.floor((pz - min[2]) / radius);
    for (let z = Math.max(0, cz - 2); z <= Math.min(dim[2] - 1, cz + 2); z++)
      for (let y = Math.max(0, cy - 2); y <= Math.min(dim[1] - 1, cy + 2); y++)
        for (let x = Math.max(0, cx - 2); x <= Math.min(dim[0] - 1, cx + 2); x++) {
          const c = (z * dim[1] + y) * dim[0] + x;
          for (let j = start[c]; j < start[c + 1]; j++) {
            const v = order[j];
            const vx = pos[v * 3] - px;
            const vy = pos[v * 3 + 1] - py;
            const vz = pos[v * 3 + 2] - pz;
            const along = vx * dx + vy * dy + vz * dz;
            if (along > reach || along < -reach) continue;
            const r2 = vx * vx + vy * vy + vz * vz - along * along;
            if (r2 >= r2max) continue;
            const f = nrm[v * 3] * dx + nrm[v * 3 + 1] * dy + nrm[v * 3 + 2] * dz;
            if (f > -0.2 && f < 0.2) continue;
            const k = 1 - r2 / r2max;
            const w = (k * k * step[i]) / full;
            either.add(v, u[i], w);
            if (f <= -0.2) facing.add(v, u[i], w);
          }
        }
  }
  return (facing.reached >= 0.9 * either.reached ? facing : either).finish(halfWidth);
}
