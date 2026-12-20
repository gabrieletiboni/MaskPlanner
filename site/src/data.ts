// Loader for the compact sample binaries written by pipeline/export.py.
// Layout: [u32 header length][header JSON][buffers]. Positions and normals are int16 / meta.q.

export interface SampleMeta {
  name: string;
  category: string;
  scale_mm: number;
  q: number;
  model: string;
  stages: boolean;
  inference_ms?: number;
  n_paths: number;
  n_paths_gt: number;
  n_waypoints: number;
  length_m: number;
  length_gt_m: number;
  chamfer_mm: number;
  bbox_mm: [number, number, number];
  n_tris: number;
  K?: number;
  lam?: number;
  N?: number;
  n_kept?: number;
  n_masks_conf?: number;
  bytes?: number;
  /** final output of the other methods compared in the paper, keyed by method */
  methods?: Record<string, MethodMeta>;
  /** 'figure': object of the paper's qualitative figure; 'robot': painted on the real robot */
  tag?: 'figure' | 'robot';
  /** starting camera direction, when the default one would hide most paths */
  view?: [number, number, number];
  /** what goes wrong, for objects of the limitations section */
  note?: string;
}

export interface MethodMeta {
  model: string;
  ordered: boolean;
  n_paths: number;
  n_waypoints: number;
  chamfer_mm: number;
  length_m?: number;
}

export interface Sample {
  meta: SampleMeta;
  meshPos: Float32Array;
  meshIdx: Uint16Array | Uint32Array;
  pc: Float32Array;
  /** per mesh vertex, normalised time at which the predicted paths reach it (>1 = never) */
  paintT: Float32Array;
  paintTGt: Float32Array;
  path: Float32Array; // P x 6 (xyz + unit spray direction)
  pathId: Uint8Array;
  /** normalised playback time of every waypoint, ascending */
  pathU: Float32Array;
  gt: Float32Array;
  gtId: Uint8Array;
  gtU: Float32Array;
  seg?: Float32Array; // K x lambda x 6
  segMask?: Uint8Array; // K, index of the mask each segment is assigned to
  segKept?: Uint8Array; // K
  maskProb?: Uint8Array; // N x K, 0..255
  maskConf?: Uint8Array; // N, 0..255
  methods: Record<string, { p: Float32Array; id: Uint8Array }>;
}

export interface ManifestEntry extends SampleMeta {
  thumb?: string;
}

export interface Manifest {
  categories: { id: string; label: string; blurb: string; count: number; samples: ManifestEntry[] }[];
  story: { category: string; name: string };
  limits: ManifestEntry[];
}

interface ArrayInfo {
  dtype: string;
  shape: number[];
  offset: number;
  length: number;
}

const cache = new Map<string, Promise<Sample>>();

export function loadManifest(): Promise<Manifest> {
  return fetch('data/manifest.json').then((r) => r.json());
}

export function loadSample(category: string, name: string): Promise<Sample> {
  const key = `${category}/${name}`;
  let p = cache.get(key);
  if (!p) {
    p = fetch(`data/${key}.bin`)
      .then((r) => {
        if (!r.ok) throw new Error(`Could not load ${key}`);
        return r.arrayBuffer();
      })
      .then(parse);
    cache.set(key, p);
    p.catch(() => cache.delete(key));
  }
  return p;
}

function parse(buf: ArrayBuffer): Sample {
  const headerLen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, headerLen))) as {
    meta: SampleMeta;
    arrays: Record<string, ArrayInfo>;
  };
  const base = 4 + headerLen;
  const q = header.meta.q;

  const raw = (k: string) => {
    const a = header.arrays[k];
    if (!a) return undefined;
    const start = base + a.offset;
    switch (a.dtype) {
      case 'i2':
        return new Int16Array(buf.slice(start, start + a.length));
      case 'u2':
        return new Uint16Array(buf.slice(start, start + a.length));
      case 'u4':
        return new Uint32Array(buf.slice(start, start + a.length));
      case 'i1':
        return new Int8Array(buf, start, a.length);
      case 'u1':
        return new Uint8Array(buf, start, a.length);
      default:
        throw new Error(`Unsupported dtype ${a.dtype}`);
    }
  };
  const f = (k: string) => {
    const r = raw(k);
    if (!r) return undefined;
    const out = new Float32Array(r.length);
    for (let i = 0; i < r.length; i++) out[i] = r[i] / q;
    return out;
  };
  const t = (k: string) => {
    const r = raw(k) as Uint16Array;
    const out = new Float32Array(r.length);
    for (let i = 0; i < r.length; i++) out[i] = r[i] === 65535 ? 2 : r[i] / 65534;
    return out;
  };

  const methods: Sample['methods'] = {};
  for (const key of Object.keys(header.meta.methods ?? {})) {
    methods[key] = { p: f(`m_${key}`)!, id: raw(`m_${key}_id`) as Uint8Array };
  }
  return {
    methods,
    meta: header.meta,
    meshPos: f('mesh_pos')!,
    meshIdx: raw('mesh_idx') as Uint16Array | Uint32Array,
    pc: f('pc')!,
    paintT: t('paint_t'),
    paintTGt: t('paint_t_gt'),
    path: f('path')!,
    pathId: raw('path_id') as Uint8Array,
    pathU: t('path_u'),
    gt: f('gt')!,
    gtId: raw('gt_id') as Uint8Array,
    gtU: t('gt_u'),
    seg: f('seg'),
    segMask: raw('seg_mask') as Uint8Array | undefined,
    segKept: raw('seg_kept') as Uint8Array | undefined,
    maskProb: raw('mask_prob') as Uint8Array | undefined,
    maskConf: raw('mask_conf') as Uint8Array | undefined,
  };
}
