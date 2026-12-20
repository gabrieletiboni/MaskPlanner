import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import type { Sample } from './data';
import { deposit, type Deposition } from './paint';
import { NEUTRAL, pathColor } from './colors';

export type Stage = 'object' | 'cloud' | 'segments' | 'masks' | 'filter' | 'paths';
/** 'pred' (MaskPlanner), 'gt' (expert), or the key of another method stored with the sample */
export type Source = string;

export type Hover =
  | { kind: 'segment'; index: number; x: number; y: number }
  | { kind: 'path'; index: number; source: Source; x: number; y: number }
  | null;

interface Levels {
  mesh: number; // object surface opacity
  cloud: number; // input point cloud
  seg: number; // predicted segments
  mix: number; // 0 = neutral segments, 1 = coloured by mask
  removed: number; // segments discarded by filtering
  path: number; // final paths
}

const LEVELS: Record<Stage, Levels> = {
  object: { mesh: 1, cloud: 0, seg: 0, mix: 0, removed: 0, path: 0 },
  cloud: { mesh: 0, cloud: 1, seg: 0, mix: 0, removed: 0, path: 0 },
  segments: { mesh: 0.1, cloud: 0.22, seg: 1, mix: 0, removed: 1, path: 0 },
  masks: { mesh: 0.1, cloud: 0.22, seg: 1, mix: 1, removed: 1, path: 0 },
  filter: { mesh: 0.1, cloud: 0.22, seg: 1, mix: 1, removed: 0, path: 0 },
  paths: { mesh: 1, cloud: 0, seg: 0, mix: 1, removed: 0, path: 1 },
};

const GUN_STANDOFF = 0.2; // normalised units (about 155 mm)
const PAINT_RADIUS = 0.142; // radius of the spray cone's footprint on the surface (about 110 mm)
// Waypoints lie on the surface itself, so lines are drawn this far back along the spray direction
// (about 26 mm) to stay visible. Hover values and playback use the true positions.
const LIFT = 0.034;
const UP = new THREE.Vector3(0, 0, 1);

const cloudVert = /* glsl */ `
  uniform float uSize; uniform float uScale;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = max(1.5, uSize * uScale / -mv.z);
    gl_Position = projectionMatrix * mv;
  }`;
const dotVert = /* glsl */ `
  uniform float uSize; uniform float uScale;
  attribute vec3 color; varying vec3 vColor;
  void main() {
    vColor = color;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = max(2.5, uSize * uScale / -mv.z);
    gl_Position = projectionMatrix * mv;
  }`;
const dotFrag = /* glsl */ `
  uniform float uOpacity; varying vec3 vColor;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    gl_FragColor = vec4(vColor, uOpacity * smoothstep(0.5, 0.4, d));
    #include <colorspace_fragment>
  }`;
const cloudFrag = /* glsl */ `
  uniform vec3 uColor; uniform float uOpacity;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c);
    if (d > 0.5) discard;
    gl_FragColor = vec4(uColor, uOpacity * smoothstep(0.5, 0.36, d));
    #include <colorspace_fragment>
  }`;

interface PathLayer {
  group: THREE.Group;
  /** ordered output is drawn as lines, an unordered one (point-wise prediction) as points */
  dim?: LineSegments2;
  bright?: LineSegments2;
  points?: THREE.Points;
  /** progress value of every drawn line piece, ascending */
  pieceU: Float32Array;
  /** path id of every drawn line piece */
  pieceId: Uint8Array;
  ticks: THREE.LineSegments;
}

export class Viewer {
  readonly el: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
  private controls: OrbitControls;
  private root = new THREE.Group();
  private keyLight = new THREE.DirectionalLight(0xffffff, 2.2);

  private sample: Sample | null = null;
  private stage: Stage = 'paths';
  private source: Source = 'pred';
  private cur: Levels = { ...LEVELS.paths };
  private target: Levels = { ...LEVELS.paths };

  private mesh?: THREE.Mesh;
  private edges?: THREE.LineSegments;
  private cloud?: THREE.Points;
  private paintUniforms = {
    uProgress: { value: 1 },
    uPaint: { value: 0 },
    uPaintColor: { value: new THREE.Color(0xd9d3c5) },
    uPassW: { value: 0.01 },
  };
  /** powder deposition of the paths that can be played, computed the first time each is sprayed */
  private paint = new Map<Source, Deposition>();
  private paintShown: Source | null = null;
  private segKept?: LineSegments2;
  private segRemoved?: LineSegments2;
  private segKeptIdx: number[] = [];
  private segRemovedIdx: number[] = [];
  private layers = new Map<Source, PathLayer>();
  private gun = new THREE.Group();
  private cone!: THREE.Mesh;

  private lineMaterials: LineMaterial[] = [];
  private highlightMask: number | null = null;
  private highlightSegment: number | null = null;
  private colorsDirty = true;

  private progress = 1;
  private playing = false;
  private loop = false;
  private paintOn = false;
  private showTicks = false;
  private duration = 16;
  private autoRotate = true;
  private swayPhase = 0;
  private swayOffset = 0;
  private userTouched = false;
  private active = true;
  private raf = 0;
  private last = 0;
  private radius = 1;
  private pointer = new THREE.Vector2();
  private raycaster = new THREE.Raycaster();
  private hoverEnabled: boolean;

  onProgress: (u: number, playing: boolean) => void = () => {};
  onHover: (h: Hover) => void = () => {};

  constructor(el: HTMLElement, opts: { interactive: boolean; hover?: boolean; zoom?: boolean }) {
    this.el = el;
    this.hoverEnabled = !!opts.hover;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    el.appendChild(this.renderer.domElement);

    this.camera.up.copy(UP);
    this.camera.position.set(3.2, -3.6, 2.1);
    this.scene.add(this.camera);
    this.scene.add(new THREE.HemisphereLight(0xdfe7ff, 0x1a1c22, 1.1));
    this.keyLight.position.set(-1.5, 2.5, 3);
    this.camera.add(this.keyLight);
    const rim = new THREE.DirectionalLight(0x9fb4ff, 0.8);
    rim.position.set(2, -1, -2);
    this.camera.add(rim);
    this.scene.add(this.root);

    // plain wheel scrolls the page; pinch (or ctrl/cmd + wheel) zooms the view
    this.renderer.domElement.addEventListener(
      'wheel',
      (e) => {
        if (!e.ctrlKey && !e.metaKey) e.stopImmediatePropagation();
      },
      { capture: true },
    );
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = 0.7;
    this.controls.zoomSpeed = 0.6;
    this.controls.enabled = opts.interactive;
    this.controls.enableZoom = opts.zoom ?? true;
    this.controls.addEventListener('start', () => {
      this.userTouched = true;
      this.autoRotate = false;
    });

    this.buildGun();

    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();

    if (this.hoverEnabled) {
      const dom = this.renderer.domElement;
      dom.addEventListener('pointermove', (e) => {
        if (e.pointerType === 'touch' || e.buttons) return this.onHover(null);
        this.pick(e);
      });
      dom.addEventListener('pointerleave', () => {
        this.setHighlightSegment(null);
        this.onHover(null);
      });
      dom.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'touch') this.pick(e);
      });
    }

    new IntersectionObserver(
      (entries) => {
        this.setActive(entries[0].isIntersecting);
      },
      { rootMargin: '80px' },
    ).observe(el);
  }

  // ---------------------------------------------------------------- public API

  setSample(s: Sample) {
    this.disposeSample();
    this.sample = s;
    this.highlightMask = null;
    this.highlightSegment = null;

    // object surface
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(s.meshPos, 3));
    g.setIndex(new THREE.BufferAttribute(s.meshIdx, 1));
    const blank = new Float32Array(s.meshPos.length);
    g.setAttribute('aPassT', new THREE.BufferAttribute(blank, 3));
    g.setAttribute('aPassA', new THREE.BufferAttribute(blank, 3));
    this.paint.clear();
    this.paintShown = null;
    g.computeVertexNormals();
    g.computeBoundingSphere();
    this.radius = g.boundingSphere!.radius;
    const material = new THREE.MeshStandardMaterial({
      color: 0x4a5364,
      roughness: 0.82,
      metalness: 0.05,
      flatShading: true,
      side: THREE.DoubleSide,
      transparent: true,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    // Illustrative powder coat (see paint.ts): each vertex adds up the passes of the gun that have already
    // happened. Powder only accumulates, up to full cover.
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.paintUniforms);
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          '#include <common>\nattribute vec3 aPassT;\nattribute vec3 aPassA;\nuniform float uProgress;\nuniform float uPassW;\nvarying float vPowder;',
        )
        .replace(
          '#include <begin_vertex>',
          '#include <begin_vertex>\nvPowder = dot(aPassA, smoothstep(aPassT - uPassW, aPassT + uPassW, vec3(uProgress)));',
        );
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform float uPaint;\nuniform vec3 uPaintColor;\nvarying float vPowder;')
        .replace(
          '#include <color_fragment>',
          '#include <color_fragment>\ndiffuseColor.rgb = mix(diffuseColor.rgb, uPaintColor, clamp(vPowder, 0.0, 1.0) * uPaint);',
        );
    };
    // Draw order is fixed. Left to three.js, transparent objects are sorted by the depth of their centres, and
    // from some angles the surface would be drawn after the lines and cover them.
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.renderOrder = 0;
    this.root.add(this.mesh);
    this.edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(g, 28),
      new THREE.LineBasicMaterial({ color: 0x8792a8, transparent: true, opacity: 0.35 }),
    );
    this.edges.renderOrder = 1;
    this.root.add(this.edges);

    // input point cloud
    const cg = new THREE.BufferGeometry();
    cg.setAttribute('position', new THREE.BufferAttribute(s.pc, 3));
    this.cloud = new THREE.Points(
      cg,
      new THREE.ShaderMaterial({
        vertexShader: cloudVert,
        fragmentShader: cloudFrag,
        transparent: true,
        depthWrite: false,
        uniforms: {
          uSize: { value: 0.017 },
          uScale: { value: 1 },
          uOpacity: { value: 1 },
          uColor: { value: new THREE.Color(0xc9d3e6) },
        },
      }),
    );
    this.cloud.renderOrder = 1;
    this.root.add(this.cloud);

    // segments
    if (s.seg && s.segKept) {
      const lam = s.meta.lam!;
      this.segKeptIdx = [];
      this.segRemovedIdx = [];
      for (let k = 0; k < s.meta.K!; k++) (s.segKept[k] ? this.segKeptIdx : this.segRemovedIdx).push(k);
      this.segKept = this.buildSegments(s.seg, lam, this.segKeptIdx);
      this.segRemoved = this.buildSegments(s.seg, lam, this.segRemovedIdx);
      this.segKept.renderOrder = this.segRemoved.renderOrder = 2;
      this.root.add(this.segKept, this.segRemoved);
    }

    // final paths and the expert reference
    this.source = 'pred';
    this.layers.set('pred', this.buildPaths(s.path, s.pathId, s.pathU));
    this.layers.set('gt', this.buildPaths(s.gt, s.gtId, s.gtU));
    for (const l of this.layers.values()) this.root.add(l.group);

    this.frame(!this.userTouched);
    this.colorsDirty = true;
    this.cur = { ...this.target };
    this.applyLevels();
    this.applyProgress();
  }

  setStage(stage: Stage, animate = true) {
    if (!this.sample?.meta.stages && stage !== 'object' && stage !== 'cloud' && stage !== 'paths') stage = 'paths';
    this.stage = stage;
    this.target = { ...LEVELS[stage] };
    if (!animate) this.cur = { ...this.target };
    if (stage !== 'paths') {
      this.playing = false;
      this.paintOn = false;
    }
    this.onProgress(this.progress, this.playing);
  }

  getStage() {
    return this.stage;
  }

  setSource(source: Source) {
    const s = this.sample;
    if (s && !this.layers.has(source)) {
      const m = s.methods[source];
      if (!m) source = 'pred';
      else {
        // other methods are built the first time they are shown
        const layer = this.buildPaths(m.p, m.id, null, s.meta.methods![source].ordered);
        this.layers.set(source, layer);
        this.root.add(layer.group);
      }
    }
    this.source = source;
    if (!this.canPlay()) {
      this.playing = false;
      this.paintOn = false;
      this.progress = 1;
    }
    this.applyProgress();
    this.onProgress(this.progress, this.playing);
  }

  /** The spray animation exists for MaskPlanner and the expert paths only. */
  canPlay() {
    return this.source === 'pred' || this.source === 'gt';
  }

  /** Start the spray-gun animation. */
  play(opts: { loop?: boolean; restart?: boolean } = {}) {
    if (!this.canPlay()) return;
    this.loop = !!opts.loop;
    if (opts.restart || this.progress >= 1) this.progress = 0;
    this.paintOn = true;
    this.playing = true;
    this.onProgress(this.progress, true);
  }

  pause() {
    this.playing = false;
    this.onProgress(this.progress, false);
  }

  /** Back to the static view: all paths drawn, no paint. */
  reset() {
    this.playing = false;
    this.loop = false;
    this.paintOn = false;
    this.progress = 1;
    this.applyProgress();
    this.onProgress(1, false);
  }

  seek(u: number) {
    if (!this.canPlay()) return;
    this.progress = Math.min(1, Math.max(0, u));
    this.paintOn = true;
    this.applyProgress();
    this.onProgress(this.progress, this.playing);
  }

  /** Seconds the spray animation takes from the first waypoint to the last. */
  setSprayDuration(seconds: number) {
    this.duration = seconds;
  }

  isPlaying() {
    return this.playing;
  }

  setTicks(on: boolean) {
    this.showTicks = on;
  }

  setAutoRotate(on: boolean) {
    this.autoRotate = on;
  }

  /** Highlight one path mask: segments are tinted by that mask's predicted probability. */
  setHighlightMask(i: number | null) {
    if (i === this.highlightMask) return;
    this.highlightMask = i;
    this.colorsDirty = true;
  }

  setHighlightSegment(k: number | null) {
    if (k === this.highlightSegment) return;
    this.highlightSegment = k;
    this.colorsDirty = true;
  }

  setActive(on: boolean) {
    if (on === this.active && this.raf) return;
    this.active = on;
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    if (on) {
      this.last = performance.now();
      this.raf = requestAnimationFrame(this.tick);
    }
  }

  /** Renders one frame and returns it as a PNG data URL (used to make thumbnails). */
  snapshot(type = 'image/png', quality = 0.92): string {
    this.cur = { ...this.target };
    this.applyLevels();
    this.applyProgress();
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL(type, quality);
  }

  setView(azimuthDeg: number, elevationDeg: number) {
    const a = (azimuthDeg * Math.PI) / 180;
    const e = (elevationDeg * Math.PI) / 180;
    const d = this.distance();
    this.camera.position.set(d * Math.cos(e) * Math.cos(a), d * Math.cos(e) * Math.sin(a), d * Math.sin(e));
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  // ---------------------------------------------------------------- building

  private lineMaterial(width: number, opacity = 1): LineMaterial {
    const m = new LineMaterial({
      linewidth: width,
      vertexColors: true,
      transparent: true,
      opacity,
      depthWrite: false,
      worldUnits: false,
    });
    this.lineMaterials.push(m);
    return m;
  }

  private buildSegments(seg: Float32Array, lam: number, idx: number[]): LineSegments2 {
    const pieces = lam - 1;
    const pos = new Float32Array(idx.length * pieces * 6);
    let o = 0;
    for (const k of idx) {
      for (let t = 0; t < pieces; t++) {
        const a = (k * lam + t) * 6;
        const b = a + 6;
        pos[o++] = seg[a] - seg[a + 3] * LIFT;
        pos[o++] = seg[a + 1] - seg[a + 4] * LIFT;
        pos[o++] = seg[a + 2] - seg[a + 5] * LIFT;
        pos[o++] = seg[b] - seg[b + 3] * LIFT;
        pos[o++] = seg[b + 1] - seg[b + 4] * LIFT;
        pos[o++] = seg[b + 2] - seg[b + 5] * LIFT;
      }
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    g.setColors(new Float32Array(pos.length));
    const line = new LineSegments2(g, this.lineMaterial(2.2));
    line.frustumCulled = false;
    return line;
  }

  private buildPaths(p: Float32Array, ids: Uint8Array, u: Float32Array | null, ordered = true): PathLayer {
    const n = ids.length;
    if (!ordered) return this.buildPointSet(p, ids);
    const pos: number[] = [];
    const col: number[] = [];
    const pieceU: number[] = [];
    const pieceId: number[] = [];
    const tick: number[] = [];
    // fade each path from a darker start to full colour, so direction of travel is readable
    const first = new Map<number, number>();
    const count = new Map<number, number>();
    for (let i = 0; i < n; i++) {
      if (!first.has(ids[i])) first.set(ids[i], i);
      count.set(ids[i], (count.get(ids[i]) ?? 0) + 1);
    }
    const shade = (i: number) => {
      const c = pathColor(ids[i]);
      const f = 0.55 + 0.45 * ((i - first.get(ids[i])!) / Math.max(1, count.get(ids[i])! - 1));
      return [c[0] * f, c[1] * f, c[2] * f];
    };
    const tickEvery = Math.max(1, Math.round(n / 900));
    for (let i = 0; i < n - 1; i++) {
      if (ids[i] !== ids[i + 1]) continue;
      const a = i * 6;
      const b = a + 6;
      const ax = p[a] - p[a + 3] * LIFT;
      const ay = p[a + 1] - p[a + 4] * LIFT;
      const az = p[a + 2] - p[a + 5] * LIFT;
      pos.push(ax, ay, az, p[b] - p[b + 3] * LIFT, p[b + 1] - p[b + 4] * LIFT, p[b + 2] - p[b + 5] * LIFT);
      col.push(...shade(i), ...shade(i + 1));
      pieceU.push(u ? u[i + 1] : 0);
      pieceId.push(ids[i]);
      if (i % tickEvery === 0) {
        tick.push(ax, ay, az, ax - p[a + 3] * 0.085, ay - p[a + 4] * 0.085, az - p[a + 5] * 0.085);
      }
    }
    const make = (width: number, opacity: number) => {
      const g = new LineSegmentsGeometry();
      g.setPositions(pos);
      g.setColors(col);
      const l = new LineSegments2(g, this.lineMaterial(width, opacity));
      l.frustumCulled = false;
      return l;
    };
    const dim = make(1.6, 0.28);
    const bright = make(2.6, 1);
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.Float32BufferAttribute(tick, 3));
    const ticks = new THREE.LineSegments(
      tg,
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.4, depthWrite: false }),
    );
    dim.renderOrder = 2;
    bright.renderOrder = 3;
    ticks.renderOrder = 3;
    const group = new THREE.Group();
    group.add(dim, bright, ticks);
    return { group, dim, bright, ticks, pieceU: Float32Array.from(pieceU), pieceId: Uint8Array.from(pieceId) };
  }

  private buildPointSet(p: Float32Array, ids: Uint8Array): PathLayer {
    const n = ids.length;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const tick: number[] = [];
    const tickEvery = Math.max(1, Math.round(n / 900));
    for (let i = 0; i < n; i++) {
      const a = i * 6;
      for (let k = 0; k < 3; k++) pos[i * 3 + k] = p[a + k] - p[a + 3 + k] * LIFT;
      col.set(pathColor(ids[i]), i * 3);
      if (i % tickEvery === 0) {
        tick.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        for (let k = 0; k < 3; k++) tick.push(pos[i * 3 + k] - p[a + 3 + k] * 0.085);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const points = new THREE.Points(
      g,
      new THREE.ShaderMaterial({
        vertexShader: dotVert,
        fragmentShader: dotFrag,
        transparent: true,
        depthWrite: false,
        uniforms: { uSize: { value: 0.022 }, uScale: { value: 1 }, uOpacity: { value: 1 } },
      }),
    );
    points.frustumCulled = false;
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.Float32BufferAttribute(tick, 3));
    const ticks = new THREE.LineSegments(
      tg,
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.4, depthWrite: false }),
    );
    points.renderOrder = ticks.renderOrder = 3;
    const group = new THREE.Group();
    group.add(points, ticks);
    return { group, points, ticks, pieceU: new Float32Array(0), pieceId: new Uint8Array(0) };
  }

  /** Puts the deposition of the current paths on the surface, computing it on first use. */
  private showPaint() {
    const s = this.sample;
    if (!s || !this.mesh || this.paintShown === this.source) return;
    let d = this.paint.get(this.source);
    if (!d) {
      const g = this.mesh.geometry;
      const gt = this.source === 'gt';
      d = deposit(
        s.meshPos,
        g.getAttribute('normal').array as Float32Array,
        gt ? s.gt : s.path,
        gt ? s.gtId : s.pathId,
        gt ? s.gtU : s.pathU,
        PAINT_RADIUS,
      );
      this.paint.set(this.source, d);
    }
    this.mesh.geometry.setAttribute('aPassT', new THREE.BufferAttribute(d.time, 3));
    this.mesh.geometry.setAttribute('aPassA', new THREE.BufferAttribute(d.amount, 3));
    this.paintUniforms.uPassW.value = d.halfWidth;
    this.paintShown = this.source;
  }

  private buildGun() {
    const metal = new THREE.MeshStandardMaterial({ color: 0xeef1f6, roughness: 0.3, metalness: 0.7 });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.1, 24), metal);
    body.position.y = -0.062; // the nozzle tip sits at the group origin and points along +Y
    const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.02, 0.024, 24), metal);
    nozzle.position.y = -0.012;
    const coneLen = GUN_STANDOFF * 1.05;
    const coneGeo = new THREE.ConeGeometry(0.1, coneLen, 48, 1, true);
    coneGeo.rotateX(Math.PI); // apex towards -Y
    coneGeo.translate(0, coneLen / 2, 0); // apex at the origin, opening along +Y
    this.cone = new THREE.Mesh(
      coneGeo,
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        uniforms: { uLen: { value: coneLen } },
        vertexShader: /* glsl */ `
          uniform float uLen; varying float vH;
          void main() { vH = position.y / uLen; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: /* glsl */ `
          varying float vH;
          void main() { gl_FragColor = vec4(1.0, 0.96, 0.88, 0.05 + 0.3 * (1.0 - vH) * (1.0 - vH)); }`,
      }),
    );
    this.gun.add(body, nozzle, this.cone);
    this.gun.visible = false;
    this.root.add(this.gun);
  }

  private disposeSample() {
    const drop = (o?: THREE.Object3D) => {
      if (!o) return;
      this.root.remove(o);
      o.traverse((c) => {
        const m = c as THREE.Mesh;
        m.geometry?.dispose();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else mat?.dispose();
      });
    };
    [this.mesh, this.edges, this.cloud, this.segKept, this.segRemoved, ...[...this.layers.values()].map((l) => l.group)].forEach(drop);
    this.mesh = this.edges = this.cloud = this.segKept = this.segRemoved = undefined;
    this.layers.clear();
    this.lineMaterials = [];
  }

  // ---------------------------------------------------------------- per-frame

  private distance() {
    const fov = (this.camera.fov * Math.PI) / 180;
    const fit = this.radius / Math.sin(fov / 2);
    return fit * (this.camera.aspect < 1 ? 0.95 / Math.max(0.55, this.camera.aspect) : 1.1);
  }

  private frame(resetDirection: boolean) {
    const d = this.distance();
    if (resetDirection) {
      const [x, y, z] = this.sample?.meta.view ?? [0.74, -0.58, 0.34];
      this.camera.position.set(x, y, z);
      this.swayPhase = 0;
      this.swayOffset = 0;
    }
    this.camera.position.sub(this.controls.target).setLength(d);
    this.controls.target.set(0, 0, 0);
    this.controls.minDistance = d * 0.35;
    this.controls.maxDistance = d * 2.2;
    this.controls.update();
  }

  private resize() {
    const w = Math.max(1, this.el.clientWidth);
    const h = Math.max(1, this.el.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.sample && !this.userTouched) this.frame(false);
  }

  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick);
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;

    // ease the layer levels towards the current stage
    let moving = false;
    const k = 1 - Math.exp(-dt * 7);
    (Object.keys(this.cur) as (keyof Levels)[]).forEach((key) => {
      const d = this.target[key] - this.cur[key];
      if (Math.abs(d) > 0.002) {
        this.cur[key] += d * k;
        moving = true;
      } else this.cur[key] = this.target[key];
    });
    if (moving) this.colorsDirty = true;
    this.applyLevels();

    if (this.playing) {
      this.progress += dt / this.duration;
      if (this.progress >= 1) {
        if (this.loop) this.progress = 0;
        else {
          this.progress = 1;
          this.playing = false;
        }
      }
      this.applyProgress();
      this.onProgress(this.progress, this.playing);
    }

    if (this.autoRotate) {
      // gentle sway around the starting view, so thin objects never end up edge-on
      this.swayPhase += dt * 0.32;
      const offset = 0.3 * Math.sin(this.swayPhase);
      const a = offset - this.swayOffset;
      this.swayOffset = offset;
      const p = this.camera.position;
      const c = Math.cos(a);
      const s = Math.sin(a);
      p.set(p.x * c - p.y * s, p.x * s + p.y * c, p.z);
    }
    this.controls.update();

    const size = this.renderer.getSize(new THREE.Vector2());
    const scale = (size.y * this.renderer.getPixelRatio()) / (2 * Math.tan((this.camera.fov * Math.PI) / 360));
    for (const m of this.lineMaterials) m.resolution.copy(size);
    if (this.cloud) (this.cloud.material as THREE.ShaderMaterial).uniforms.uScale.value = scale;
    for (const l of this.layers.values()) if (l.points) (l.points.material as THREE.ShaderMaterial).uniforms.uScale.value = scale;

    this.renderer.render(this.scene, this.camera);
  };

  private applyLevels() {
    const c = this.cur;
    if (this.mesh) {
      const m = this.mesh.material as THREE.MeshStandardMaterial;
      m.opacity = c.mesh;
      m.depthWrite = c.mesh > 0.6;
      this.mesh.visible = c.mesh > 0.01;
      (this.edges!.material as THREE.LineBasicMaterial).opacity = 0.1 + 0.28 * c.mesh;
      this.edges!.visible = c.mesh > 0.01;
    }
    if (this.cloud) {
      (this.cloud.material as THREE.ShaderMaterial).uniforms.uOpacity.value = c.cloud * 0.9;
      this.cloud.visible = c.cloud > 0.01;
    }
    if (this.segKept && this.segRemoved) {
      this.segKept.material.opacity = c.seg;
      this.segKept.visible = c.seg > 0.01;
      this.segRemoved.material.opacity = c.seg * c.removed;
      this.segRemoved.visible = c.seg * c.removed > 0.01;
      if (this.colorsDirty) {
        this.colorSegments(this.segKept, this.segKeptIdx);
        this.colorSegments(this.segRemoved, this.segRemovedIdx);
      }
    }
    this.colorsDirty = false;

    const painting = this.paintOn && this.stage === 'paths' && this.canPlay();
    for (const [key, layer] of this.layers) {
      const o = key === this.source ? c.path : 0;
      layer.group.visible = o > 0.01;
      if (layer.bright && layer.dim) {
        layer.bright.material.opacity = o;
        layer.dim.material.opacity = o * 0.3;
        layer.dim.visible = painting;
      }
      if (layer.points) (layer.points.material as THREE.ShaderMaterial).uniforms.uOpacity.value = o;
      layer.ticks.visible = this.showTicks;
      (layer.ticks.material as THREE.LineBasicMaterial).opacity = o * 0.45;
    }
    const pu = this.paintUniforms.uPaint;
    pu.value += ((painting ? c.path : 0) - pu.value) * 0.2;
    this.gun.visible = painting && this.progress < 1 && c.path > 0.5;
  }

  private colorSegments(line: LineSegments2, idx: number[]) {
    const s = this.sample!;
    const lam = s.meta.lam!;
    const pieces = lam - 1;
    const attr = line.geometry.getAttribute('instanceColorStart') as THREE.InterleavedBufferAttribute;
    const arr = attr.data.array as Float32Array;
    const mix = this.cur.mix;
    const hm = this.highlightMask;
    const hs = this.highlightSegment;
    const K = s.meta.K!;
    let o = 0;
    for (const k of idx) {
      const mc = pathColor(s.segMask![k]);
      let r = NEUTRAL[0] + (mc[0] - NEUTRAL[0]) * mix;
      let g = NEUTRAL[1] + (mc[1] - NEUTRAL[1]) * mix;
      let b = NEUTRAL[2] + (mc[2] - NEUTRAL[2]) * mix;
      if (hm !== null) {
        const p = s.maskProb![hm * K + k] / 255;
        const hc = pathColor(hm);
        const f = 0.07 + 0.93 * p;
        r = hc[0] * f + 0.16 * (1 - p);
        g = hc[1] * f + 0.17 * (1 - p);
        b = hc[2] * f + 0.2 * (1 - p);
      }
      if (hs !== null) {
        if (hs === k) {
          r = g = b = 1;
        } else {
          r *= 0.35;
          g *= 0.35;
          b *= 0.35;
        }
      }
      for (let t = 0; t < pieces * 2; t++) {
        arr[o++] = r;
        arr[o++] = g;
        arr[o++] = b;
      }
    }
    attr.data.needsUpdate = true;
  }

  private applyProgress() {
    const s = this.sample;
    if (!s) return;
    const u = this.paintOn && this.canPlay() ? this.progress : 1;
    for (const [key, l] of this.layers) {
      if (!l.bright) continue;
      l.bright.geometry.instanceCount = key === this.source && this.canPlay() ? upperBound(l.pieceU, u) : l.pieceU.length;
    }
    this.paintUniforms.uProgress.value = u;
    if (!this.canPlay()) return;
    if (this.paintOn) this.showPaint();

    // spray gun pose
    const p = this.source === 'pred' ? s.path : s.gt;
    const us = this.source === 'pred' ? s.pathU : s.gtU;
    const ids = this.source === 'pred' ? s.pathId : s.gtId;
    const n = us.length;
    let i = Math.min(n - 1, upperBound(us, this.progress));
    if (i < 1) i = 1;
    let a = i - 1;
    let f = 0;
    if (ids[a] === ids[i]) {
      const span = us[i] - us[a];
      f = span > 1e-9 ? (this.progress - us[a]) / span : 0;
    } else a = i;
    f = Math.min(1, Math.max(0, f));
    const A = a * 6;
    const B = i * 6;
    const lerp = (k: number) => p[A + k] + (p[B + k] - p[A + k]) * f;
    const dir = new THREE.Vector3(lerp(3), lerp(4), lerp(5)).normalize();
    const tip = new THREE.Vector3(lerp(0), lerp(1), lerp(2)).addScaledVector(dir, -GUN_STANDOFF);
    this.gun.position.copy(tip);
    this.gun.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  }

  // ---------------------------------------------------------------- picking

  private pick(e: PointerEvent) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    (this.raycaster.params as unknown as { Line2: { threshold: number } }).Line2 = { threshold: 9 };
    const x = e.clientX;
    const y = e.clientY;
    const s = this.sample;
    if (!s) return;

    if ((this.stage === 'segments' || this.stage === 'masks' || this.stage === 'filter') && this.segKept) {
      const pieces = s.meta.lam! - 1;
      const targets: [LineSegments2, number[]][] = [[this.segKept, this.segKeptIdx]];
      if (this.stage !== 'filter') targets.push([this.segRemoved!, this.segRemovedIdx]);
      let best: { d: number; k: number } | null = null;
      for (const [obj, idx] of targets) {
        const hit = this.raycaster.intersectObject(obj, false)[0];
        if (hit && hit.faceIndex != null && (!best || hit.distance < best.d)) {
          best = { d: hit.distance, k: idx[Math.floor(hit.faceIndex / pieces)] };
        }
      }
      this.setHighlightSegment(best ? best.k : null);
      this.onHover(best ? { kind: 'segment', index: best.k, x, y } : null);
      return;
    }
    if (this.stage === 'paths') {
      const layer = this.layers.get(this.source);
      const hit = layer?.bright ? this.raycaster.intersectObject(layer.bright, false)[0] : undefined;
      if (hit && hit.faceIndex != null && hit.faceIndex < layer!.bright!.geometry.instanceCount) {
        this.onHover({ kind: 'path', index: layer!.pieceId[hit.faceIndex], source: this.source, x, y });
      } else this.onHover(null);
      return;
    }
    this.onHover(null);
  }
}

/** Number of entries in ascending `arr` that are <= v. */
function upperBound(arr: Float32Array, v: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
