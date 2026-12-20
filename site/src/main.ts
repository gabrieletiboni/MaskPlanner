import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import './style.css';
import { loadManifest, loadSample, type Manifest, type ManifestEntry, type Sample } from './data';
import { Viewer, type Hover, type Source, type Stage } from './viewer';
import { MaskMatrix } from './matrix';
import { pathCss } from './colors';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const fmt = (n: number) => n.toLocaleString('en');
const SINGULAR: Record<string, string> = { Cuboids: 'Cuboid', Windows: 'Window', Shelves: 'Shelf', Containers: 'Container' };
const singular = (label: string) => SINGULAR[label] ?? label;
const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------------------------------------------------------------- shared pieces

function tensorHtml(stage: Stage | 'hero', s: Sample): string {
  const m = s.meta;
  const line = (math: string, plain: string) => `${math}<span class="dim">${plain}</span>`;
  switch (stage) {
    case 'cloud':
      return line(`<b>O</b> ∈ ℝ<sup>${fmt(s.pc.length / 3)}×3</sup>`, `${fmt(s.pc.length / 3)} points, xyz`);
    case 'segments':
      return line(
        `<b>Ŝ</b> ∈ ℝ<sup>${fmt(m.K!)}×${m.lam}×6</sup>`,
        `${fmt(m.K!)} segments × ${m.lam} poses × 6 values`,
      );
    case 'masks':
      return line(
        `<b>M̂</b> ∈ [0,1]<sup>${m.N}×${fmt(m.K!)}</sup> &nbsp; <b>ĉ</b> ∈ [0,1]<sup>${m.N}</sup>`,
        `${m.N} masks, ${m.n_masks_conf} with confidence above 0.5`,
      );
    case 'filter':
      return line(`<b>Ŝ</b> : ${fmt(m.K!)} → ${fmt(m.n_kept!)}`, `segments left after filtering`);
    case 'paths':
    case 'object':
    case 'hero':
      return line(
        `<b>Ŷ</b> = { ŷ<sup>1</sup> … ŷ<sup>${m.n_paths}</sup> }`,
        `${m.n_paths} paths, ${fmt(m.n_waypoints)} waypoints × 6 values`,
      );
  }
}

/** The methods MaskPlanner is compared with in the paper. Only their final output is stored. */
const METHODS: Record<string, { name: string; note: string }> = {
  segwise: {
    name: 'MaskPlanner without AP2S',
    note: 'MaskPlanner trained without the Asymmetric Point-to-Segment curriculum.',
  },
  pointwise: {
    name: 'Point-wise',
    note: 'Predicts single poses instead of segments. Masks group them, but single poses carry no direction to follow, so they stay an unordered set.',
  },
  autoreg: {
    name: 'Autoregressive',
    note: 'Predicts where each path starts, then unrolls it one step at a time.',
  },
  pathwise: {
    name: 'Path-wise',
    note: 'Predicts every path directly, as one sequence of poses of bounded length.',
  },
};
// The explorer shows one object per category: the one in the paper's qualitative figure (the first of each
// category in the manifest). Set to true, and uncomment the gallery in index.html, to also offer the other
// test objects that are exported with the site.
const SHOW_GALLERY = false;
const MASKPLANNER_ONLY: Stage[] = ['segments', 'masks', 'filter'];
const TAGS: Record<string, { title: string }> = {
  figure: { title: "object of the paper's figure" },
  robot: { title: 'painted on the real robot' },
};

const tooltip = $('tooltip');

function showTooltip(html: string, x: number, y: number) {
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const r = tooltip.getBoundingClientRect();
  const left = Math.min(window.innerWidth - r.width - 12, Math.max(12, x + 18));
  const top = y + 18 + r.height > window.innerHeight - 12 ? y - r.height - 14 : y + 18;
  tooltip.style.transform = `translate(${Math.round(left)}px, ${Math.round(Math.max(12, top))}px)`;
}

function hoverHtml(h: NonNullable<Hover>, s: Sample, stage: Stage): string {
  const mm = s.meta.scale_mm;
  if (h.kind === 'segment' && s.seg) {
    const lam = s.meta.lam!;
    const mask = s.segMask![h.index];
    const p = s.maskProb![mask * s.meta.K! + h.index] / 255;
    const grouped = stage !== 'segments';
    const num = (v: number, d: number) => {
      const t = v.toFixed(d);
      return Number(t) === 0 ? (0).toFixed(d) : t;
    };
    let rows = '';
    for (let t = 0; t < lam; t++) {
      const o = (h.index * lam + t) * 6;
      const pos = [0, 1, 2].map((k) => `<td>${num(s.seg![o + k] * mm, 0)}</td>`).join('');
      const nrm = [3, 4, 5].map((k) => `<td class="n">${num(s.seg![o + k], 2)}</td>`).join('');
      rows += `<tr><td>p${t + 1}</td>${pos}${nrm}</tr>`;
    }
    return `
      <div class="tt-title">${grouped ? `<span class="swatch" style="background:${pathCss(mask)}"></span>` : ''}Segment ${fmt(h.index + 1)} of ${fmt(s.meta.K!)}</div>
      <div class="tt-sub">${grouped ? `Assigned to mask ${mask + 1}, probability ${p.toFixed(2)}` : `${lam} poses × 6 values`}</div>
      <table><tr><th></th><th>x</th><th>y</th><th>z</th><th>n<sub>x</sub></th><th>n<sub>y</sub></th><th>n<sub>z</sub></th></tr>${rows}</table>
      <div class="tt-foot">position in mm, spray direction as a unit vector</div>`;
  }
  if (h.kind === 'path') {
    const other = s.methods[h.source];
    const pts = other ? other.p : h.source === 'pred' ? s.path : s.gt;
    const ids = other ? other.id : h.source === 'pred' ? s.pathId : s.gtId;
    let n = 0;
    let len = 0;
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] !== h.index) continue;
      n++;
      if (i + 1 < ids.length && ids[i + 1] === h.index) {
        len += Math.hypot(pts[i * 6 + 6] - pts[i * 6], pts[i * 6 + 7] - pts[i * 6 + 1], pts[i * 6 + 8] - pts[i * 6 + 2]);
      }
    }
    return `
      <div class="tt-title"><span class="swatch" style="background:${pathCss(h.index)}"></span>${other ? METHODS[h.source].name : h.source === 'pred' ? 'Predicted' : 'Expert'} path ${h.index + 1}</div>
      <div class="tt-sub">${fmt(n)} waypoints × 6 values · ${((len * mm) / 1000).toFixed(2)} m</div>`;
  }
  return '';
}

function bindSegmented(el: HTMLElement, onChange: (v: string) => void) {
  const buttons = [...el.querySelectorAll('button')];
  buttons.forEach((b) =>
    b.addEventListener('click', () => {
      if (b.disabled) return;
      onChange(b.dataset.value!);
    }),
  );
  return (v: string) => buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === v)));
}

// ---------------------------------------------------------------- guided walkthrough

async function initStory(manifest: Manifest) {
  const viewer = new Viewer($('story-viewer'), { interactive: finePointer, hover: finePointer, zoom: false });
  viewer.setAutoRotate(!reducedMotion);
  const tensor = $('story-tensor');
  const matrix = new MaskMatrix($('story-matrix'));
  const sample = await loadSample(manifest.story.category, manifest.story.name);
  viewer.setSample(sample);
  matrix.setSample(sample);
  $('story-loading').hidden = true;
  $('story-filter-count').textContent =
    `${fmt(sample.meta.K!)} predicted segments → ${fmt(sample.meta.n_kept!)} kept → ${sample.meta.n_paths} paths`;

  let step = '';
  const setSource = bindSegmented($('story-source'), (v) => {
    viewer.reset();
    viewer.setSource(v as Source);
    setSource(v);
  });
  const playBtn = $<HTMLButtonElement>('story-play');
  playBtn.addEventListener('click', () => {
    if (viewer.isPlaying()) viewer.pause();
    else viewer.play();
  });
  viewer.onProgress = (u, playing) => {
    playBtn.textContent = playing ? 'Pause' : u > 0 && u < 1 ? 'Resume' : 'Spray it';
  };
  viewer.onHover = (h) => {
    if (!h) return void (tooltip.hidden = true);
    showTooltip(hoverHtml(h, sample, viewer.getStage()), h.x, h.y);
  };
  matrix.onHover = (m) => viewer.setHighlightMask(m);

  const enter = (name: string) => {
    if (name === step) return;
    step = name;
    tooltip.hidden = true;
    viewer.setHighlightMask(null);
    document.querySelectorAll('.step').forEach((el) => el.classList.toggle('active', (el as HTMLElement).dataset.step === name));
    if (name === 'hero') {
      viewer.setSource('pred');
      setSource('pred');
      viewer.setStage('paths');
      if (reducedMotion) viewer.reset();
      else viewer.play({ loop: true, restart: true });
    } else {
      viewer.reset();
      viewer.setStage(name as Stage);
    }
    tensor.innerHTML = name === 'hero' ? '' : tensorHtml(name as Stage, sample);
    matrix.setVisible(name === 'masks');
  };

  // the step whose box crosses the middle of the viewport drives the 3D view
  const steps = [...document.querySelectorAll<HTMLElement>('.step')];
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) if (e.isIntersecting) enter((e.target as HTMLElement).dataset.step!);
    },
    { rootMargin: '-50% 0px -50% 0px' },
  );
  steps.forEach((s) => io.observe(s));
  enter('hero');
}

// ---------------------------------------------------------------- explorer

async function initExplorer(manifest: Manifest) {
  const viewer = new Viewer($('explore-viewer'), { interactive: true, hover: true });
  viewer.setAutoRotate(!reducedMotion);
  viewer.setSprayDuration(30); // slower than the hero's loop, so the powder can be watched building up
  const tensor = $('explore-tensor');
  const matrix = new MaskMatrix($('explore-matrix'));
  const loading = $('explore-loading');
  const tabs = $('ex-cats');
  const thumbs = SHOW_GALLERY ? $('ex-thumbs') : null;
  const playBtn = $<HTMLButtonElement>('ex-play');
  const scrub = $<HTMLInputElement>('ex-scrub');
  const stageButtons = [...$('ex-stage').querySelectorAll('button')];

  let category = manifest.categories[0];
  let current: Sample | null = null;
  let stage: Stage = 'paths';
  let token = 0;

  const setStageUi = bindSegmented($('ex-stage'), (v) => applyStage(v as Stage));
  const sourceButtons = [...$('ex-source').querySelectorAll('button')];
  let source: Source = 'pred';
  const setSourceUi = bindSegmented($('ex-source'), (v) => {
    if (stage !== 'paths') applyStage('paths');
    applySource(v);
  });

  function applySource(next: Source) {
    if (!current) return;
    if (next !== 'pred' && next !== 'gt' && !current.meta.methods?.[next]) next = 'pred';
    source = next;
    // segments, masks and filtering are MaskPlanner's intermediate outputs: other methods only have input and paths
    stageButtons.forEach((b) => {
      b.hidden = source !== 'pred' && MASKPLANNER_ONLY.includes(b.dataset.value as Stage);
    });
    viewer.reset();
    viewer.setSource(source);
    setSourceUi(source);
    const other = METHODS[source];
    $('ex-transport').style.display = other ? 'none' : '';
    $('ex-method-note').hidden = !other;
    $('ex-method-note').textContent = other?.note ?? '';
    renderStats(current.meta);
    if (stage === 'paths') tensor.innerHTML = pathsTensor(current);
    tooltip.hidden = true;
  }

  function pathsTensor(s: Sample) {
    const m = s.meta.methods?.[source];
    if (source === 'gt') return `Expert<span class="dim">${s.meta.n_paths_gt} paths, ${fmt(s.gtId.length)} waypoints × 6 values</span>`;
    if (!m) return tensorHtml('paths', s);
    return m.ordered
      ? `${METHODS[source].name}<span class="dim">${m.n_paths} paths, ${fmt(m.n_waypoints)} waypoints × 6 values</span>`
      : `${METHODS[source].name}<span class="dim">${fmt(m.n_waypoints)} poses × 6 values, in ${m.n_paths} groups</span>`;
  }

  function applyStage(next: Stage) {
    if (!current) return;
    if (!current.meta.stages && next !== 'cloud' && next !== 'paths') next = 'paths';
    if (source !== 'pred' && MASKPLANNER_ONLY.includes(next)) next = 'paths';
    stage = next;
    viewer.reset();
    viewer.setStage(stage);
    viewer.setHighlightMask(null);
    setStageUi(stage);
    tensor.innerHTML = stage === 'paths' ? pathsTensor(current) : tensorHtml(stage, current);
    matrix.setVisible(stage === 'masks' || stage === 'filter');
    $('ex-paths-block').style.display = stage === 'paths' ? '' : 'none';
    tooltip.hidden = true;
  }

  function renderStats(m: ManifestEntry | Sample['meta']) {
    const size = m.bbox_mm
      .slice()
      .sort((a, b) => b - a)
      .map((v) => (v / 1000).toFixed(2))
      .join(' × ');
    const other = m.methods?.[source];
    let items: [string, string][];
    if (other) {
      items = [
        [other.ordered ? 'Predicted paths' : 'Pose groups', `${other.n_paths} <small>expert ${m.n_paths_gt}</small>`],
        other.length_m != null
          ? ['Path length', `${other.length_m.toFixed(1)} <small>m</small>`]
          : ['Predicted poses', fmt(other.n_waypoints)],
        ['Mean gap to expert', `${other.chamfer_mm.toFixed(0)} <small>mm</small>`],
        ['Training run', `<span class="run">${other.model}</span>`],
      ];
    } else if (source === 'gt') {
      items = [
        ['Expert paths', `${m.n_paths_gt}`],
        ['Path length', `${m.length_gt_m.toFixed(1)} <small>m</small>`],
      ];
    } else {
      items = [
        ['Predicted paths', `${m.n_paths} <small>expert ${m.n_paths_gt}</small>`],
        ['Path length', `${m.length_m.toFixed(1)} <small>m</small>`],
        ['Mean gap to expert', `${m.chamfer_mm.toFixed(0)} <small>mm</small>`],
        m.inference_ms
          ? ['Forward pass', `${m.inference_ms.toFixed(0)} <small>ms, laptop CPU</small>`]
          : ['Waypoints', fmt(m.n_waypoints)],
      ];
    }
    $('ex-stats').innerHTML = items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    $('ex-title').textContent = `${singular(category.label)} · ${m.tag ? TAGS[m.tag].title : 'unseen test object'}`;
    $('ex-sub').textContent = `${size} m`;
  }

  async function select(entry: ManifestEntry) {
    const mine = ++token;
    if (thumbs) [...thumbs.children].forEach((b) => b.setAttribute('aria-pressed', String((b as HTMLElement).dataset.name === entry.name)));
    loading.hidden = false;
    renderStats(entry);
    try {
      const s = await loadSample(entry.category, entry.name);
      if (mine !== token) return;
      current = s;
      s.meta.tag = entry.tag;
      viewer.setSample(s);
      matrix.setSample(s);
      stageButtons.forEach((b) => {
        b.disabled = !s.meta.stages && !['cloud', 'paths'].includes(b.dataset.value!);
      });
      sourceButtons.forEach((b) => {
        b.hidden = !!METHODS[b.dataset.value!] && !s.meta.methods?.[b.dataset.value!];
      });
      // keep the method and view the visitor had chosen
      applySource(source);
      applyStage(stage);
    } catch {
      if (mine === token) loading.textContent = 'This object could not be loaded. Check your connection and try again.';
      return;
    }
    loading.hidden = true;
    loading.textContent = 'Loading object';
  }

  function showCategory(id: string, pick = 0) {
    category = manifest.categories.find((c) => c.id === id) ?? manifest.categories[0];
    [...tabs.children].forEach((t) => t.setAttribute('aria-pressed', String((t as HTMLElement).dataset.id === category.id)));
    // further test objects of the category (hidden for now, see SHOW_GALLERY)
    if (thumbs) thumbs.innerHTML = '';
    (thumbs ? category.samples : []).forEach((entry, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.name = entry.name;
      b.setAttribute('aria-label', `${singular(category.label)} ${i + 1}`);
      b.setAttribute('aria-pressed', 'false');
      const img = document.createElement('img');
      img.src = `data/${entry.category}/${entry.name}.webp`;
      img.alt = '';
      img.loading = 'lazy';
      b.append(img);
      if (entry.tag) {
        b.setAttribute('aria-label', `${singular(category.label)} ${i + 1}, ${TAGS[entry.tag].title}`);
      }
      b.addEventListener('click', () => select(entry));
      thumbs!.append(b);
    });
    select(category.samples[pick]);
  }

  manifest.categories.forEach((c) => {
    const t = document.createElement('button');
    t.type = 'button';
    t.dataset.id = c.id;
    t.setAttribute('aria-pressed', 'false');
    t.textContent = c.label;
    t.addEventListener('click', () => showCategory(c.id));
    tabs.append(t);
  });

  playBtn.addEventListener('click', () => {
    if (viewer.isPlaying()) viewer.pause();
    else viewer.play();
  });
  scrub.addEventListener('input', () => {
    // read the slider first: pausing reports the old progress, which would move it back when it has no focus
    const u = Number(scrub.value) / 1000;
    viewer.pause();
    viewer.seek(u);
  });
  viewer.onProgress = (u, playing) => {
    playBtn.classList.toggle('playing', playing);
    playBtn.setAttribute('aria-label', playing ? 'Pause spray animation' : 'Play spray animation');
    if (document.activeElement !== scrub || playing) scrub.value = String(Math.round(u * 1000));
    scrub.style.setProperty('--fill', `${(Number(scrub.value) / 10).toFixed(1)}%`);
  };
  $<HTMLInputElement>('ex-ticks').addEventListener('change', (e) => viewer.setTicks((e.target as HTMLInputElement).checked));
  viewer.onHover = (h) => {
    if (!h || !current) return void (tooltip.hidden = true);
    showTooltip(hoverHtml(h, current, viewer.getStage()), h.x, h.y);
  };
  matrix.onHover = (m) => viewer.setHighlightMask(m);

  // dataset cards jump back to the explorer
  const grid = $('dataset-grid');
  manifest.categories.forEach((c) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'dataset-card';
    const first = c.samples[0];
    card.innerHTML = `
      <img src="data/${first.category}/${first.name}.webp" alt="" loading="lazy" />
      <div><b>${c.label}<span>${fmt(c.count)}</span></b><p>${c.blurb}</p></div>`;
    card.addEventListener('click', () => {
      showCategory(c.id);
      $('explore').scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth' });
    });
    grid.append(card);
  });

  // the walkthrough uses a window, so the gallery opens on a different kind of object
  showCategory((manifest.categories.find((c) => c.id === 'shelves-v2') ?? manifest.categories[0]).id);
  return viewer;
}

// ---------------------------------------------------------------- limitations

function initLimits(manifest: Manifest) {
  const section = $('limits');
  const entries = manifest.limits ?? [];
  if (!entries.length) return void (section.hidden = true);
  const cards = $('limit-cards');
  const loading = $('limits-loading');
  let viewer: Viewer | null = null;
  let token = 0;
  let pending = entries[0];
  const setSourceUi = bindSegmented($('limits-source'), (v) => {
    viewer?.reset();
    viewer?.setSource(v);
    setSourceUi(v);
  });

  async function select(entry: ManifestEntry) {
    pending = entry;
    [...cards.children].forEach((c) => c.setAttribute('aria-pressed', String((c as HTMLElement).dataset.name === entry.name)));
    if (!viewer) return;
    const mine = ++token;
    loading.hidden = false;
    try {
      const s = await loadSample(entry.category, entry.name);
      if (mine !== token) return;
      viewer.setSample(s);
      viewer.setStage('paths', false);
      viewer.reset();
      setSourceUi('pred');
      loading.hidden = true;
    } catch {
      if (mine === token) loading.textContent = 'This object could not be loaded. Check your connection and try again.';
    }
  }

  entries.forEach((entry) => {
    const label = manifest.categories.find((c) => c.id === entry.category)?.label ?? '';
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'limit-card';
    b.dataset.name = entry.name;
    b.setAttribute('aria-pressed', 'false');
    b.innerHTML = `
      <img src="data/${entry.category}/${entry.name}.webp" alt="" loading="lazy" />
      <div><b>${singular(label)}<span>${entry.n_paths} paths, expert ${entry.n_paths_gt}</span></b><p>${entry.note ?? ''}</p></div>`;
    b.addEventListener('click', () => select(entry));
    cards.append(b);
  });
  select(pending);

  // the 3D view starts only when the section is near the screen
  const io = new IntersectionObserver(
    (es) => {
      if (!es.some((e) => e.isIntersecting)) return;
      io.disconnect();
      try {
        viewer = new Viewer($('limits-viewer'), { interactive: true, hover: false });
        viewer.setAutoRotate(!reducedMotion);
        select(pending);
      } catch {
        loading.hidden = false;
        loading.textContent = 'The 3D view could not start in this browser.';
      }
    },
    { rootMargin: '600px 0px' },
  );
  io.observe(section);
}

// ---------------------------------------------------------------- page chrome

function initChrome() {
  const nav = $('nav');
  const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 24);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  window.addEventListener('scroll', () => (tooltip.hidden = true), { passive: true });

  const copy = $<HTMLButtonElement>('copy-bib');
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('bib').textContent ?? '');
      copy.textContent = 'Copied';
    } catch {
      copy.textContent = 'Select the text to copy';
    }
    setTimeout(() => (copy.textContent = 'Copy'), 1800);
  });

  // short clips play only while on screen
  const vio = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        const v = e.target as HTMLVideoElement;
        if (e.isIntersecting && !reducedMotion) v.play().catch(() => (v.controls = true));
        else v.pause();
      }
    },
    { threshold: 0.35 },
  );
  document.querySelectorAll<HTMLVideoElement>('video[data-autoplay]').forEach((v) => {
    if (reducedMotion) v.controls = true;
    vio.observe(v);
  });
}

async function main() {
  initChrome();
  let manifest: Manifest;
  try {
    manifest = await loadManifest();
  } catch {
    $('story-loading').textContent = 'The 3D data could not be loaded. Reload the page to try again.';
    return;
  }
  const params = new URLSearchParams(location.search);
  if (params.has('thumb')) return void (await thumbMode(params.get('thumb')!));
  initStory(manifest).catch(() => {
    $('story-loading').textContent = 'The 3D view could not start in this browser.';
  });
  initLimits(manifest);
  initExplorer(manifest).catch(() => {
    $('explore-loading').hidden = false;
    $('explore-loading').textContent = 'The 3D view could not start in this browser.';
  });
}

// Build-time helper: /?thumb=<category>/<name> renders one object full-screen so a script can save it.
async function thumbMode(key: string) {
  const [cat, name] = key.split('/');
  document.body.innerHTML = '<div id="t" style="position:fixed;inset:0;background:#12151b"></div>';
  const viewer = new Viewer($('t'), { interactive: false });
  viewer.setAutoRotate(false);
  viewer.setSample(await loadSample(cat, name));
  viewer.setStage('paths', false);
  (window as unknown as { __thumb: () => string }).__thumb = () => viewer.snapshot('image/webp', 0.88);
  document.body.dataset.ready = '1';
}

main();
