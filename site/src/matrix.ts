import type { Sample } from './data';
import { pathRgb255 } from './colors';

const TALL = 9;
const THIN = 2;

/** Heat map of the predicted path masks: one row per mask, one column per segment. */
export class MaskMatrix {
  private canvas = document.createElement('canvas');
  private caption = document.createElement('p');
  private rows: number[] = [];
  private tops: number[] = [0];
  private sample: Sample | null = null;
  onHover: (mask: number | null) => void = () => {};

  constructor(private el: HTMLElement) {
    el.append(this.canvas, this.caption);
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'Predicted path masks: one row per mask, one column per segment');
    const at = (e: PointerEvent) => {
      const r = this.canvas.getBoundingClientRect();
      const y = ((e.clientY - r.top) / r.height) * this.tops[this.tops.length - 1];
      let row = this.tops.findIndex((t) => t > y) - 1;
      if (row < 0) row = this.rows.length - 1;
      const m = this.rows[row];
      this.describe(m);
      this.onHover(m);
    };
    this.canvas.addEventListener('pointermove', at);
    this.canvas.addEventListener('pointerdown', at);
    this.canvas.addEventListener('pointerleave', () => {
      this.describe(null);
      this.onHover(null);
    });
  }

  setVisible(on: boolean) {
    this.el.hidden = !on || !this.sample?.maskProb;
  }

  setSample(s: Sample) {
    this.sample = s;
    if (!s.maskProb || !s.segMask || !s.maskConf) {
      this.el.hidden = true;
      return;
    }
    const K = s.meta.K!;
    const N = s.meta.N!;
    // columns: segments grouped by the mask they are assigned to
    const cols = Array.from({ length: K }, (_, k) => k).sort((a, b) => s.segMask![a] - s.segMask![b] || a - b);
    // rows: masks that received segments first (same order as the columns), then the unused ones
    const used = [...new Set(cols.map((k) => s.segMask![k]))];
    const rest = Array.from({ length: N }, (_, i) => i)
      .filter((i) => !used.includes(i))
      .sort((a, b) => s.maskConf![b] - s.maskConf![a]);
    this.rows = [...used, ...rest];

    // confident masks get tall rows, the unused ones a thin band underneath
    this.tops = [0];
    for (const m of this.rows) this.tops.push(this.tops[this.tops.length - 1] + (s.maskConf[m] >= 128 ? TALL : THIN));
    const H = this.tops[this.tops.length - 1];
    this.canvas.width = K;
    this.canvas.height = H;
    const ctx = this.canvas.getContext('2d')!;
    const img = ctx.createImageData(K, H);
    this.rows.forEach((m, r) => {
      const confident = s.maskConf![m] >= 128;
      const [cr, cg, cb] = confident ? pathRgb255(m) : [150, 156, 170];
      for (let c = 0; c < K; c++) {
        const p = s.maskProb![m * K + cols[c]] / 255;
        const v = confident ? p : p * 0.45;
        for (let y = this.tops[r]; y < this.tops[r + 1] - 1; y++) {
          const o = (y * K + c) * 4;
          img.data[o] = 16 + (cr - 16) * v;
          img.data[o + 1] = 19 + (cg - 19) * v;
          img.data[o + 2] = 25 + (cb - 25) * v;
          img.data[o + 3] = 255;
        }
      }
    });
    ctx.putImageData(img, 0, 0);
    this.describe(null);
  }

  private describe(m: number | null) {
    const s = this.sample;
    if (!s?.maskConf) return;
    if (m === null) {
      this.caption.innerHTML = `<span>${s.meta.N} masks (rows)</span><span>${s.meta.K!.toLocaleString('en')} segments (columns)</span>`;
      return;
    }
    let n = 0;
    for (let k = 0; k < s.meta.K!; k++) if (s.segMask![k] === m) n++;
    const conf = (s.maskConf[m] / 255).toFixed(2);
    this.caption.innerHTML =
      s.maskConf[m] >= 128
        ? `<span>Mask confidence ${conf}</span><span>${n} segments assigned</span>`
        : `<span>Mask confidence ${conf}</span><span>discarded as "no path"</span>`;
  }
}
