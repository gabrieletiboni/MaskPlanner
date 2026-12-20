// Path colours: evenly spaced hues at constant OKLCH lightness and chroma, so no path
// reads as more important than another.

function oklchToLinear(L: number, C: number, hDeg: number): [number, number, number] {
  const h = (hDeg * Math.PI) / 180;
  const a = C * Math.cos(h);
  const b = C * Math.sin(h);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    Math.min(1, Math.max(0, 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s)),
    Math.min(1, Math.max(0, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s)),
    Math.min(1, Math.max(0, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)),
  ];
}

const encode = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

const GOLDEN = 137.508;

/** Linear-sRGB colour of path / mask `i` (for three.js vertex colours). */
export function pathColor(i: number): [number, number, number] {
  return oklchToLinear(0.78, 0.15, 25 + i * GOLDEN);
}

/** CSS colour of path / mask `i`. */
export function pathCss(i: number): string {
  const [r, g, b] = pathColor(i).map((c) => Math.round(encode(c) * 255));
  return `rgb(${r} ${g} ${b})`;
}

export function pathRgb255(i: number): [number, number, number] {
  const [r, g, b] = pathColor(i).map((c) => Math.round(encode(c) * 255));
  return [r, g, b];
}

/** Neutral colour of a raw, not yet grouped segment (linear). */
export const NEUTRAL: [number, number, number] = [0.5, 0.55, 0.66];
