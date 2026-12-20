// Renders one thumbnail per gallery object with the site's own viewer.
// usage: npm run dev (in another terminal), then: node scripts/thumbs.mjs
import puppeteer from 'puppeteer-core';
import { readFileSync, writeFileSync } from 'node:fs';

const BASE = process.env.SITE_URL ?? 'http://127.0.0.1:5183/';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const manifest = JSON.parse(readFileSync(new URL('../public/data/manifest.json', import.meta.url)));

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'],
});
const page = await browser.newPage();
await page.setViewport({ width: 360, height: 360, deviceScaleFactor: 2 });
const groups = [...manifest.categories, ...(manifest.limits ?? []).map((s) => ({ id: s.category, samples: [s] }))];
for (const c of groups) {
  for (const s of c.samples) {
    await page.goto(`${BASE}?thumb=${c.id}/${s.name}`, { waitUntil: 'networkidle0' });
    await page.waitForSelector('body[data-ready]');
    await new Promise((r) => setTimeout(r, 250));
    const url = await page.evaluate(() => window.__thumb());
    writeFileSync(new URL(`../public/data/${c.id}/${s.name}.webp`, import.meta.url), Buffer.from(url.split(',')[1], 'base64'));
    console.log(c.id, s.name);
  }
}
await browser.close();
