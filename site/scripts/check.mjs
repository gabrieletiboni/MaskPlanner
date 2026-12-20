// Smoke test of a served build: node scripts/check.mjs [url]
// Loads the page, visits every section and gallery category, reports console errors and failed requests.
import puppeteer from 'puppeteer-core';

const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const url = process.argv[2] ?? 'http://127.0.0.1:5184/';
const shot = process.env.SHOT;

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage();
const errors = [];
const failed = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
page.on('response', (r) => r.status() >= 400 && failed.push(`${r.status()} ${r.url()}`));
await page.setViewport({ width: 1440, height: 900 });
await page.goto(url, { waitUntil: 'networkidle0' });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
await wait(2500);

for (const sel of ['[data-step=segments]', '[data-step=masks]', '[data-step=paths]', '#explore', '#results', '#dataset', '#cite']) {
  await page.evaluate((s) => {
    document.documentElement.style.scrollBehavior = 'auto';
    document.querySelector(s).scrollIntoView({ block: 'center' });
  }, sel);
  await wait(1200);
}
await page.evaluate(() => document.querySelector('#explore').scrollIntoView({ block: 'start' }));
for (const b of await page.$$('#ex-cats button')) {
  await b.click();
  await wait(1500);
}
const thumbs = await page.$$('#ex-thumbs button');
if (thumbs[3]) {
  await thumbs[3].click();
  await wait(1500);
}
await page.click('#ex-play');
await wait(2000);
if (shot) await page.screenshot({ path: shot, type: 'jpeg', quality: 75 });

const broken = await page.evaluate(() => [...document.images].filter((i) => i.complete && !i.naturalWidth).map((i) => i.src));
console.log('console errors:', errors);
console.log('failed requests:', failed);
console.log('broken images:', broken);
await browser.close();
process.exit(errors.length || failed.length || broken.length ? 1 : 0);
