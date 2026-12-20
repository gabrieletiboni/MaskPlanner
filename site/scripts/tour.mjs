// Screenshots of the explorer (every method, per category) and of the limitations section.
// usage: node scripts/tour.mjs <out_dir> [url] [width] [height]
import puppeteer from 'puppeteer-core';
const out = process.argv[2];
const url = process.argv[3] ?? 'http://127.0.0.1:5183/';
const width = Number(process.argv[4] ?? 1440);
const height = Number(process.argv[5] ?? 900);
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'] });
const page = await browser.newPage();
const errors = [];
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
page.on('pageerror', (e) => errors.push(String(e)));
await page.setViewport({ width, height, deviceScaleFactor: 1, isMobile: width < 600, hasTouch: width < 600 });
await page.goto(url, { waitUntil: 'networkidle0' });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const show = (sel) => page.evaluate((s) => { document.documentElement.style.scrollBehavior = 'auto'; document.querySelector(s).scrollIntoView({ block: 'start' }); window.scrollBy(0, -60); }, sel);
const shot = (name, sel) => (sel ? page.$(sel).then((el) => el.screenshot({ path: `${out}/${name}.jpg`, type: 'jpeg', quality: 78 })) : page.screenshot({ path: `${out}/${name}.jpg`, type: 'jpeg', quality: 78 }));
await wait(3000);
await show('#explore');
const cats = await page.$$eval('#ex-tabs button', (bs) => bs.map((b) => b.dataset.id));
for (const cat of cats) {
  await page.click(`#ex-tabs button[data-id="${cat}"]`);
  await wait(2500);
  for (const m of ['pred', 'gt', 'segwise', 'pointwise', 'autoreg', 'pathwise']) {
    await page.click(`#ex-source button[data-value="${m}"]`);
    await wait(900);
    await shot(`ex_${cat}_${m}`, width < 600 ? undefined : '.explorer-main');
  }
}
await shot('explorer_full');
await show('#limits');
await wait(3500);
const n = await page.$$eval('.limit-card', (c) => c.length);
for (let i = 0; i < n; i++) {
  await page.click(`.limit-card:nth-child(${i + 1})`);
  await wait(2200);
  for (const m of ['pred', 'gt']) {
    await page.click(`#limits-source button[data-value="${m}"]`);
    await wait(700);
    await shot(`limit_${i}_${m}`, width < 600 ? undefined : '.limits-main');
  }
}
await shot('limits_full');
console.log('errors', JSON.stringify(errors));
await browser.close();
