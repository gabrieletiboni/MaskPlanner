// Screenshots of the walkthrough steps: node scripts/shots.mjs <out_dir> [url]
import puppeteer from 'puppeteer-core';
const out = process.argv[2];
const url = process.argv[3] ?? 'http://127.0.0.1:5183/';
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 860, deviceScaleFactor: 1 });
await page.goto(url, { waitUntil: 'networkidle0' });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
await wait(9000);
await page.screenshot({ path: `${out}/s_hero.jpg`, type: 'jpeg', quality: 80 });
for (const step of ['cloud', 'segments', 'masks', 'filter', 'paths']) {
  await page.evaluate((s) => { document.documentElement.style.scrollBehavior = 'auto'; document.querySelector(`[data-step=${s}]`).scrollIntoView({ block: 'center' }); }, step);
  await wait(2500);
  await page.screenshot({ path: `${out}/s_${step}.jpg`, type: 'jpeg', quality: 80 });
}
await browser.close();
