// One explorer screenshot: node scripts/one.mjs <out.jpg> <category> <thumb index> <stage> <source> [url] [spray progress 0..1]
import puppeteer from 'puppeteer-core';
const [out, cat, idx, stage, source, url = 'http://127.0.0.1:5183/', spray] = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
await page.goto(url, { waitUntil: 'networkidle0' });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
await page.evaluate(() => { document.documentElement.style.scrollBehavior = 'auto'; document.querySelector('#explore').scrollIntoView(); });
await wait(1500);
await page.click(`#ex-cats button[data-id="${cat}"]`);
await wait(1500);
if (await page.$('#ex-thumbs')) await page.click(`#ex-thumbs button:nth-child(${Number(idx) + 1})`);
await wait(2000);
await page.click(`#ex-stage button[data-value="${stage}"]`);
await wait(600);
if (stage === 'paths') await page.click(`#ex-source button[data-value="${source}"]`);
if (spray) {
  await page.$eval('#ex-scrub', (el, v) => { el.value = String(Math.round(v * 1000)); el.dispatchEvent(new Event('input', { bubbles: true })); }, Number(spray));
}
await wait(1500);
await (await page.$('.explorer')).screenshot({ path: out, type: 'jpeg', quality: 85 });
await browser.close();
