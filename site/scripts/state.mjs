// Checks that the explorer keeps the chosen method across category and view changes: node scripts/state.mjs [url]
import puppeteer from 'puppeteer-core';
const url = process.argv[2] ?? 'http://127.0.0.1:5184/';
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900 });
await page.goto(url, { waitUntil: 'networkidle0' });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
await page.evaluate(() => { document.documentElement.style.scrollBehavior = 'auto'; document.querySelector('#explore').scrollIntoView(); });
await wait(2500);
const state = () => page.evaluate(() => ({
  method: document.querySelector('#ex-source [aria-pressed=true]')?.dataset.value,
  view: document.querySelector('#ex-stage [aria-pressed=true]')?.dataset.value,
  views: [...document.querySelectorAll('#ex-stage button')].filter((b) => !b.hidden).map((b) => b.dataset.value).join(','),
}));
const log = async (what) => console.log(what.padEnd(34), JSON.stringify(await state()));
await log('start');
await page.click('#ex-source [data-value=pathwise]'); await wait(600); await log('pick path-wise');
await page.click('#ex-cats [data-id="cuboids-v2"]'); await wait(2500); await log('change category');
await page.click('#ex-stage [data-value=cloud]'); await wait(600); await log('view: input');
await page.click('#ex-cats [data-id="containers-v2"]'); await wait(2500); await log('change category again');
await page.click('#ex-stage [data-value=paths]'); await wait(600); await log('view: paths');
await page.click('#ex-source [data-value=pred]'); await wait(600); await log('pick MaskPlanner');
await page.click('#ex-stage [data-value=masks]'); await wait(600); await log('view: masks');
await page.click('#ex-cats [data-id="windows-v2"]'); await wait(2500); await log('change category');
await page.click('#ex-source [data-value=gt]'); await wait(600); await log('pick ground truth');
await browser.close();
