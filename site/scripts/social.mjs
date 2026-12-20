// Saves the link-preview image (1200x630) from the running dev server: node scripts/social.mjs
import puppeteer from 'puppeteer-core';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'] });
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 630, deviceScaleFactor: 1 });
await page.goto(process.env.SITE_URL ?? 'http://127.0.0.1:5183/', { waitUntil: 'networkidle0' });
await page.addStyleTag({ content: '.nav,.scroll-cue,.actions{display:none!important}.step-hero{padding-top:0!important}' });
await new Promise((r) => setTimeout(r, 9000));
await page.screenshot({ path: new URL('../public/assets/img/social_card.jpg', import.meta.url).pathname, type: 'jpeg', quality: 88 });
await browser.close();
