// Records the five-step walkthrough as a video: node scripts/video.mjs <out.webm> [url] [width] [height] [scale]
// Needs ffmpeg on the PATH (used by puppeteer's screencast). Convert to mp4 afterwards, see README.
import puppeteer from 'puppeteer-core';

const out = process.argv[2] ?? 'walkthrough.webm';
const url = process.argv[3] ?? 'http://127.0.0.1:5184/';
// a 1280 x 720 layout recorded at 1.5x gives a 1920 x 1080 video with text large enough for a phone feed
const width = Number(process.argv[4] ?? 1280);
const height = Number(process.argv[5] ?? 720);
const scale = Number(process.argv[6] ?? 1.5);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--hide-scrollbars'],
});
const page = await browser.newPage();
await page.setViewport({ width, height, deviceScaleFactor: scale });
await page.goto(url, { waitUntil: 'networkidle0' });
await page.evaluate(() => (document.documentElement.style.scrollBehavior = 'auto'));
// the site's top bar is navigation, which a video does not need
await page.addStyleTag({ content: 'header.nav { display: none !important; }' });
await wait(2500);

// eased scroll that puts the middle of a step in the middle of the screen
const glide = (step, ms) =>
  page.evaluate(
    (step, ms) =>
      new Promise((done) => {
        const el = document.querySelector(`.step[data-step="${step}"]`);
        const r = el.getBoundingClientRect();
        const from = scrollY;
        const to = Math.max(0, from + r.top + r.height / 2 - innerHeight / 2);
        const t0 = performance.now();
        const tick = (now) => {
          const k = Math.min(1, (now - t0) / ms);
          const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
          scrollTo(0, from + (to - from) * e);
          if (k < 1) requestAnimationFrame(tick);
          else done();
        };
        requestAnimationFrame(tick);
      }),
    step,
    ms,
  );

const recorder = await page.screencast({ path: out, scale });
await wait(3500); // hero
for (const step of ['cloud', 'segments', 'masks', 'filter']) {
  await glide(step, 1600);
  await wait(4200);
}
await glide('paths', 1600);
await wait(2200);
await page.click('#story-play');
// the spray runs once from the first waypoint to the last
await page.waitForFunction(() => document.querySelector('#story-play span')?.textContent !== 'Pause', { timeout: 60000, polling: 250 }).catch(() => {});
await wait(2500);
await recorder.stop();
await browser.close();
console.log('saved', out);
