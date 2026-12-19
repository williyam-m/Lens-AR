// Explicit, billable test. Excluded from npm test to avoid accidental AWS calls.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const path = require('node:path');

async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 1300, height: 1000 } });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('response', r => { if (r.status() >= 400) errors.push(r.status() + ' ' + r.url()); });
  await page.goto(process.env.BASE_URL || 'http://localhost:8372');
  await page.setInputFiles('#fileInput', path.resolve(__dirname, '../../data/pool/p_17.jpg'));
  await page.waitForSelector('#generateViews');
  const generated = page.waitForResponse(r => r.url().endsWith('/portraits'), { timeout: 420000 });
  await page.click('#generateViews');
  const result = await generated;
  const views = await result.json();
  assert.equal(result.status(), 200, views.detail);
  assert.equal(views.length, 3);
  console.log('Studio views', views.map(v => [v.view, v.yaw]));
  const loaded = () => page.waitForFunction(() =>
    [...document.querySelectorAll('#aiViews img')].filter(img => img.naturalWidth).length === 3);
  await loaded();
  await page.click('#aiViews .angle:nth-child(2)');
  await page.waitForFunction(() => document.querySelector('#stageMeta').textContent.includes('Right'));
  await page.click('.pick:nth-child(2)');
  await page.waitForSelector('#dlBtn:enabled');
  await loaded();
  if (process.env.PREVIEW_PATH) await page.screenshot({ path: process.env.PREVIEW_PATH });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('#aiViews .angle:nth-child(3)');
  await page.waitForFunction(() => document.querySelector('#stageMeta').textContent.includes('Left'));
  await page.locator('#angleRow input').setInputFiles(path.resolve(__dirname, '../../data/sample_faces/face_5.jpg'));
  await page.waitForFunction(() => document.querySelectorAll('#angleRow button').length === 2);
  await page.waitForSelector('#dlBtn:enabled');
  await page.click('#aiViews .angle:first-child');
  await page.waitForSelector('#dlBtn:enabled');
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
  console.log('Local turns, fitting, switching and manual angles passed.');
}

(async () => {
  const browser = await chromium.launch({ channel: 'chrome' });
  try { await run(browser); } finally { await browser.close(); }
})();
