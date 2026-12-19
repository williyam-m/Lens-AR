// Run against a local server. A bundled model drives a real MediaStream so
// camera tests never request access to the developer's webcam.
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  const errors = [];
  page.setDefaultTimeout(45000);
  page.on('pageerror', err => errors.push(err.message));
  page.on('response', response => {
    if (response.status() >= 400) errors.push(response.status() + ' ' + response.url());
  });
  await page.goto(process.env.BASE_URL || 'http://localhost:8000');
  await page.waitForSelector('#samples img');
  const click = id => page.click('#' + id);
  const checkWidth = async () => assert.ok(await page.evaluate(() =>
    document.documentElement.scrollWidth <= window.innerWidth));

  const models = page.locator('#samples button:visible');
  const all = await models.count();
  for (const group of ['men', 'kids', 'women', '']) {
    await page.selectOption('#gender', group);
    const shown = await models.evaluateAll(buttons => buttons.map(b => b.dataset.group));
    if (group) {
      assert.ok(shown.length && shown.length < all);
      assert.ok(shown.every(g => g === group));
    } else assert.equal(shown.length, all);
  }
  await checkWidth();
  const session = page.waitForResponse(r => r.url().endsWith('/api/session'));
  await models.first().click();
  const { picks } = await (await session).json();
  assert.equal(picks.length, 10);
  await page.waitForFunction(() => document.querySelectorAll('.pick img').length === 10);
  for (const frame of picks) {
    await page.locator('.pick[data-id="' + frame.id + '"]').click();
    await page.waitForSelector('#dlBtn:enabled');
    const fit = await page.locator('.fitbar').evaluate(bar => {
      const track = bar.getBoundingClientRect();
      const marker = bar.firstElementChild.getBoundingClientRect();
      return {
        value: Number(bar.getAttribute('aria-valuenow')),
        offset: marker.x + marker.width / 2 - track.x - track.width / 2,
        width: track.width, height: track.height,
      };
    });
    assert.equal(fit.value, Math.max(-14, Math.min(14, frame.fit.diff_mm)));
    assert.ok(fit.width > 100 && fit.height > 0);
    assert.equal(Math.sign(Math.round(fit.offset * 10)), Math.sign(fit.value));
  }
  await checkWidth();
  await page.locator('#angleRow input').setInputFiles(require('node:path').resolve(__dirname, '../../data/sample_faces/face_5.jpg'));
  await page.waitForSelector('#angleRow button:nth-child(2).active');
  await page.waitForSelector('#dlBtn:enabled');
  await page.click('#angleRow button:first-child');
  await page.waitForSelector('#dlBtn:enabled');
  await click('addCart');
  await click('cart');
  await page.click('#items button');
  await page.keyboard.press('Escape');
  await click('restartBtn');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw Error('denied'); };
  });
  await click('selfieBtn');
  await page.waitForSelector('#fallbackUpload');
  await click('closeCamera');
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 640;
      const ctx = canvas.getContext('2d');
      const draw = () => ctx.drawImage(document.querySelector('#samples img'), 0, 0, 640, 640);
      draw();
      const stream = canvas.captureStream(10);
      const timer = setInterval(() => stream.active ? draw() : clearInterval(timer), 100);
      window.testStream = stream;
      return stream;
    };
  });
  await click('selfieBtn');
  await click('snap');
  await click('retake');
  await click('snap');
  assert.equal(await page.evaluate(() => testStream.active), false);
  await click('confirmPhoto');
  await page.waitForSelector('#picks img');
  await checkWidth();
  await click('browsePhoto');
  await page.waitForSelector('#fitChip');
  await page.waitForFunction(() => window.__lensai.studio.parts);
  await checkWidth();
  await page.click('[data-tab=scene]');
  await page.click('#optBg [data-v=studio]');
  await page.waitForFunction(() => __lensai.studio._hasMask);
  const matte = await page.evaluate(() => {
    const { data, width, height } = __lensai.studio.maskTex.image;
    return [data[0], data[Math.floor(height / 2) * width + Math.floor(width / 2)]];
  });
  assert.ok(matte[0] < 100 && matte[1] > 180, 'Expected background in corner, face in centre');
  await page.click('#optBg [data-v=blur]');
  await page.waitForFunction(() => __lensai.studio._blurFresh);
  await page.click('[data-tab=design]');
  await click('captureBtn');
  await page.waitForSelector('.look img');
  await click('srcCamBtn');
  await page.waitForSelector('#freeze:enabled');
  await page.waitForFunction(() => __lensai.studio._hasMask);
  await click('freeze');
  await page.waitForSelector('#stepResults');
  assert.equal(await page.evaluate(() => testStream.active), false);
  assert.deepEqual(errors, []);
  console.log('Gallery, fit meter, cart, selfie, studio, masks, capture and live switching passed.');
}

(async () => {
  const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-swiftshader'] });
  try { await run(browser); } finally { await browser.close(); }
})();
