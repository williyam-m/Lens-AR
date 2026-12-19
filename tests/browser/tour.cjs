const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

async function check(browser, width, height, reducedMotion) {
  const page = await browser.newPage({ viewport: { width, height }, reducedMotion });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(process.env.BASE_URL || 'http://localhost:8000');
  await page.waitForSelector('#samples img');
  const tour = page.locator('.tour');
  const buttons = tour.locator('nav button');
  const current = i => page.waitForFunction(i =>
    document.querySelectorAll('.tour article')[i].inert === false &&
    document.querySelectorAll('.tour nav button')[i].hasAttribute('aria-current'), i);
  await current(0);
  assert.equal(await tour.evaluate(el => el.classList.contains('scrub')), reducedMotion === 'no-preference');
  assert.ok(await tour.locator('img').evaluateAll(images => images.every(img => img.naturalWidth > 0)));
  if (reducedMotion === 'no-preference') {
    for (const [fraction, index] of [[.53, 1], [.98, 2], [.12, 0]]) {
      await tour.evaluate((el, fraction) => {
        const stage = el.firstElementChild;
        scrollBy(0, el.getBoundingClientRect().top - parseFloat(getComputedStyle(stage).top)
          + fraction * (el.offsetHeight - stage.offsetHeight));
      }, fraction);
      await current(index);
    }
    const reveal = await tour.evaluate(el => parseFloat(el.firstElementChild.style.getPropertyValue('--round')));
    assert.ok(reveal > 0 && reveal < 100);
  }
  await buttons.nth(2).click();
  await current(2);
  await page.waitForFunction(() => +document.querySelector('.tour-stage').style.getPropertyValue('--vote') === 1);
  await buttons.nth(1).click();
  await current(1);
  await page.waitForFunction(() => +document.querySelector('.tour-stage').style.getPropertyValue('--fit') > .98);
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await page.click('#skipTour');
  await page.waitForFunction(() => document.activeElement.matches('.models') &&
    document.querySelector('.models').getBoundingClientRect().top < innerHeight);
  assert.deepEqual(errors, []);
  await page.close();
}
(async () => {
  const browser = await chromium.launch({ channel: 'chrome' });
  try {
    await check(browser, 1360, 850, 'no-preference');
    await check(browser, 390, 844, 'no-preference');
    await check(browser, 390, 844, 'reduce');
    console.log('Walkthrough passed on desktop, mobile and reduced motion.');
  } finally { await browser.close(); }
})();
