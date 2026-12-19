const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');
const base = process.env.BASE_URL || 'http://localhost:8000';
const position = { latitude: 12.9716, longitude: 77.5946 };

async function run(browser) {
  const errors = [];
  const pages = [];
  for (const width of [1360, 390]) {
    const page = await browser.newPage({
      viewport: { width, height: 900 }, geolocation: position,
      permissions: ['geolocation', 'clipboard-read', 'clipboard-write'],
    });
    page.on('pageerror', error => { errors.push(error.message); console.error(error); });
    page.setDefaultTimeout(30000);
    await page.goto(base);
    await page.waitForSelector('#samples img');
    pages.push(page);
  }
  const [host, viewer] = pages;
  await host.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 640;
      const draw = () => canvas.getContext('2d').drawImage(document.querySelector('#samples img'), 0, 0, 640, 640);
      draw();
      setInterval(draw, 100);
      return canvas.captureStream(10);
    };
  });
  await host.click('#navCommunity');
  await host.click('#socialStart');
  await host.waitForSelector('#fitChip');
  await host.fill('#sessionTitle', 'Pick my frames');
  await host.click('#startBroadcast');
  await host.waitForSelector('#hostLooks .choice');
  await host.bringToFront();
  await host.click('#shareLink');
  const link = await host.evaluate(() => navigator.clipboard.readText());
  assert.match(link, /#live=/);
  await viewer.goto(link);
  await viewer.click('#acceptInvite');
  await viewer.waitForFunction(() => document.querySelector('#streamImage').naturalWidth > 0);
  await viewer.fill('#commentText', 'Try the round pair <b>please</b>');
  await viewer.click('#commentForm button');
  await host.locator('#chatLog').getByText(/Try the round pair/).waitFor();
  assert.equal(await host.locator('#chatLog b').count(), 0);
  await host.fill('#commentText', 'How about these?');
  await host.press('#commentText', 'Enter');
  await viewer.locator('#chatLog').getByText(/How about these/).waitFor();
  await viewer.click('#reportCreator');
  await viewer.click('#cancelReport');
  assert.ok(await viewer.isEnabled('#reportCreator'));
  if (process.env.TEST_REPORTS === '1') {
    for (const [page, selector] of [[viewer, '#reportCreator'], [host, '#chatLog .flag']]) {
      await page.click(selector);
      await page.selectOption('#reportReason', 'other');
      await page.fill('#reportDetails', 'Private test report');
      await page.click('#submitReport');
      await page.waitForSelector(selector + ':disabled');
    }
    assert.equal(await host.getByText('Private test report').count(), 0);
  }
  await host.locator('#chatLog').getByText('Remove').first().click();
  await viewer.waitForFunction(() => document.querySelectorAll('#chatLog .comment').length === 1);
  await viewer.click('#viewerLooks button');
  await host.getByText('1 vote', {exact:true}).first().waitFor();
  await host.locator('.fcard:not(.active)').first().click();
  await viewer.waitForFunction(() => document.querySelectorAll('#viewerLooks button').length >= 2);
  await viewer.locator('#viewerLooks button[aria-pressed=false]').first().click();
  await viewer.click('#sendHeart');
  await viewer.waitForSelector('#sendHeart[aria-pressed=true]');
  assert.ok(await viewer.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await host.click('#endBroadcast');
  await viewer.waitForSelector('#community');
  await viewer.click('[data-page=rewards]');
  await viewer.getByText('10 Lenskart Points').waitFor();
  await viewer.locator('#offers button').first().click();
  await viewer.waitForSelector('#wallet code');
  await viewer.click('.brand');
  await viewer.locator('#samples button').first().click();
  await viewer.click('#addCart');
  await viewer.click('#cart');
  await viewer.click('#cartReward button');
  await viewer.getByText(/applied ·/).waitFor();
  await viewer.keyboard.press('Escape');
  await viewer.click('#navCommunity');
  await viewer.click('[data-page=discover]');
  await host.click('#goLive');
  await host.check('input[value=public]');
  assert.equal(await host.locator('#hexPreview polygon').count(), 7);
  await host.click('#startBroadcast');
  await host.waitForSelector('#hostLooks .choice');
  await viewer.click('#locate');
  await viewer.waitForSelector('#sessions button');
  await viewer.click('#sessions button');
  await viewer.waitForFunction(() => document.querySelector('#streamImage').naturalWidth > 0);
  assert.equal(await viewer.locator('#chatLog .comment').count(), 0);
  await viewer.fill('#commentText', 'Nice frames!');
  await viewer.press('#commentText', 'Enter');
  await host.locator('#chatLog').getByText(/Nice frames/).waitFor();
  await host.click('#navCommunity');
  await viewer.waitForSelector('#community');
  assert.deepEqual(errors, []);
  console.log('Private and public broadcasts, live frame switching, votes, hearts, wallet and cart passed.');
}
(async () => {
  const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-swiftshader'] });
  try { await run(browser); } finally { await browser.close(); }
})();
