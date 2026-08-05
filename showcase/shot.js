const { chromium } = require('C:/Users/10pi/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');

(async () => {
  const paths = [
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  ];
  const fs = require('fs');
  const exe = paths.find(p => fs.existsSync(p));
  const browser = await chromium.launch(exe ? { executablePath: exe } : { channel: 'msedge' });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR: ' + e.message));
  await page.goto('file:///C:/desktoppp/hello-agent/chap11/showcase/index.html', { waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  const rows = await page.locator('#tbody tr').count();
  const imgs = await page.locator('img').count();
  const broken = await page.locator('img').evaluateAll(imgs => imgs.filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src));
  console.log(JSON.stringify({ rows, imgs, broken, errors }, null, 2));
  await page.screenshot({ path: 'C:/desktoppp/hello-agent/chap11/showcase/shot_full.png', fullPage: true });
  await page.screenshot({ path: 'C:/desktoppp/hello-agent/chap11/showcase/shot_top.png' });
  await browser.close();
})();
