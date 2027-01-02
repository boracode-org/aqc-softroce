#!/usr/bin/env node
/**
 * Download official public Shareable-License Broadcom NetXtreme-E packages
 * from docs.broadcom.com using headless Chrome CDP. Clicks the public
 * "I Agree" EULA button and logs any network redirect/download URL.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const OUT_DIR = process.argv[2] || '/tmp/broadcom_fw';
const URLS = [
  'https://docs.broadcom.com/docs/BCM957416N4160C_FW_228.1.111.0',
  'https://docs.broadcom.com/docs/BCM957416N4160C_FW_238.1.169.0',
  'https://docs.broadcom.com/docs/NXE_Linux_niccli_238.1.169.0',
  'https://docs.broadcom.com/docs/NXE_Linux_Installer-228.1.111.0',
  'https://docs.broadcom.com/docs/Release_Notes-238.1.169.0',
];

function findChrome() {
  const cache = path.join(os.userInfo().homedir, 'Library', 'Caches', 'ms-playwright');
  const found = fs.readdirSync(cache)
    .filter((n) => n.startsWith('chromium_headless_shell-'))
    .sort()
    .map((n) => path.join(cache, n, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell'))
    .filter((p) => fs.existsSync(p));
  if (!found.length) throw new Error(`no chrome-headless-shell in ${cache}`);
  return found.at(-1);
}

const pause = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'brcm-dl-'));
  const chrome = spawn(findChrome(), [
    '--remote-debugging-port=0',
    `--user-data-dir=${profile}`,
    '--window-size=1280,900',
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });

  try {
    const wsUrl = await new Promise((resolve, reject) => {
      let buf = '';
      chrome.stderr.on('data', (d) => {
        buf += d;
        const m = buf.match(/DevTools listening on (ws:\S+)/);
        if (m) resolve(m[1]);
      });
      chrome.on('exit', (code) => reject(new Error(`chrome exited ${code}: ${buf.slice(-400)}`)));
    });
    const host = new URL(wsUrl).host;
    const tabs = await (await fetch(`http://${host}/json`)).json();
    const tab = tabs.find((t) => t.type === 'page');
    const ws = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

    let nextId = 0;
    const pending = new Map();
    const dlEvents = [];
    ws.onmessage = ({ data }) => {
      const msg = JSON.parse(data);
      if (msg.method === 'Network.responseReceived') {
        const u = msg.params?.response?.url || '';
        if (/download|file|pkg|zip|pdf|cloudfront|akamaized|brcm|eula|accept/i.test(u) && !/\.js|\.css|fonts|cookielaw|gtm/i.test(u)) {
          dlEvents.push({ url: u, status: msg.params.response.status, ct: msg.params.response.mimeType });
        }
      }
      if (msg.method === 'Page.downloadWillBegin') {
        console.log('  DOWNLOAD_BEGIN:', msg.params.url, '->', msg.params.suggestedFilename);
      }
      if (msg.method === 'Page.downloadProgress' && msg.params.state === 'completed') {
        console.log('  DOWNLOAD_DONE:', msg.params.guid, 'bytes:', msg.params.receivedBytes);
      }
      if (!msg.id || !pending.has(msg.id)) return;
      const [res, rej] = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = ++nextId;
      pending.set(id, [res, rej]);
      ws.send(JSON.stringify({ id, method, params }));
    });
    const evalJs = async (expression) => {
      const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      return r.result?.value;
    };

    await send('Page.enable');
    await send('Network.enable');
    await send('Runtime.enable');
    await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: OUT_DIR, eventsEnabled: true });

    for (const url of URLS) {
      dlEvents.length = 0;
      const before = new Set(fs.readdirSync(OUT_DIR));
      console.log(`==> ${url}`);
      await send('Page.navigate', { url });
      // Wait for SPA to render either "I Agree" or "Click here to Download"
      let ready = null;
      for (let i = 0; i < 15; i++) {
        await pause(1000);
        ready = await evalJs(`(() => {
          const btns = Array.from(document.querySelectorAll('button, a, input[type=button], input[type=submit]'));
          const hit = btns.find(el => /i agree|i accept|click here to download/i.test((el.innerText || el.value || '').trim()));
          return hit ? { tag: hit.tagName, text: (hit.innerText || hit.value).trim(), cls: hit.className } : null;
        })()`);
        if (ready) break;
      }
      console.log('  ready:', JSON.stringify(ready));
      // Scroll license div if present, then click "I Agree" specifically (never "Click here to Download" loop)
      const act = await evalJs(`(() => {
        const sc = document.getElementById('scrollable');
        if (sc) sc.scrollTop = sc.scrollHeight;
        const btns = Array.from(document.querySelectorAll('button, a, input'));
        const agree = btns.find(el => /^i agree$|^i accept$|^accept$|^agree$/i.test((el.innerText || el.value || '').trim()));
        if (agree) {
          agree.disabled = false;
          agree.click();
          return { action: 'clicked_agree', tag: agree.tagName, cls: agree.className };
        }
        const dl = btns.find(el => /click here to download/i.test((el.innerText || el.value || '').trim()));
        if (dl) {
          return { action: 'found_dl_only', html: dl.outerHTML.slice(0, 200) };
        }
        return { action: 'none', btns: btns.map(b => (b.innerText || b.value || '').trim()).filter(Boolean).slice(0, 20) };
      })()`);
      console.log('  act:', JSON.stringify(act));
      // Wait for file download
      let got = null;
      for (let i = 0; i < 20; i++) {
        await pause(1000);
        const now = fs.readdirSync(OUT_DIR);
        const fresh = now.filter((f) => !before.has(f) && !f.endsWith('.crdownload'));
        if (fresh.length) { got = fresh; break; }
      }
      if (got) {
        console.log('  SAVED:', got);
      } else {
        console.log('  NET:', JSON.stringify(dlEvents.slice(-8)));
      }
    }
    ws.close();
  } finally {
    chrome.kill('SIGTERM');
    await pause(500);
    fs.rmSync(profile, { recursive: true, force: true });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
