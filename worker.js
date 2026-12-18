/* PPP.CNC engine worker: Pyodide (Python in the browser) + numpy + shapely + our engine (engine/*.py).
   Everything is loaded from this site and cached offline by sw.js. */
importScripts('pyodide/pyodide.js');
let py = null, ready = null;
const ENGINE = ['eps.py', 'cam.py', 'check.py', 'app.py'];
function boot(v) {
  if (!ready) ready = (async () => {
    postMessage({ t: 'status', msg: 'กำลังโหลดเครื่องคำนวณ (Python)…' });
    py = await loadPyodide({ indexURL: new URL('pyodide/', location.href).href });
    postMessage({ t: 'status', msg: 'กำลังโหลด numpy + shapely…' });
    await py.loadPackage(['numpy', 'shapely']);
    py.FS.mkdirTree('/eng');
    for (const f of ENGINE) {
      const r = await fetch('engine/' + f + '?v=' + v);
      if (!r.ok) throw new Error('โหลด engine/' + f + ' ไม่ได้');
      py.FS.writeFile('/eng/' + f, await r.text());
    }
    py.runPython('import sys; sys.path.insert(0, "/eng"); import app');
    postMessage({ t: 'ready' });
  })();
  return ready;
}
let lastName = null;   // the open file stays in /in.eps; after a crash we reload Python and reopen it
async function recover(v) {
  ready = null; py = null;
  const data = lastData;
  await boot(v);
  if (data) { py.FS.writeFile('/in.eps', data); py.globals.set('NAME', lastName); py.runPython('app.open_eps(open("/in.eps","rb").read(), NAME)'); }
}
let lastData = null;
onmessage = async (e) => {
  const m = e.data;
  try {
    await boot(m.v || '');
    if (m.t === 'open') {
      lastData = new Uint8Array(m.buf); lastName = m.name;
      py.FS.writeFile('/in.eps', lastData);
      py.globals.set('NAME', m.name);
      postMessage({ t: 'opened', id: m.id, res: JSON.parse(py.runPython('app.open_eps(open("/in.eps","rb").read(), NAME)')) });
    } else if (m.t === 'part') {
      py.globals.set('IDS', JSON.stringify(m.ids || []));
      postMessage({ t: 'part', id: m.id, res: JSON.parse(py.runPython(`app.part_ids(${m.index | 0}, IDS)`)) });
    } else if (m.t === 'make') {
      py.globals.set('OPTS', JSON.stringify(m.opts || {}));
      const s = py.runPython(`app.make(${m.index | 0}, OPTS)`);
      postMessage({ t: 'made', id: m.id, index: m.index, res: JSON.parse(s) });
    }
  } catch (err) {
    let msg = String(err && err.message || err);
    if (err && (err.pyodide_fatal_error || /fatal|CppException/i.test(msg))) {
      // a crash inside the geometry library kills Python: start it again so the other sheets still work
      msg = 'เครื่องคำนวณขัดข้องที่แผ่นนี้ (' + msg.slice(0, 120) + ') — โหลดเครื่องคำนวณใหม่แล้ว ส่งไฟล์ EPS นี้ให้ผู้ดูแลแอพพลิเคชั่นตรวจ';
      try { await recover(m.v || ''); } catch (e2) { msg += ' · โหลดใหม่ไม่สำเร็จ ปิดแล้วเปิดแอพพลิเคชั่นใหม่'; }
    }
    postMessage({ t: 'error', id: m.id, msg });
  }
};
