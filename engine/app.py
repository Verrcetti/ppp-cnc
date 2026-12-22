"""PPP.CNC entry point: one CorelDRAW EPS (one sheet) -> .tap file(s) + check report + preview data."""
import re, math, json, numpy as np
import eps, cam, check

WOODS = {'MDF6': 6.0, 'MDF4': 4.0, 'MDF9': 9.0, 'PLY9': 9.0, 'PLY5': 5.0, 'กระดาษอัด2.5': 2.5}

def bit_for(thick):
    return '3MM' if thick >= 8.5 else '2.5MM'

def parse_name(fname):
    """'1.2 CF9N MDF6 2.5MM.eps' -> dict(no='1.2', job='CF9N', wood='MDF6', bit='2.5MM')"""
    base = re.sub(r'\.eps$', '', fname, flags=re.I).strip()
    s = base.replace('กระดาษอัด 2.5', 'กระดาษอัด2.5')
    out = dict(base=base, no=None, wood=None, bit=None, r45=False, name=None)
    m = re.match(r'^(\d+)(?:\.(\d+))?\.?\s+', s)
    if m:
        out['no'] = m.group(1); s = s[m.end():]
    toks = s.split()
    rest = []
    for t in toks:
        u = t.upper()
        if u in WOODS or t in WOODS: out['wood'] = u if u in WOODS else t
        elif u == 'R45': out['r45'] = True
        elif re.fullmatch(r'\d+(\.\d+)?MM', u): out['bit'] = u
        else: rest.append(t)
    out['name'] = ' '.join(rest) or None
    return out

def out_name(info, wood, job, n_files, idx):
    wood_txt = 'กระดาษอัด 2.5' if wood == 'กระดาษอัด2.5' else wood
    if not info['no']:
        stem = ' '.join(x for x in [info['name'], wood_txt] if x) or 'sheet'
        return f'{stem} {job}'
    pre = f"{info['no']}.{idx + 1}" if n_files > 1 else f"{info['no']}."
    return ' '.join(x for x in [pre, info['name'], wood_txt, job] if x)

def _thin(p, tol=0.05, cap=600):
    """fewer points for the on-screen drawing; keeps both end points (plain striding dropped the last stretch)"""
    p = np.asarray(p)
    if len(p) <= cap: return p
    from shapely.geometry import LineString
    while True:
        q = np.asarray(LineString(p).simplify(tol, preserve_topology=False).coords)
        if len(q) <= cap or tol > 2: return q
        tol *= 2

def preview_data(items, TP, meta, moves, tool, W, H, thick, frames=None):
    draw = []
    for it in items:
        p = _thin(it['pts'])
        draw.append(dict(i=it.get('_i', -1), k=it['kind'], c=1 if it['closed'] else 0, r=it.get('rgb'), p=np.round(p, 2).ravel().tolist()))
    tps = []
    for m in meta:
        seg = moves[m['m0']:m['m1']]
        cuts = []; plunges = []; rapids = []; cur = None; length = 0.0; prev = None
        for (g, x, y, z) in seg:
            if prev is None: prev = (x, y, z)
            px, py, pz = prev
            if g == 1 and (x, y) == (px, py):
                if z < pz: plunges.append([round(x, 2), round(y, 2), z])
                cur = [round(x, 2), round(y, 2)]; cuts.append(cur)
            elif g == 1:
                length += math.hypot(x - px, y - py)
                if cur is None: cur = [round(px, 2), round(py, 2)]; cuts.append(cur)
                cur += [round(x, 2), round(y, 2)]
            else:
                if (x, y) != (px, py): rapids += [round(px, 2), round(py, 2), round(x, 2), round(y, 2)]
                cur = None
            prev = (x, y, z)
        tps.append(dict(name=m['name'], kind=m['kind'], depth=m['depth'], levels=m['levels'], n=m['n'],
                        cuts=cuts, plunges=plunges, rapids=rapids, length=round(length / 1000, 2),
                        minutes=round(length / tool['feed'] + sum(SAFE_Z - p[2] for p in plunges) / tool['plunge'], 1)))
    return dict(W=W, H=H, thick=thick, frames=frames or [[0, 0, W, H]], tool=dict(name=tool['name'], dia=tool['dia'], feed=tool['feed'], plunge=tool['plunge'],
                rpm=tool['rpm'], pass_depth=tool['pass_depth']), draw=draw, tps=tps,
                minutes=round(sum(t['minutes'] for t in tps), 1))

SAFE_Z = 6.0

def _ans(a):
    if a is None: return None
    if isinstance(a, str): return dict(v=a)
    return a

def clamp_depth(d, t):
    """groove depth: at least 0.5, at most thickness - 1 (company rule 15/12/2569)"""
    return round(max(0.5, min(float(d), t - 1.0)), 2)

def run_sheet(sh, info, multi, wood=None, bit=None, thick=None, answers=None, kerf_depth=None, pocket_depth=None, r45_depth=None, skip=None):
    answers = answers or {}
    skip = set(int(i) for i in (skip or []))
    w = wood or (None if multi else info['wood']) or sh['wood']
    if w is None: raise ValueError(f'แผ่น {sh["index"]}: ไม่รู้ชนิดไม้ (สีชิ้นงาน {sh["body_rgb"]}) — เลือกชนิดไม้เอง')
    t = float(thick) if thick else WOODS.get(w, sh['thick'])
    notes = list(sh['notes'])
    if skip:
        notes.append(f'ลบเส้นออก {len(skip)} เส้น (ไม่นำมาตัด)')
        for e, n in _edges_left(sh, skip).items():
            notes.append(f'ลบขอบชิ้นงานที่ {e} แต่ยังเหลือเส้นข้างใน {n} เส้น — เส้นพวกนั้นจะถูกตัดเป็นชิ้นเล็กแยก (ใช้ "ลบทั้งชิ้น" ถ้าจะเอาออกทั้งชิ้น)')
        sh = dict(sh, items=[it for it in sh['items'] if it.get('_i') not in skip])
    kd_def = round(t - 2.0, 2)
    if kerf_depth not in (None, ''):
        kd_def = clamp_depth(kerf_depth, t)
        if abs(kd_def - float(kerf_depth)) > 1e-6:
            notes.append(f'ความลึกร่อง {float(kerf_depth):g} มม. เกินที่ทำได้ (ไม้หนา {t:g} − 1 = {t - 1:g}) — ใช้ {kd_def:g} มม.')
    pd_def = cam.POCKET_DEPTH
    if pocket_depth not in (None, ''):
        pd_def = clamp_depth(pocket_depth, t)
        if abs(pd_def - float(pocket_depth)) > 1e-6:
            notes.append(f'ความลึก pocket {float(pocket_depth):g} มม. ใช้ไม่ได้ (ต้อง 0.5 ถึง ไม้หนา − 1 = {t - 1:g}) — ใช้ {pd_def:g} มม.')
    r45_def = round(t - 1.2, 2)
    if r45_depth not in (None, ''):
        r45_def = clamp_depth(r45_depth, t)
        if abs(r45_def - float(r45_depth)) > 1e-6:
            notes.append(f'ความลึก R45 {float(r45_depth):g} มม. ใช้ไม่ได้ (ต้อง 0.5 ถึง ไม้หนา − 1 = {t - 1:g}) — ใช้ {r45_def:g} มม.')
    how = {}
    for q in sh.get('ask', []):
        a = _ans(answers.get(q['id'])) or dict(v='skip' if q.get('open') else 'cut')
        how[(q['color'], bool(q.get('open')))] = a
    items = []
    for it in sh['items']:
        if it['kind'] == 'BODY': a = how.get((it['rgb'], False))
        elif it['kind'] == 'OTHER': a = how.get((it['rgb'], True)) or dict(v='skip')
        else: a = None
        if a is None: items.append(it); continue
        v = a.get('v')
        if v == 'skip': continue
        tb = a.get('tabs')
        if v == 'groove':
            d0 = float(a.get('d')) if a.get('d') not in (None, '') else t - 2.0
            d = clamp_depth(d0, t)
            if abs(d - d0) > 1e-6 and not any(n.startswith(f'ร่องสี {it["rgb"]}') for n in notes):
                notes.append(f'ร่องสี {it["rgb"]} ลึก {d0:g} มม. ใช้ไม่ได้ (ต้อง 0.5 ถึง ไม้หนา − 1 = {t - 1:g}) — ใช้ {d:g} มม.')
            it = dict(it, kind='KERF', kd=d)
        elif v == 'pocket':
            d0 = float(a.get('d')) if a.get('d') not in (None, '') else cam.POCKET_DEPTH
            d = clamp_depth(d0, t)
            if abs(d - d0) > 1e-6 and not any(n.startswith(f'pocket สี {it["rgb"]}') for n in notes):
                notes.append(f'pocket สี {it["rgb"]} ลึก {d0:g} มม. ใช้ไม่ได้ (ต้อง 0.5 ถึง ไม้หนา − 1 = {t - 1:g}) — ใช้ {d:g} มม.')
            it = dict(it, kind='POCKET', pd=d)
        elif v == 'intabs': it = dict(it, kind='INTABS', tabs=True if tb is None else bool(tb))
        elif v == 'purple': it = dict(it, kind='PURPLE', tabs=True if tb is None else bool(tb))
        elif it['kind'] == 'OTHER': continue
        else: it = dict(it, tabs=bool(tb))
        items.append(it)
    sh = dict(sh, items=items)
    nb = None if multi else (info['bit'] if info['bit'] in ('2.5MM', '3MM') else None)
    b = bit or nb or bit_for(t)
    feats, warn = cam.classify(sh['items'])
    jobs = (['R45'] if feats['R45'] else []) + [b]
    if not multi and info['r45'] and not feats['R45']:
        notes.append('ชื่อไฟล์มี R45 แต่ในแบบไม่มีเส้น R45 (สีแดง) — ทำแค่ไฟล์ดอกตัด')
    no = info['no'] if not multi else str(sh['index'])
    inf = dict(info, no=no)
    files = []
    for idx, job in enumerate(jobs):
        TP, w2, tool = cam.build_job(feats, job, t, kerf_depth=kd_def, pocket_depth=pd_def, r45_depth=r45_def)
        txt, meta, moves = cam.write_tap(TP, tool)
        res = check.check(sh['items'], txt, sh['W'], sh['H'], t, job, tool['dia'], tool['pass_depth'],
                          tab_thick=cam.TAB_THICK, pocket_depth=pd_def, kerf_depth=kd_def, r45_depth=r45_def)
        name = out_name(inf, w, job, len(jobs), idx)
        files.append(dict(name=name + '.tap', job=job, tap=txt, ok=not res['errors'], errors=res['errors'],
                          notes=res['notes'], warn=[x for x in warn + w2 if not x.startswith('micro')],
                          dropped=sum(1 for x in warn if x.startswith('micro')),
                          toolpaths=[dict(name=m['name'], kind=m['kind'], n=m['n'], levels=m['levels']) for m in meta],
                          kinds=res.get('kinds', {}), lines=txt.count('\n'),
                          preview=preview_data(sh['items'], TP, meta, moves, tool, sh['W'], sh['H'], t, sh['frames'])))
    return dict(index=sh['index'], W=sh['W'], H=sh['H'], wood=w, thick=t, bit=b, kerf_depth=kd_def, pocket_depth=pd_def, r45_depth=r45_def, body=sh['body_rgb'], kinds=sh['kinds'],
                notes=notes, files=files, defects=[d for d in sh.get('defects', []) if d['k'] not in skip])

def run(data, fname, opts=None):
    """opts: {sheet_index: dict(wood, bit, thick)} -> dict(info, sheets=[...])"""
    opts = opts or {}
    info = parse_name(fname)
    S = [s for s in eps.sheets(bytes(data))]
    multi = len(S) > 1
    out = []
    for sh in S:
        if sh.get('empty'):
            out.append(dict(index=sh['index'], W=sh['W'], H=sh['H'], empty=True, notes=sh['notes'], files=[])); continue
        o = opts.get(str(sh['index'])) or opts.get(sh['index']) or {}
        out.append(run_sheet(sh, info, multi, o.get('wood'), o.get('bit'), o.get('thick'), o.get('answers'), o.get('kerf_depth'), o.get('pocket_depth'), o.get('r45_depth')))
    return dict(info=info, multi=multi, sheets=out)

_STATE = {}

def _mid(it):
    p = np.asarray(it['pts']); return p[len(p) // 2]

def _parts(sh):
    """part edges of a sheet: closed BODY loops at even depth (0 = outer edge, 2 = a part inside another part's cut-out ...)"""
    if '_parts' in sh: return sh['_parts']
    from shapely.geometry import Polygon
    L = []
    for it in sh['items']:
        if it['kind'] == 'BODY' and it['closed'] and len(it['pts']) >= 3:
            pg = Polygon(it['pts']).buffer(0)
            if pg.area > 0: L.append((it['_i'], pg))
    dep = {i: sum(1 for j, q in L if j != i and q.area > pg.area and q.contains(pg.representative_point())) for i, pg in L}
    sh['_parts'] = [(i, pg) for i, pg in L if dep[i] % 2 == 0]
    return sh['_parts']

def _owner(sh, it):
    """the part edge an item belongs to: itself if it is one, else the smallest part edge around it"""
    from shapely.geometry import Point
    P = _parts(sh)
    if any(i == it['_i'] for i, _ in P): return it['_i']
    q = Point(_mid(it)); best = None
    for i, pg in P:
        if (pg.contains(q) or pg.exterior.distance(q) < 0.05) and (best is None or pg.area < best[1]): best = (i, pg.area)
    return best[0] if best else None

def _edges_left(sh, skip):
    """deleted part edges whose inside lines were kept: {position text: count}"""
    out = {}
    for i in skip:
        it = sh['items'][i] if 0 <= i < len(sh['items']) else None
        if not it or not any(j == i for j, _ in _parts(sh)): continue
        n = sum(1 for o in sh['items'] if o['_i'] != i and o['_i'] not in skip and _owner(sh, o) == i)
        if n:
            c = np.round(np.asarray(it['pts']).mean(0)); out[f'X{c[0]:g} Y{c[1]:g}'] = n
    return out

def part_ids(index, ids_json):
    """'delete whole part': every line of the parts the given lines belong to (edge, holes, letters, purple…)"""
    sh = _STATE['sheets'][int(index) - 1]
    own = {_owner(sh, sh['items'][int(i)]) for i in json.loads(ids_json) if 0 <= int(i) < len(sh['items'])}
    own.discard(None)
    out = set(int(i) for i in json.loads(ids_json))
    out |= {it['_i'] for it in sh['items'] if _owner(sh, it) in own}
    return json.dumps(sorted(out))

def open_eps(data, fname):
    """step 1 (fast): parse the EPS and list the sheets. JSON for the app."""
    try:
        info = parse_name(fname)
        S = eps.sheets(bytes(data))
        for sh in S:
            for n, it in enumerate(sh.get('items', [])): it['_i'] = n
        _STATE.clear(); _STATE.update(info=info, sheets=S, multi=len(S) > 1)
        out = []
        for sh in S:
            w = (None if len(S) > 1 else info['wood']) or sh['wood']
            t = WOODS.get(w, sh['thick']) if w else None
            out.append(dict(index=sh['index'], W=sh['W'], H=sh['H'], nframes=sh['nframes'], empty=sh.get('empty', False),
                            wood=w, thick=t, bit=bit_for(t) if t else None, body=sh['body_rgb'], kinds=sh['kinds'],
                            notes=sh['notes'], ask=sh.get('ask', []),
                            pv=(dict(W=sh['W'], H=sh['H'], frames=sh.get('frames'), tps=[],
                                     draw=[dict(i=it['_i'], k=it['kind'], c=1 if it['closed'] else 0, r=it.get('rgb'), p=np.round(_thin(it['pts']), 2).ravel().tolist())
                                           for it in sh['items']]) if sh.get('ask') else None)))
        return json.dumps(dict(ok=True, info=info, multi=len(S) > 1, sheets=out), ensure_ascii=False)
    except ValueError as e:
        return json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False)

def make(index, opts_json='{}'):
    """step 2 (slow): toolpaths + check for one sheet of the opened EPS"""
    try:
        o = json.loads(opts_json or '{}')
        sh = _STATE['sheets'][int(index) - 1]
        r = run_sheet(sh, _STATE['info'], _STATE['multi'], o.get('wood'), o.get('bit'), o.get('thick'), o.get('answers'), o.get('kerf_depth'), o.get('pocket_depth'), o.get('r45_depth'), o.get('skip'))
        return json.dumps(dict(ok=True, **r), ensure_ascii=False, separators=(',', ':'))
    except ValueError as e:
        return json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False)

def run_json(data, fname, opts_json='{}'):
    try:
        return json.dumps(dict(ok=True, **run(data, fname, json.loads(opts_json or '{}'))), ensure_ascii=False, separators=(',', ':'))
    except ValueError as e:
        return json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False)
