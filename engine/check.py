"""Independent check of a generated .tap against the drawing read from the EPS.
Does NOT import cam.py: it re-derives loops/levels itself and reads the G-code text back.
Messages are Thai (shown in the PPP.CNC app)."""
import re, math, collections, numpy as np
import shapely, shapely.ops
from shapely.geometry import LineString, Polygon, Point, MultiLineString
from shapely.strtree import STRtree

HEAD = ['T1M6', 'G17', 'G0Z20.000', 'G0X0.000Y0.000S18000M3']
FOOT = ['G0Z6.000', 'G0Z20.000', 'G0X0.000Y0.000', 'M30']
TOK = re.compile(r'^(G[01])?(X-?\d+\.\d{3})?(Y-?\d+\.\d{3})?(Z-?\d+\.\d{3})?(F\d+\.\d)?$')
SAFE = 6.0

def read_tap(text_or_bytes):
    raw = text_or_bytes if isinstance(text_or_bytes, bytes) else text_or_bytes.encode('ascii')
    errs = []
    if b'\r\n' not in raw or raw.replace(b'\r\n', b'').count(b'\n'): errs.append('บรรทัดไม่ได้จบด้วย CRLF')
    if not raw.endswith(b'M30\r\n'): errs.append('ไฟล์ไม่ได้จบด้วย M30')
    lines = raw.decode('ascii').split('\r\n')[:-1]
    if lines[:4] != HEAD: errs.append(f'หัวไฟล์ไม่ตรงแบบ Cut2D: {lines[:4]}')
    if lines[-4:] != FOOT: errs.append(f'ท้ายไฟล์ไม่ตรงแบบ Cut2D: {lines[-4:]}')
    x, y, z, f, g = 0.0, 0.0, 20.0, None, 0
    mv = []
    for k, ln in enumerate(lines[4:-1], 5):
        m = TOK.match(ln)
        if not m or ln == '':
            errs.append(f'บรรทัด {k}: รูปแบบผิด "{ln}"'); continue
        if m.group(1): g = int(m.group(1)[1])
        if m.group(5): f = float(m.group(5)[1:])
        nx = float(m.group(2)[1:]) if m.group(2) else x
        ny = float(m.group(3)[1:]) if m.group(3) else y
        nz = float(m.group(4)[1:]) if m.group(4) else z
        if (nx, ny, nz) == (x, y, z): errs.append(f'บรรทัด {k}: คำสั่งไม่ขยับ')
        mv.append((g, x, y, z, nx, ny, nz, f, k)); x, y, z = nx, ny, nz
    return lines, mv, errs

def contours(mv):
    C = []; cur = None
    for m in mv:
        if m[0] == 1:
            if cur is None: cur = []
            cur.append(m)
        elif cur:
            C.append(cur); cur = None
    if cur: C.append(cur)
    return C

def _circle(pts):
    """independent circle test: bbox square, every point within 1 % of the bbox radius"""
    w = np.ptp(pts, axis=0)
    if w.min() <= 0: return None
    c = pts.min(0) + w / 2; R = w.mean() / 2; dev = np.abs(np.hypot(*(pts - c).T) - R).max()
    if w.max() - w.min() <= 0.01 * w.max() and dev < max(0.002, 0.01 * R): return (c, R)
    if R <= 2.0 and w.max() - w.min() <= 0.06 * w.max() and dev < 0.08 * R: return (c, R)   # small loosely drawn hole
    return None

def check(items, tap, W, H, thick, job, tool_dia, pass_depth, tab_thick=4.0, pocket_depth=1.3, kerf_depth=None, r45_depth=None):
    res = dict(errors=[], notes=[])
    E_ = res['errors'].append; N_ = res['notes'].append
    lines, mv, errs = read_tap(tap)
    for e in errs[:20]: E_(e)
    cut = round(thick + 0.4, 3); r = tool_dia / 2
    tab_z = round(-cut + tab_thick, 3)
    by = collections.defaultdict(list)
    for it in items: by[it['kind']].append(it)
    purple = [LineString(it['pts']) for it in by['PURPLE']]
    purpleM = MultiLineString(purple) if purple else None
    yellow = [LineString(it['pts']) for it in by['INTABS'] if it['closed']]
    yellowM = MultiLineString(yellow) if yellow else None
    pflag = [it.get('tabs') is not False for it in by['PURPLE']]
    yflag = [it.get('tabs') is not False for it in by['INTABS'] if it['closed']]
    tabbed = [LineString(it['pts']) for it in by['BODY'] if it['closed'] and it.get('tabs')]
    tabbedM = MultiLineString(tabbed) if tabbed else None
    kd0 = round(thick - 2.0, 3) if kerf_depth is None else round(float(kerf_depth), 3)
    kdeps = {round(it['kd'], 3) if it.get('kd') is not None else kd0 for it in by['KERF']}
    # pocket groups by depth: blue lines use the sheet depth, other colours chosen as pocket carry their own 'pd'
    pgroups = collections.defaultdict(list)
    for it in by['POCKET']:
        if it['closed']: pgroups[round(it['pd'], 3) if it.get('pd') is not None else round(pocket_depth, 3)].append(it)
    PG = []
    for d, its in sorted(pgroups.items()):
        if d > thick - 1 + 1e-6: E_(f'pocket ลึก {d} เกินความหนาไม้ − 1 ({thick - 1:g})')
        npk = max(1, math.ceil(d / pass_depth - 1e-9))
        bl = [Polygon(it['pts']).buffer(0) for it in its]
        reg = bl[0]
        for b in bl[1:]: reg = reg.symmetric_difference(b)      # even-odd region
        PG.append(dict(d=d, zs={round(-d * (k + 1) / npk, 3) for k in range(npk)}, reg=reg, paths=[]))
    kzs = set()
    for d in kdeps:
        nk = max(1, math.ceil(d / pass_depth - 1e-9)); kzs |= {round(-d * (k + 1) / nk, 3) for k in range(nk)}
    for d in kdeps:
        if d > thick - 1 + 1e-6: E_(f'ร่องลึก {d} เกินความหนาไม้ − 1 ({thick - 1:g})')
    # ---- motion safety
    out_of_sheet = 0
    for (g, x, y, z, nx, ny, nz, f, k) in mv:
        if g == 0 and (nx, ny) != (x, y) and (nz < SAFE - 1e-9 or z < SAFE - 1e-9):
            E_(f'บรรทัด {k}: วิ่งเร็ว (G0) ต่ำกว่าระยะปลอดภัย')
        if g == 0 and nz < SAFE - 1e-9: E_(f'บรรทัด {k}: G0 ลงต่ำกว่า Z{SAFE}')
        if g == 1 and (nx, ny) != (x, y) and nz > 0: E_(f'บรรทัด {k}: เดินตัดเหนือผิวไม้ (Z{nz})')
        if g == 1 and (nx, ny) != (x, y) and f != 1800.0: E_(f'บรรทัด {k}: ความเร็วตัด {f} ไม่ใช่ 1800')
        if g == 1 and (nx, ny) == (x, y) and nz < z and f != 200.0: E_(f'บรรทัด {k}: ความเร็วลงดอก {f} ไม่ใช่ 200')
        if g == 1 and (nx, ny) == (x, y) and nz > z:
            pt = Point(nx, ny)
            ok = abs(nz - tab_z) < 1e-6 and ((purpleM is not None and purpleM.distance(pt) < 0.01) or
                                              (yellowM is not None and abs(yellowM.distance(pt) - r) < 0.02) or
                                              (tabbedM is not None and abs(tabbedM.distance(pt) - r) < 0.02))
            if not ok: E_(f'บรรทัด {k}: ยกดอกขึ้นด้วย G1 ที่ไม่ใช่ tab')
        if not (-0.001 <= nx <= W + 0.001 and -0.001 <= ny <= H + 0.001): out_of_sheet += 1
        if nz < -cut - 1e-9: E_(f'บรรทัด {k}: ลึกเกิน {cut}: {nz}')
    if out_of_sheet: E_(f'ทางเดินดอก {out_of_sheet} จุดออกนอกแผ่นไม้ (ชิ้นงานชิดหรือเกินขอบกรอบ) — เลื่อนชิ้นงานให้ห่างกรอบก่อน')
    C = contours(mv)
    res['n_contours'] = len(C)
    if job == 'R45':
        ref = [LineString(it['pts']) for it in by['R45']]
        if not ref: E_('ไฟล์ R45 แต่ในแบบไม่มีเส้น R45'); return res
        refL = MultiLineString(ref)
        d45 = round(thick - 1.2, 3) if r45_depth is None else round(float(r45_depth), 3); n45 = max(1, math.ceil(d45 / pass_depth - 1e-9))
        lv45 = [round(-d45 * (k + 1) / n45, 3) for k in range(n45)]
        seen = set()
        for c in C:
            P = np.array([[m[4], m[5]] for m in c])
            d = float(np.max(shapely.distance(shapely.points(P), refL)))
            if d > 0.01: E_(f'ทางเดิน R45 ห่างจากเส้น R45 {d:.3f} มม.')
            for z in {round(m[6], 3) for m in c}:
                if z not in lv45: E_(f'ความลึก R45 {z} ไม่ตรงกับรอบที่ควรเป็น {lv45} (ลึก {d45} แบ่ง {n45} รอบ)'); break
                seen.add(z)
        if seen and sorted(seen, reverse=True) != lv45: E_(f'R45 ลงไม่ครบทุกรอบ: {sorted(seen, reverse=True)} ≠ {lv45}')
        allseg = MultiLineString([LineString([[m[1], m[2]], [m[4], m[5]]]) for c in C for m in c if (m[1], m[2]) != (m[4], m[5]) and abs(m[6] - lv45[-1]) < 1e-6])
        gap = max(allseg.distance(Point(q)) for s in ref for q in np.array(s.coords)[::max(1, len(s.coords) // 30)])
        if gap > 0.01: E_(f'เส้น R45 ตัดไม่ครบที่ความลึกสุด (ขาด {gap:.3f} มม.)')
        if d45 > thick - 1 + 1e-6: E_(f'R45 ลึก {d45} เกินความหนาไม้ − 1 ({thick - 1:g})')
        res['kinds'] = {'R45': len(C)}
        return res
    # ---- source loops (independent of the generator)
    body = by['BODY']
    if any(not it['closed'] for it in body): E_(f'มีเส้นชิ้นงานไม่ปิด {sum(1 for it in body if not it["closed"])} เส้น (ไม่ถูกตัด)')
    loops = [it['pts'] for it in body if it['closed']]
    body_tabs = [bool(it.get('tabs')) for it in body if it['closed']]
    circ = [_circle(p) for p in loops]
    polys = [Polygon(p).buffer(0) for p in loops]
    areas = [pg.area for pg in polys]
    level = []
    for i, p in enumerate(loops):
        q = Point(p[len(p) // 3])
        level.append(sum(1 for j, pg in enumerate(polys) if j != i and areas[j] > areas[i] and pg.contains(q)))
    lstr = [LineString(p) for p in loops]
    tree = STRtree(lstr)
    lab = [LineString(it['pts']) for it in by['LABEL'] if np.sum(np.linalg.norm(np.diff(it['pts'], axis=0), axis=1)) >= 0.05]
    kerf = [LineString(it['pts']) for it in by['KERF']]
    labM = MultiLineString(lab) if lab else None; kerfM = MultiLineString(kerf) if kerf else None
    npass = max(1, math.ceil(cut / pass_depth - 1e-9))
    levels_expected = [round(-cut * (k + 1) / npass, 3) for k in range(npass)]
    done = {}; kinds = collections.Counter(); purple_cuts = []; purple_ci = set(); intabs_cuts = []; tabbed_ci = []
    for ci, c in enumerate(C):
        zmin = min(m[6] for m in c)
        allp = np.array([[c[0][1], c[0][2]]] + [[m[4], m[5]] for m in c])
        if np.allclose(allp, allp[0]):                       # drill
            kinds['drill'] += 1
            hit = [i for i, cc in enumerate(circ) if cc is not None and np.linalg.norm(cc[0] - allp[0]) < 0.01 and
                   ((abs(cc[1] - 1.5) < 0.1 and abs(tool_dia - 3.0) < 1e-6) or cc[1] <= 1.26)]
            if not hit: E_(f'เจาะที่ {allp[0]} ไม่ตรงศูนย์รูไกด์ Ø3 หรือรู Ø ≤ 2.5')
            if abs(zmin + cut) > 1e-6: E_(f'ความลึกเจาะ {zmin}')
            for i in hit: done[i] = ci
            continue
        if abs(zmin + 0.3) < 1e-6:
            if labM is None: E_('มีร่อง 0.3 แต่ไม่มีเส้นตัวอักษร'); continue
            d = float(np.max(shapely.distance(shapely.points(allp), labM)))
            if d > 0.01: E_(f'ร่องตัวอักษรเลื่อนจากเส้น {d:.3f} มม.')
            kinds['label'] += 1; continue
        if kerfM is not None and any(abs(zmin - z) < 1e-6 for z in kzs) and \
                float(np.max(shapely.distance(shapely.points(allp), kerfM))) <= 0.01:
            kinds['kerf'] += 1; continue
        gs = [g for g in PG if any(abs(zmin - z) < 1e-6 for z in g['zs'])]
        if gs:
            P_ = shapely.points(allp)
            g = max(gs, key=lambda g: int(np.sum(shapely.contains(g['reg'].buffer(1e-3), P_))))
            ds = shapely.distance(P_, g['reg'].boundary)
            ins = shapely.contains(g['reg'].buffer(1e-3), P_)
            if not ins.all(): E_('pocket ออกนอกเส้นที่สั่งทำ pocket')
            if ds.min() < r - 0.01: E_(f'pocket กินเกินเส้น (ห่าง {ds.min():.3f} < รัศมีดอก {r})')
            g['paths'].append(allp); kinds['pocket'] += 1; continue
        if yellowM is not None and abs(zmin + cut) < 1e-6:
            dy = shapely.distance(shapely.points(allp), yellowM)
            if float(np.max(np.abs(dy - r))) < 0.01:
                intabs_cuts.append(c); tabbed_ci.append((ci, allp)); kinds['inside_tabs'] += 1; continue
        if purpleM is not None and zmin < -0.3 - 1e-6:
            dpur = shapely.distance(shapely.points(allp), purpleM)
            if float(dpur.max()) < 0.01:
                purple_cuts.append(c); purple_ci.add(ci); tabbed_ci.append((ci, allp)); kinds['purple'] += 1; continue
        if abs(zmin + cut) > 1e-6:
            E_(f'ทางเดินที่ {ci} ลึก {zmin} ไม่ตรงกับคำสั่งใด'); continue
        has_tab = any((m[1], m[2]) == (m[4], m[5]) and m[6] > m[3] and abs(m[6] - tab_z) < 1e-6 for m in c)
        zl = sorted({round(m[6], 3) for m in c} - ({tab_z} if has_tab and tab_z not in levels_expected else set()), reverse=True)
        if zl != levels_expected: E_(f'ทางเดินที่ {ci}: ความลึกแต่ละรอบ {zl} ≠ {levels_expected}')
        P = np.array([[c[0][1], c[0][2]]] + [[m[4], m[5]] for m in c if m[6] == zmin])
        mid = Point(P[len(P) // 2])
        cand = tree.query(mid.buffer(r + 0.05))
        cand = [j for j in cand if not (circ[j] is not None and circ[j][1] <= 1.26)]   # drilled holes are not followed
        best = min(cand, key=lambda j: lstr[j].distance(mid)) if len(cand) else None
        if best is None: E_(f'ทางเดินที่ {ci} ไม่ตรงกับเส้นชิ้นงานใด'); continue
        ds = shapely.distance(shapely.points(allp), lstr[best])
        if ds.max() > r + 0.01 or ds.min() < r - 0.01:
            E_(f'ทางเดินที่ {ci}: ห่างเส้น {ds.min():.3f}..{ds.max():.3f} มม. (ควร = {r})')
        cl = LineString(allp)
        for j in tree.query(cl, predicate='dwithin', distance=r):   # no line buffer: GEOS in Pyodide can crash on it
            if circ[j] is not None and circ[j][1] <= 1.26: continue      # small holes are drilled through anyway
            dj = cl.distance(lstr[j])
            if dj < r - 0.01:
                q = shapely.ops.nearest_points(cl, lstr[j])[1]
                E_(f'ดอกกินเส้นในแบบที่ X{q.x:.1f} Y{q.y:.1f} (ทางเดินห่างเส้น {dj:.2f} มม. ควร ≥ {r})')
        inside = polys[best].contains(Point(P[0]))
        want_inside = level[best] % 2 == 1 or (circ[best] is not None and circ[best][1] < 1.6)
        if inside != want_inside: E_(f'ทางเดินที่ {ci}: ตัดผิดฝั่ง (ชั้น {level[best]})')
        a = 0.5 * np.sum(P[:-1, 0] * P[1:, 1] - P[1:, 0] * P[:-1, 1])
        if (want_inside and a < 0) or (not want_inside and a > 0): E_(f'ทางเดินที่ {ci}: ทิศไม่ใช่ climb (นอกตามเข็ม/ในทวนเข็ม)')
        if np.linalg.norm(P[0] - P[-1]) > 0.002 and not has_tab: E_(f'ทางเดินที่ {ci} ไม่ปิด')
        if has_tab and not body_tabs[best]: E_(f'ทางเดินที่ {ci}: มี tab แต่ไม่ได้สั่งใส่ tab')
        kinds['inside' if want_inside else 'outside'] += 1
        done[best] = max(done.get(best, -1), ci)
    # ---- coverage
    for i in range(len(loops)):
        if i in done: continue
        if (level[i] % 2 == 1 or (circ[i] is not None and circ[i][1] < 1.6)) and polys[i].buffer(-r).is_empty:
            pass   # the generator already reports holes smaller than the tool
        else:
            E_(f'เส้นชิ้นงานไม่ถูกตัด: {np.round(loops[i][0], 1)} (ชั้น {level[i]})')
    for s, pf in zip(purple, pflag):
        mid = Point(s.interpolate(0.5, normalized=True))
        hit = [c for c in purple_cuts if MultiLineString([LineString([[m[1], m[2]], [m[4], m[5]]]) for m in c if (m[1], m[2]) != (m[4], m[5])] or [LineString([[0, -1e6], [0, -1e6 + 1]])]).distance(mid) < 0.01]
        if not hit: E_(f'เส้นม่วงไม่ถูกตัด: {np.round(s.coords[0], 1)}'); continue
        zl = sorted({round(m[6], 3) for c in hit for m in c if abs(m[6] - tab_z) > 1e-6}, reverse=True)
        if zl != levels_expected: E_(f'เส้นม่วง: ความลึกแต่ละรอบ {zl} ≠ {levels_expected}')
        short = s.length < 4 * (5.0 + tool_dia)          # too short for tabs: the generator warns instead
        for zp in (levels_expected if pf and not short else []):
            if zp >= tab_z - 1e-9: continue
            ntab = 0
            for c in hit:
                zs = [m[6] for m in c]
                if min(zs) != zp and not any(abs(m[6] - zp) < 1e-9 for m in c): continue
                ntab += sum(1 for k, m in enumerate(c) if (m[1], m[2]) == (m[4], m[5]) and m[6] > m[3] and abs(m[6] - tab_z) < 1e-6 and abs(m[3] - zp) < 1e-9)
            if ntab < 2: E_(f'เส้นม่วงที่ {np.round(s.coords[0], 1)} มี tab {ntab} จุดในรอบ Z{zp} (ต้อง ≥ 2)')
    for s_, yf in zip(yellow, yflag):
        pg = Polygon(s_.coords).buffer(0)
        hit = [c for c in intabs_cuts if pg.contains(Point(c[len(c) // 2][4], c[len(c) // 2][5])) and
               abs(s_.distance(Point(c[len(c) // 2][4], c[len(c) // 2][5])) - r) < 0.02]
        if not hit:
            if pg.buffer(-r).is_empty: N_('ช่องเส้นเหลืองเล็กกว่าดอก ไม่ได้ตัด')
            else: E_(f'เส้นเหลือง (ตัดใน + tab) ไม่ถูกตัด: {np.round(s_.coords[0], 1)}')
            continue
        c = hit[0]
        zl = sorted({round(m[6], 3) for m in c if abs(m[6] - tab_z) > 1e-6}, reverse=True)
        if zl != levels_expected: E_(f'เส้นเหลือง: ความลึกแต่ละรอบ {zl} ≠ {levels_expected}')
        P = np.array([[m[4], m[5]] for m in c if abs(m[6] - min(zl)) < 1e-9])
        if 0.5 * np.sum(P[:-1, 0] * P[1:, 1] - P[1:, 0] * P[:-1, 1]) < 0: E_('เส้นเหลือง: ทิศไม่ใช่ climb (ตัดในต้องทวนเข็ม)')
        for zp in (levels_expected if yf else []):
            if zp >= tab_z - 1e-9: continue
            nt = sum(1 for m in c if (m[1], m[2]) == (m[4], m[5]) and m[6] > m[3] and abs(m[6] - tab_z) < 1e-6 and abs(m[3] - zp) < 1e-9)
            if nt < 2: E_(f'เส้นเหลืองที่ {np.round(s_.coords[0], 1)} มี tab {nt} จุดในรอบ Z{zp} (ต้อง ≥ 2)')
    for g in PG:
        blue_reg, pocket_paths = g['reg'], g['paths']
        if not pocket_paths: E_(f'มีเส้น pocket (ลึก {g["d"]:g}) แต่ไม่มีทางเดิน pocket')
        else:
            # coverage on a grid (no buffer/union of tool paths: GEOS in Pyodide can crash with TopologyException)
            segs = [np.stack([p[:-1], p[1:]], 1) for p in pocket_paths if len(p) > 1]
            segs = np.concatenate(segs) if segs else np.zeros((0, 2, 2))
            segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 1e-9]
            bx0, by0, bx1, by1 = blue_reg.bounds
            h = max(0.25, math.sqrt((bx1 - bx0) * (by1 - by0) / 400000))
            X, Y = np.meshgrid(np.arange(bx0 + h / 2, bx1, h), np.arange(by0 + h / 2, by1, h))
            X = X.ravel(); Y = Y.ravel(); ins = shapely.contains_xy(blue_reg, X, Y)
            left = 0.0
            if ins.any() and len(segs):
                st = STRtree(shapely.linestrings(segs))
                _, dist = st.query_nearest(shapely.points(X[ins], Y[ins]), return_distance=True, all_matches=False)
                left = float(np.sum(dist > r + 1e-3)) * h * h
            elif ins.any(): left = blue_reg.area
            if left > max(0.5, 0.01 * blue_reg.area): E_(f'pocket ยังเหลือเนื้อไม้ {left:.2f} ตร.มม.')
    allcut = [LineString([[m[1], m[2]], [m[4], m[5]]]) for c in C for m in c if (m[1], m[2]) != (m[4], m[5]) and m[6] >= -max([thick - 2] + list(kdeps)) - 1e-6]
    if (lab or kerf) and allcut:
        ct = STRtree(allcut)
        for nm, src in (('ตัวอักษร', lab), ('ร่องดัดโค้ง', kerf)):
            bad = 0
            for s in src:
                for q in np.array(s.coords)[::max(1, len(s.coords) // 10)]:
                    pq = Point(q); j = ct.query(pq.buffer(0.02))
                    if not len(j) or min(allcut[k].distance(pq) for k in j) > 0.01: bad += 1; break
            if bad: E_(f'เส้น{nm} {bad} เส้นไม่ถูกตัด')
    # ---- order: inner before outer, grooves before through cuts
    for i, ci in done.items():
        for j, cj in done.items():
            if i != j and areas[j] > areas[i] and polys[j].contains(Point(loops[i][0])) and ci > cj:
                E_(f'ตัดเส้นนอกก่อนเส้นใน ที่ {np.round(loops[i][0], 1)}')
    # purple / yellow lines must be cut while their part is still held by its edge
    for ci, allp in tabbed_ci:
        q = Point(allp[len(allp) // 2])
        for i, cj in done.items():
            if level[i] % 2 == 0 and cj < ci and polys[i].contains(q):
                E_(f'ตัดกลางเส้น/ช่องเส้นเหลือง ที่ {np.round(allp[0], 1)} หลังชิ้นงานถูกตัดขาดแล้ว'); break
    drills = {ci for ci, c in enumerate(C) if all((m[1], m[2]) == (m[4], m[5]) for m in c)}   # small holes do not free a part
    gh = {ci for i, ci in done.items() if circ[i] is not None and abs(circ[i][1] - 1.5) < 0.1} | drills
    first_full = min([ci for ci, c in enumerate(C) if abs(min(m[6] for m in c) + cut) < 1e-6 and ci not in gh] or [10 ** 9])
    last_groove = max([ci for ci, c in enumerate(C) if min(m[6] for m in c) > -cut + 1e-6 and ci not in purple_ci] or [-1])
    if last_groove > first_full: E_('มีร่อง/pocket ที่ตัดหลังการตัดทะลุ')
    res['kinds'] = dict(kinds); res['loops'] = len(loops)
    return res
