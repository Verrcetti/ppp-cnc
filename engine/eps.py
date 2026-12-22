"""Read a CorelDRAW EPS (one nesting sheet) into stroked paths with colours.
Pure python + numpy (runs in Pyodide).  Units: mm, origin = lower-left of the sheet frame."""
import re, struct, math
import numpy as np
import shapely

PT = 25.4 / 72.0
OPS_PATH = {'m', 'l', 'L', 'c', 'C', '@c', 'n', 'N'}
OPS_PAINT_STROKE = {'S', 's', 'B', 'b'}
OPS_PAINT_FILL = {'F', 'f'}
# tokens we know and ignore inside objects
OPS_IGNORE = {'@rax', '@E', 'def', 'J', 'j', 'setmiterlimit', 'd', 'R', '@G', '@g', 'O', '@w', 'set_outline',
              'set_solid_fill', 'create_rgb_color', 'create_cmyk_color', '@j', '@J', '@rs', '@sv', '@sm', '@gs',
              '@gr', 'Tl', 'scale', '[]', '[', ']', '/$fm', 'u', 'U', 'A'}

def ps_text(data: bytes) -> str:
    if data[:4] == b'\xc5\xd0\xd3\xc6':           # DOS EPS binary header (Corel export with TIFF preview)
        off, ln = struct.unpack('<II', data[4:12])
        data = data[off:off + ln]
    return data.decode('latin1')

def bezier(p0, p1, p2, p3, tol=0.005):
    """adaptive flattening in pt units (tol 0.005 pt = 0.0018 mm). returns list of points after p0."""
    out = []
    stack = [(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1]), 0)]
    while stack:
        ax, ay, bx, by, cx, cy, dx, dy, depth = stack.pop()
        ux, uy = dx - ax, dy - ay; L = math.hypot(ux, uy)
        if L < 1e-12:
            dist = max(math.hypot(bx - ax, by - ay), math.hypot(cx - ax, cy - ay))
        else:
            dist = max(abs((bx - ax) * uy - (by - ay) * ux), abs((cx - ax) * uy - (cy - ay) * ux)) / L
        if dist <= tol or depth > 18:
            out.append(np.array([dx, dy])); continue
        abx, aby = (ax + bx) / 2, (ay + by) / 2; bcx, bcy = (bx + cx) / 2, (by + cy) / 2; cdx, cdy = (cx + dx) / 2, (cy + dy) / 2
        abcx, abcy = (abx + bcx) / 2, (aby + bcy) / 2; bcdx, bcdy = (bcx + cdx) / 2, (bcy + cdy) / 2
        mx, my = (abcx + bcdx) / 2, (abcy + bcdy) / 2
        stack.append((mx, my, bcdx, bcdy, cdx, cdy, dx, dy, depth + 1))     # second half processed after the first
        stack.append((ax, ay, abx, aby, abcx, abcy, mx, my, depth + 1))
    return out

def parse(data: bytes):
    """returns list of objects: dict(rgb=(r,g,b) or None, stroke=bool, fill=bool, subpaths=[dict(pts Nx2 pt, closed, nbez, nseg)])
    and a report of operator counts."""
    ps = ps_text(data)
    i = ps.find('%%EndPageSetup')
    if i < 0:
        raise ValueError('ไม่ใช่ไฟล์ EPS จาก CorelDRAW (ไม่พบ %%EndPageSetup)')
    if 'CorelDRAW' not in ps[:2000] and 'PPP.Mass' not in ps[:2000]:
        raise ValueError('ไฟล์ EPS นี้ไม่ได้ export จาก CorelDRAW')
    body = ps[i:]
    j = body.find('%%PageTrailer')
    if j > 0: body = body[:j]
    body = re.sub(r'%[^\r\n]*', ' ', body)
    toks = re.findall(r'[^\s\[\]]+|\[|\]', body)
    stack = []; objs = []; cur = None; sub = None; pen = None; start = None
    count = {}; unknown = {}
    rgb_out = None; rgb_fill = None
    def num(t):
        try: return float(t)
        except ValueError: return None
    def flush_sub():
        nonlocal sub
        if sub and len(sub['pts']) >= 2:
            cur['subpaths'].append(dict(pts=np.array(sub['pts']), closed=sub['closed'], nbez=sub['nbez'], nseg=sub['nseg'], raw=sub['raw']))
        sub = None
    def new_obj():
        nonlocal cur
        cur = dict(rgb=None, stroke=False, fill=False, subpaths=[], fillrgb=None)
    new_obj()
    for t in toks:
        v = num(t)
        if v is not None:
            stack.append(v); continue
        if t.startswith('%'):
            continue
        count[t] = count.get(t, 0) + 1
        if t == '@rax':
            if cur['subpaths'] and (cur['stroke'] or cur['fill']): objs.append(cur)
            new_obj(); sub = None; stack.clear(); rgb_out = None; continue
        if t == 'create_rgb_color':
            col = tuple(stack[-3:]); stack.clear(); pending = ('rgb', col); continue
        if t == 'create_cmyk_color':
            c, m_, y, k = stack[-4:]; stack.clear()
            pending = ('rgb', ((1 - c) * (1 - k), (1 - m_) * (1 - k), (1 - y) * (1 - k))); continue
        if t == 'setrgbcolor':                     # PPP.Mass output
            cur['rgb'] = tuple(stack[-3:]); stack.clear(); continue
        if t == 'set_outline':
            cur['rgb'] = pending[1]; continue
        if t == 'set_solid_fill':
            cur['fillrgb'] = pending[1]; continue
        if t == 'm':
            flush_sub(); x, y = stack[-2:]; stack.clear()
            pen = np.array([x, y]); start = pen.copy()
            sub = dict(pts=[pen.copy()], closed=False, nbez=0, nseg=0, raw=[('m', x, y)]); continue
        if t in ('l', 'L'):
            x, y = stack[-2:]; stack.clear(); pen = np.array([x, y])
            sub['pts'].append(pen.copy()); sub['nseg'] += 1; sub['raw'].append(('l', x, y)); continue
        if t in ('c', 'C'):
            x1, y1, x2, y2, x3, y3 = stack[-6:]; stack.clear()
            pts = bezier(pen, (x1, y1), (x2, y2), (x3, y3))
            sub['pts'].extend(pts); sub['nbez'] += 1; pen = np.array([x3, y3]); sub['raw'].append(('c', x1, y1, x2, y2, x3, y3)); continue
        if t == '@c':
            if sub is not None:
                if np.linalg.norm(sub['pts'][-1] - start) > 1e-6: sub['pts'].append(start.copy())
                sub['closed'] = True; pen = start.copy(); sub['raw'].append(('z',))
            continue
        if t in OPS_PAINT_STROKE:
            if t in ('s', 'b') and sub is not None:
                if np.linalg.norm(sub['pts'][-1] - start) > 1e-6: sub['pts'].append(start.copy())
                if not sub['closed']: sub['raw'].append(('z',))
                sub['closed'] = True
            flush_sub(); cur['stroke'] = True
            if t in ('B', 'b'): cur['fill'] = True
            stack.clear(); continue
        if t in OPS_PAINT_FILL:
            flush_sub(); cur['fill'] = True; stack.clear(); continue
        if t in ('n', 'N'):
            sub = None; stack.clear(); continue
        if t in OPS_IGNORE or t.startswith('/') or t in ('end', 'showpage', '@EndSysCorelDict', 'PushMappingMode', 'PopMappingMode',
                                                         'setlinewidth', 'setlinejoin', 'setlinecap', 'gsave', 'grestore', 'newpath'):
            stack.clear(); continue
        unknown[t] = unknown.get(t, 0) + 1; stack.clear()
    if cur['subpaths'] and (cur['stroke'] or cur['fill']): objs.append(cur)
    if unknown:
        raise ValueError('EPS มีคำสั่งที่ยังไม่รู้จัก: ' + ', '.join(f'{k}×{v}' for k, v in unknown.items()))
    return objs, count

# ------------------------------------------------------------------ classification by colour
def hexrgb(rgb):
    return '#%02X%02X%02X' % tuple(int(round(v * 255)) for v in rgb)

def near(rgb, ref, tol=0.06):
    return all(abs(a - b) <= tol for a, b in zip(rgb, ref))

LABEL_RGB = (0.396, 0.0, 0.0)
BLUE_RGB = (0.0, 0.0, 1.0)
PURPLE_RGB = (0.6, 0.0, 0.8)
BROWN_RGBS = [(0.6, 0.4, 0.2), (0.5608, 0.4078, 0.2196)]
WOOD = [  # body colour -> (material, thickness)
    ((0.3412, 0.8392, 0.4118), 'MDF6', 6.0),
    ((0.0392, 0.4902, 0.7098), 'MDF4', 4.0),
    ((1.0, 0.1686, 0.1686), 'MDF9', 9.0),
    ((1.0, 0.549, 0.0), 'PLY9', 9.0),
    ((1.0, 0.4, 0.0), 'PLY9', 9.0),
    ((1.0, 0.4118, 0.7059), 'PLY5', 5.0),
    ((1.0, 0.8, 0.0), 'กระดาษอัด 2.5', 2.5),
]

def guess_wood(rgb):
    """wood by hue family (user rules 11/12/2569: any green = MDF6, magenta/pink = PLY5)"""
    r, g, b = rgb
    if g > r + 0.15 and g > b + 0.1: return ('MDF6', 6.0)                    # every green shade
    if r > 0.75 and b > 0.5 and g < 0.6: return ('PLY5', 5.0)                # magenta #FF00FF / pink
    if r > 0.75 and g < 0.35 and b < 0.35: return ('MDF9', 9.0)              # red
    if r > 0.85 and 0.3 <= g <= 0.75 and b < 0.25: return ('PLY9', 9.0)      # orange
    if r > 0.75 and g > 0.75 and b < 0.35: return ('กระดาษอัด2.5', 2.5)       # yellow (only when it is the sheet colour)
    if b > r + 0.2 and b >= g: return ('MDF4', 4.0)                           # blue-ish body (not pure blue = pocket)
    if 0.3 < r < 0.6 and 0.12 < g < 0.35 and abs(g - b) < 0.08 and r > g + 0.1: return ('กระดาษอัด2.5', 2.5)  # #663333
    return (None, None)

def is_red(rgb): return rgb is not None and rgb[0] > 0.75 and rgb[1] < 0.35 and rgb[2] < 0.35
def is_yellow(rgb): return rgb is not None and rgb[0] > 0.75 and rgb[1] > 0.75 and rgb[2] < 0.35

def circle_of(pts):
    """closed path that is a circle (Corel: 4 beziers, sometimes a loose approximation) -> (cx, cy, r) else None"""
    lo, hi = pts.min(0), pts.max(0); c = (lo + hi) / 2
    sq = abs((hi - lo)[0] - (hi - lo)[1]) <= 0.01 * max(hi - lo)
    d = np.linalg.norm(pts - c, axis=1); r = float((hi - lo).mean() / 2)
    if sq and r > 0 and np.max(np.abs(d - r)) < max(0.002, 0.01 * r):
        return (float(c[0]), float(c[1]), r)
    # small round holes drawn loosely (polygon / slightly oval / rounded off in another program): still a hole of
    # that size, so a Ø3 one stays a guide hole (user report 18/12/2569: Ø3 holes were treated as cut-outs)
    if 0 < r <= 2.0 and abs((hi - lo)[0] - (hi - lo)[1]) <= 0.06 * max(hi - lo) and np.max(np.abs(d - r)) < 0.08 * r:
        q = pts if np.allclose(pts[0], pts[-1]) else np.vstack([pts, pts[:1]])
        a = abs(float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))) / 2
        if 0.85 <= a / (np.pi * r * r) <= 1.05:
            return (float(c[0]), float(c[1]), r)
    return None

def _is_black(rgb): return rgb is not None and max(rgb) < 0.15

def _special(rgb):
    """colours that are never the sheet's part colour"""
    return rgb is None or near(rgb, LABEL_RGB) or near(rgb, BLUE_RGB) or near(rgb, PURPLE_RGB) or \
        any(near(rgb, b) for b in BROWN_RGBS) or _is_black(rgb)

def sheets(data: bytes):
    """All sheets in one EPS. A sheet = a black rectangle frame, or several frames that touch (scrap boards
    stacked into one job). Returns list of dict(items, W, H, x0, y0, body_rgb, wood, thick, notes, kinds), left->right."""
    objs, count = parse(data)
    subs = [(o['rgb'], s['closed'], s['pts'], s['raw']) for o in objs if o['stroke'] for s in o['subpaths']]
    fills = [(o['fillrgb'], s['pts'], s['raw']) for o in objs if o['fill'] and not o['stroke'] for s in o['subpaths']]
    if not subs:
        raise ValueError('ไม่พบเส้นในไฟล์ EPS')
    frames = []
    for k, (rgb, closed, p, _r) in enumerate(subs):
        if not (_is_black(rgb) and closed): continue
        lo, hi = p.min(0), p.max(0); w, h = (hi - lo) * PT
        if w < 150 or h < 150: continue
        # axis-aligned rectangle: every vertex on the bbox corners
        q = np.round(p, 2); corners = {(round(lo[0], 2), round(lo[1], 2)), (round(hi[0], 2), round(lo[1], 2)),
                                       (round(hi[0], 2), round(hi[1], 2)), (round(lo[0], 2), round(hi[1], 2))}
        if all(tuple(v) in corners for v in q) and len({tuple(v) for v in q}) == 4:
            frames.append(dict(k=k, lo=lo, hi=hi))
    if not frames:
        raise ValueError('ไม่พบกรอบแผ่น (สี่เหลี่ยมเส้นสีดำ) ในไฟล์ EPS')
    # cluster frames that touch
    tol = 1.0 / PT
    grp = list(range(len(frames)))
    def find(i):
        while grp[i] != i: i = grp[i]
        return i
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            a, b = frames[i], frames[j]
            if a['lo'][0] - tol <= b['hi'][0] and b['lo'][0] - tol <= a['hi'][0] and a['lo'][1] - tol <= b['hi'][1] and b['lo'][1] - tol <= a['hi'][1]:
                grp[find(i)] = find(j)
    clusters = {}
    for i, f in enumerate(frames): clusters.setdefault(find(i), []).append(f)
    frame_ids = {f['k'] for f in frames}
    out = []
    for fl in clusters.values():
        lo = np.min([f['lo'] for f in fl], 0); hi = np.max([f['hi'] for f in fl], 0)
        out.append(dict(lo=lo, hi=hi, frames=fl, subs=[]))
    out.sort(key=lambda c: (round(c['lo'][0] * PT / 50), -c['hi'][1]))
    stray = 0
    m = 3.0 / PT
    for k, (rgb, closed, p, raw) in enumerate(subs):
        if k in frame_ids: continue
        plo, phi = p.min(0), p.max(0)
        home = [c for c in out if plo[0] >= c['lo'][0] - m and phi[0] <= c['hi'][0] + m and plo[1] >= c['lo'][1] - m and phi[1] <= c['hi'][1] + m]
        if home: home[0]['subs'].append((rgb, closed, p, raw))
        else: stray += 1
    res = []
    for n, c in enumerate(out, 1):
        sh = _sheet(c['subs'], c['lo'], c['hi'])
        sh['index'] = n; sh['nframes'] = len(c['frames'])
        sh['frames'] = [((f['lo'] - c['lo']) * PT).round(3).tolist() + ((f['hi'] - c['lo']) * PT).round(3).tolist() for f in c['frames']]
        res.append(sh)
    if stray:
        res[0]['notes'].append(f'มีเส้นอยู่นอกกรอบแผ่น {stray} เส้น (ไม่นำมาตัด)')
    return res

def _sheet(subs, lo, hi):
    notes = []
    fx0, fy0 = lo; W, H = (hi - lo) * PT
    cnt = {}
    for rgb, closed, p, raw in subs:
        if closed and not _special(rgb):
            k = tuple(round(v, 3) for v in rgb); cnt[k] = cnt.get(k, 0) + 1
    if not cnt:
        return dict(items=[], W=round(W, 3), H=round(H, 3), body_rgb=None, wood=None, thick=None,
                    notes=['แผ่นนี้ไม่มีเส้นชิ้นงาน'], kinds={}, empty=True)
    # part colour = most closed loops; red counts (MDF9 parts are red) and yellow only if nothing else
    # (yellow inside a part = inside cut with tabs)
    pick = {k: v for k, v in cnt.items() if not is_yellow(k)} or cnt
    body = max(pick, key=pick.get)
    wood, thick = guess_wood(body)
    items = []; kinds = {}
    red_body = is_red(body)
    other_closed = {}; other_open = {}
    for rgb, closed, p, raw in subs:
        if rgb is not None and near(rgb, body, 0.01): kind = 'BODY'
        elif rgb is not None and near(rgb, LABEL_RGB): kind = 'LABEL'
        elif rgb is not None and near(rgb, BLUE_RGB): kind = 'POCKET'
        elif rgb is not None and near(rgb, PURPLE_RGB): kind = 'PURPLE'
        elif rgb is not None and any(near(rgb, b) for b in BROWN_RGBS): kind = 'KERF'
        elif _is_black(rgb): kind = 'R45' if red_body else 'BLACK'      # red (MDF9) parts carry a black chamfer line
        elif is_red(rgb) and not red_body: kind = 'R45'                 # chamfer line on every other sheet
        elif is_yellow(rgb) and closed and not is_yellow(body): kind = 'INTABS'   # inside cut with tabs
        elif closed:
            kind = 'BODY'                      # closed loop in another colour = still a part / hole of this sheet
            k = hexrgb(rgb); other_closed[k] = other_closed.get(k, 0) + 1
        else:
            kind = 'OTHER'
            if rgb is not None: k = hexrgb(rgb); other_open[k] = other_open.get(k, 0) + 1
        mm = (p - [fx0, fy0]) * PT
        it = dict(kind=kind, pts=mm, closed=bool(closed), circle=None, rgb=hexrgb(rgb) if rgb else None,
                  raw=[(q[0],) + tuple((v - (fx0 if i % 2 == 0 else fy0)) * PT for i, v in enumerate(q[1:])) for q in raw])
        if closed and kind == 'BODY':
            c = circle_of(mm)
            if c: it['circle'] = c
        items.append(it); kinds[kind] = kinds.get(kind, 0) + 1
    # a part line that crosses itself (e.g. a corner traced twice plus a short closing chord after a sloppy Join Curves —
    # looks fine in CorelDRAW): cut along its outer outline, the shape CorelDRAW fills (user report 22/12/2569, S0326K)
    from shapely.geometry import Polygon as _Pg
    from shapely.validation import make_valid as _mv
    fixed = []
    for it in items:
        if it['kind'] != 'BODY' or not it['closed'] or len(it['pts']) < 4: continue
        pg = _Pg(it['pts'])
        if pg.is_valid: continue
        g = shapely.union_all([q for q in getattr(_mv(pg), 'geoms', [_mv(pg)]) if q.geom_type == 'Polygon'] or [pg.buffer(0)])
        if g.geom_type == 'MultiPolygon': g = max(g.geoms, key=lambda q: q.area)
        if g.geom_type != 'Polygon' or g.area <= 0 or abs(g.area - abs(pg.buffer(0).area)) > 0.1 * g.area: continue
        q = np.asarray(g.exterior.coords)[:-1]
        it['pts'] = q; c = q.mean(0); fixed.append(f'X{c[0]:.0f} Y{c[1]:.0f}')
    if fixed:
        notes.append(f'เส้นชิ้นงานไขว้ตัวเอง {len(fixed)} เส้น (เช่น มุมโค้งลากซ้ำแล้วมีเส้นปิดลัดมุม) — ตัดตามขอบนอกของเส้นแทน ควรแก้แบบใน CorelDRAW: ' + ', '.join(fixed[:6]) + (' …' if len(fixed) > 6 else ''))
    # open part lines lying exactly on a closed part line are leftover duplicates (e.g. an arc left behind after
    # Join Curves): invisible in CorelDRAW, nothing to cut — drop them (user report 22/12/2569, S0326K)
    openb = [it for it in items if it['kind'] == 'BODY' and not it['closed']]
    if openb:
        from shapely.geometry import LineString
        from shapely.strtree import STRtree
        rings = [LineString(np.vstack([it['pts'], it['pts'][:1]])) for it in items if it['kind'] == 'BODY' and it['closed'] and len(it['pts']) >= 3]
        if rings:
            tree = STRtree(rings); dup = []
            for it in openb:
                q = shapely.points(np.asarray(it['pts']))
                for j in tree.query(LineString(it['pts']) if len(it['pts']) > 1 else q[0], predicate='dwithin', distance=0.02):
                    if float(np.max(shapely.distance(q, rings[j]))) <= 0.02: dup.append(it); break
            if dup:
                ids = {id(it) for it in dup}
                items[:] = [it for it in items if id(it) not in ids]
                kinds['BODY'] -= len(dup)
                notes.append(f'มีเส้นชิ้นงานซ้ำทับเส้นเดิม {len(dup)} เส้น (เส้นเปิดที่วางทับเส้นปิด) — ไม่นำมาตัด')
    ask = []
    if other_closed:
        def wn(k):
            w = guess_wood(tuple(int(k[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0]
            return w.replace("กระดาษอัด2.5", "กระดาษอัด 2.5") if w else None
        bw = (wood or '').replace("กระดาษอัด2.5", "กระดาษอัด 2.5")
        for k, v in other_closed.items():
            mine = [it for it in items if it['kind'] == 'BODY' and it['rgb'] == k]
            holes = [it for it in mine if it['circle'] and it['circle'][2] <= 1.6]
            parts = len(mine) - len(holes)
            w = wn(k)
            if parts == 0 or (w is not None and w == bw):
                notes.append(f'เส้นปิดสี {k}' + (f' ({w})' if w else '') + f' {v} เส้น ไม้ชนิดเดียวกับแผ่น — ตัดรวมกับแผ่นนี้')
                continue
            ask.append(dict(id='color:' + k, color=k,
                            text=f'พบเส้นปิดสี {k}' + (f' ({w})' if w else '') + f' {parts} ชิ้น' +
                                 (f' + รูเล็ก {len(holes)} รู' if holes else '') + f' ในแผ่นสี {hexrgb(body)}' + (f' ({bw})' if bw else '') +
                                 ' — จะให้ทำอย่างไร?',
                            options=[dict(v='cut', t='ตัดเป็นชิ้นงาน (นอก/ใน อัตโนมัติ)', tabs=False),
                                     dict(v='intabs', t='ตัดใน (เหมือนเส้นเหลือง)', tabs=True),
                                     dict(v='purple', t='ตัดกลางเส้น (เหมือนเส้นม่วง)', tabs=True),
                                     dict(v='groove', t='เซาะร่องตามเส้น', depth=True),
                                     dict(v='pocket', t='กัดเป็นแอ่ง (pocket เหมือนเส้นน้ำเงิน)', depth=1.3),
                                     dict(v='skip', t='ไม่ตัดเส้นนี้ (ข้าม)')]))
    for k, v in other_open.items():
        ask.append(dict(id='open:' + k, color=k, open=True,
                        text=f'พบเส้นเปิดสี {k} {v} เส้น แอพพลิเคชั่นไม่รู้ว่าเป็นคำสั่งอะไร — จะให้ทำอย่างไร?',
                        options=[dict(v='groove', t='เซาะร่องตามเส้น', depth=True),
                                 dict(v='purple', t='ตัดทะลุกลางเส้น (เหมือนเส้นม่วง)', tabs=True),
                                 dict(v='skip', t='ไม่ตัดเส้นนี้ (ข้าม)')]))
    if red_body and kinds.get('R45'):
        # black line counts as a chamfer only if it runs along a part edge (arrows / marks stay uncut)
        from shapely.geometry import LineString, MultiLineString
        edges = MultiLineString([LineString(it['pts']) for it in items if it['kind'] == 'BODY'])
        for it in items:
            if it['kind'] == 'R45':
                q = it['pts'][::max(1, len(it['pts']) // 40)]
                if float(np.max(shapely.distance(shapely.points(q), edges))) > 0.2:
                    it['kind'] = 'BLACK'; kinds['R45'] -= 1; kinds['BLACK'] = kinds.get('BLACK', 0) + 1
        if not kinds['R45']: del kinds['R45']
    if kinds.get('BLACK'):
        notes.append(f'มีเส้นสีดำ {kinds["BLACK"]} เส้นในกรอบ เช่น ลูกศร (ไม่ตัด)')
    items = [it for it in items if it['kind'] != 'BLACK']
    return dict(items=items, W=round(W, 3), H=round(H, 3), body_rgb=hexrgb(body), wood=wood, thick=thick,
                notes=notes, kinds=kinds, empty=False, ask=ask)

def sheet_items(data: bytes):
    """single-sheet convenience (first sheet)"""
    return sheets(data)[0]
