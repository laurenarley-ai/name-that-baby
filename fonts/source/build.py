import numpy as np, cv2, potrace
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.boundsPen import BoundsPen

k = np.load('clean.npy'); lab = np.load('lab.npy')

def refine(word_mask, x, r=3):
    cols = word_mask.sum(0)
    lo, hi = max(0, x-r), min(len(cols)-1, x+r)
    return lo + int(np.argmin(cols[lo:hi+1]))

def mask_for(ids, x0=None, x1=None):
    m = np.isin(lab, ids) & (k > 0)
    if x0 is not None: m[:, :x0] = False
    if x1 is not None: m[:, x1:] = False
    # drop tiny fragments left by cuts
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 2:
        big = st[1:, 4].max()
        for i in range(1, n):
            if st[i, 4] < 0.06 * big: m[l == i] = False
    return m

def word(ids, cuts, chars):
    wm = np.isin(lab, ids) & (k > 0)
    xs = np.where(wm.any(0))[0]
    cuts = [xs.min()] + [refine(wm, c) for c in cuts] + [xs.max() + 1]
    return {ch: mask_for(ids, cuts[i], cuts[i+1]) for i, ch in enumerate(chars) if ch}

def baseline_of(masks):
    return int(np.median([np.where(m.any(1))[0].max() for m in masks]))

UP = 4  # supersample before tracing for smoother curves
def trace(m, baseline, scale):
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    pad = 4
    sub = m[y0-pad:y1+pad+1, x0-pad:x1+pad+1].astype(np.float32)
    big = cv2.resize(sub, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), UP * 0.9) > 0.5
    paths = potrace.Bitmap(~big).trace(turdsize=40, alphamax=1.1, opticurve=True, opttolerance=0.3)
    def P(pt):  # image px -> font units (y up)
        X = (pt.x / UP + x0 - pad) * scale
        Y = (baseline - (pt.y / UP + y0 - pad)) * scale
        return (round(X), round(Y))
    contours = []
    for c in paths:
        segs = [('M', P(c.start_point))]
        for s in c.segments:
            if s.is_corner: segs += [('L', P(s.c)), ('L', P(s.end_point))]
            else: segs.append(('C', P(s.c1), P(s.c2), P(s.end_point)))
        contours.append(segs)
    return contours

def draw(contours, pen, dx):
    for segs in contours:
        for s in segs:
            pts = [(x + dx, y) for x, y in s[1:]]
            if s[0] == 'M': pen.moveTo(pts[0])
            elif s[0] == 'L': pen.lineTo(pts[0])
            else: pen.curveTo(*pts)
        pen.closePath()

def make_font(name, groups, scale, lsb, rsb, space, path):
    glyphs = {}  # char -> contours
    for g in groups:
        masks, base = g[0], g[1]; mult = g[2] if len(g) > 2 else {}
        for ch, m in masks.items():
            glyphs[ch] = trace(m, base, scale * mult.get(ch, 1))
    order = ['.notdef', 'space'] + [f'uni{ord(c):04X}' for c in glyphs]
    cmap = {32: 'space', **{ord(c): f'uni{ord(c):04X}' for c in glyphs}}
    charstrings, metrics = {}, {}
    p = T2CharStringPen(500, None); charstrings['.notdef'] = p.getCharString(); metrics['.notdef'] = (500, 0)
    p = T2CharStringPen(space, None); charstrings['space'] = p.getCharString(); metrics['space'] = (space, 0)
    for c, cont in glyphs.items():
        bp = BoundsPen(None); draw(cont, bp, 0)
        xmin, _, xmax, _ = bp.bounds
        dx = lsb - xmin
        adv = round(xmax - xmin + lsb + rsb)
        pen = T2CharStringPen(adv, None); draw(cont, pen, dx)
        gn = f'uni{ord(c):04X}'
        charstrings[gn] = pen.getCharString(); metrics[gn] = (adv, lsb)
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(order); fb.setupCharacterMap(cmap)
    ps = name.replace(' ', '')
    fb.setupCFF(ps + '-Regular', {'FullName': name}, charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-300)
    fb.setupNameTable({'familyName': name, 'styleName': 'Regular'})
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-300, usWinAscent=1000, usWinDescent=350)
    fb.setupPost()
    fb.save(path)
    print(path, ''.join(sorted(glyphs)))

# ---------- CAPS ----------
def a_mask():
    m = mask_for([24], 255)
    ys = np.where(m.any(1))[0]; cut_y = ys.max() - 22   # keep the foot serif, drop M's right leg above it
    m[:cut_y, :277] = False
    return mask_for_from(m)
def mask_for_from(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); big = st[1:, 4].max()
    for i in range(1, n):
        if st[i, 4] < 0.06 * big: m[l == i] = False
    return m

r1 = {'M': mask_for([24], None, 271), 'A': a_mask(), 'R': mask_for([25]),
      'T': mask_for([26]), 'I': mask_for([23], None, 648), 'N': mask_for([19, 23], 648), 'E': mask_for([28]), 'Z': mask_for([21])}
r2 = {'B': mask_for([65]), 'O': mask_for([66]), 'K': mask_for([68]), 'L': mask_for([71]), 'Y': mask_for([60])}
b1 = baseline_of([r1[c] for c in 'MTEZ']); b2 = baseline_of([r2[c] for c in 'BOKY'])
zip_ = {'1': mask_for([94]), '2': mask_for([97, 98]), '4': mask_for([92]), '9': mask_for([91]), '-': mask_for([102])}
bz = baseline_of([zip_[c] for c in '1249'])
punct = {'#': mask_for([45]), '.': mask_for([73])}
bp_ = baseline_of([mask_for([51]), mask_for([53])])
capH = np.median([np.ptp(np.where(r1[c].any(1))[0]) for c in 'TINEZ'])
sc = 700 / capH
make_font('Martinez Caps', [(r1, b1), (r2, b2, {'L': 1.5}), (zip_, bz, {c: 1.4 for c in '1249-'}), (punct, bp_)], sc, 30, 30, 300, 'MartinezCaps.otf')

# ---------- SCRIPT ----------
lauren = word([3], [388, 470, 530, 597, 670], ['L','a','u','r','','n'])
bedford = word([44], [306, 345, 439, 489, 515, 562], ['B', '', '', 'f', 'o', '', 'd'])
ave = word([46], [748, 800], ['', 'v', 'e'])
bl = baseline_of([lauren[c] for c in 'aurn']); bb = baseline_of([bedford[c] for c in 'Bod']); ba = baseline_of([ave['v']])
nums = {'1': mask_for([51]), '2': mask_for([53]), '#': mask_for([45]), '.': mask_for([73])}
Lh = np.ptp(np.where(lauren['L'].any(1))[0])
sc2 = 720 / Lh
make_font('Lauren Script', [(lauren, bl), (bedford, bb), (ave, ba), (nums, bp_)], sc2, 0, 0, 280, 'LaurenScript.otf')
