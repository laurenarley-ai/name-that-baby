import numpy as np, cv2, potrace
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.boundsPen import BoundsPen

SRC = {'e1': (np.load('clean.npy'), np.load('lab.npy')), 'e2': (np.load('e2/clean.npy'), np.load('e2/lab.npy'))}
k, lab = SRC['e1']
def use(name):
    global k, lab
    k, lab = SRC[name]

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

G = 4          # font units per pixel in the normalized glyph grid
TOP, BOT = 1100, -400
BR = TOP // G  # baseline row
NROWS = (TOP - BOT) // G
def norm(m, base, scale):
    """Source mask -> bitmap on a shared grid: G units/px, baseline at row BR, ink starting at x=0."""
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    sub = m[y0:y1+1, x0:x1+1].astype(np.float32)
    f = scale / G
    h, w = max(1, round(sub.shape[0]*f)), max(1, round(sub.shape[1]*f))
    sub = cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA) > 0.5
    out = np.zeros((NROWS, w + 2), bool)
    top_row = BR - round((base - y0) * f)
    r0, r1 = max(0, top_row), min(NROWS, top_row + h)
    out[r0:r1, 1:w+1] = sub[r0-top_row:r1-top_row]
    return out

UP = 4  # supersample before tracing for smoother curves
def clean(m):
    """Remove the paper texture: fill pinholes, close nicks, smooth the outline."""
    m = m.astype(np.uint8)
    # fill small background holes (pinholes from the kraft fibres) but keep real counters
    inv = (1 - m).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 40 and x > 0 and y > 0: m[l == i] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)            # seal edge nicks
    # smooth the outline: blur and re-threshold a few times (rounds off paper-grain bumps)
    f = m.astype(np.float32)
    for _ in range(3):
        f = (cv2.GaussianBlur(f, (0, 0), 1.6) > 0.5).astype(np.float32)
    m = f.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))  # knock off burrs
    # drop specks
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, 4] < 30 and st[i, 4] < 0.2 * st[1:, 4].max(): m[l == i] = 0
    return m > 0

EDGE_SIGMA = 26   # outline smoothing, in supersampled px (~12 font units)
def smooth_outline(b, sigma=None):
    """Smooth every outline along its length: irons out wobble without rounding the letter's shape."""
    sigma = sigma or EDGE_SIGMA
    cs, hier = cv2.findContours(b.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None: return b
    out = np.zeros(b.shape, np.uint8)
    def sm(c):
        p = c[:, 0, :].astype(np.float64)
        if len(p) < 8 * sigma: return c  # tiny shapes (dots, small counters) stay as they are
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]
        t = np.linspace(0, d[-1], int(d[-1]), endpoint=False)
        q = np.c_[np.interp(t, d, np.r_[p[:, 0], p[0, 0]]), np.interp(t, d, np.r_[p[:, 1], p[0, 1]])]
        k = int(3 * sigma); w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2); w /= w.sum()
        q = np.vstack([q[-k:], q, q[:k]])
        q = np.c_[np.convolve(q[:, 0], w, 'valid'), np.convolve(q[:, 1], w, 'valid')]
        return np.round(q).astype(np.int32)[:, None, :]
    h = hier[0]
    for i, c in enumerate(cs):          # outer shapes first
        if h[i][3] < 0: cv2.fillPoly(out, [sm(c)], 1)
    for i, c in enumerate(cs):          # then punch the counters back out
        if h[i][3] >= 0: cv2.fillPoly(out, [sm(c)], 0)
    return out > 0

def trace_raw(m):
    return trace(m, raw=True)

def trace(m, raw=False):
    c = m.astype(bool) if raw else clean(m)
    m = c if c.sum() > 0.5 * m.sum() else m.astype(bool)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    pad = 4
    m = np.pad(m, pad); y0 += pad; y1 += pad; x0 += pad; x1 += pad
    sub = m[y0-pad:y1+pad+1, x0-pad:x1+pad+1].astype(np.float32)
    big = cv2.resize(sub, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), UP * 2.0) > 0.5
    big = smooth_outline(big)
    paths = potrace.Bitmap(~big).trace(turdsize=20, alphamax=1.3, opticurve=True, opttolerance=1.2)
    def P(pt):  # image px -> font units (y up)
        X = (pt.x / UP + x0 - 2*pad) * G
        Y = (BR - (pt.y / UP + y0 - 2*pad)) * G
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

def collect(groups, scale):
    out = {}
    for g in groups:
        masks, base = g[0], g[1]; mult = g[2] if len(g) > 2 else {}
        for ch, m in masks.items():
            out[ch] = norm(m, base, scale * mult.get(ch, 1))
    return out

def make_font(name, bitmaps, lsb, rsb, space, path):
    glyphs = {}
    for ch, b in bitmaps.items():
        g = trace(b)
        if not g: g = trace_raw(b)
        if not g: print('skipping empty glyph', repr(ch)); continue
        glyphs[ch] = g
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
CAPS = collect([(r1, b1), (r2, b2, {'L': 1.5}), (zip_, bz, {c: 1.4 for c in '1249-'}), (punct, bp_)], sc)

# ---------- SCRIPT ----------
def xh(m, base):  # x-height of a lowercase glyph
    return base - np.where(m.any(1))[0].min()
use('e1')
lauren = word([3], [388, 470, 530, 597, 670], ['L', '', 'u', '', '', ''])
bedford = word([44], [306, 345, 439, 489, 515, 562], ['B', '', '', 'f', '', '', 'd'])
ave = word([46], [748, 800], ['', 'v', ''])
bl = baseline_of([lauren['u']]); bb = baseline_of([bedford['d']]); ba = baseline_of([ave['v']])
nums = {'1': mask_for([51]), '2': mask_for([53]), '#': mask_for([45]), '.': mask_for([73])}
xh1 = xh(ave['v'], ba)
use('e2')
mart = word([1], [1200, 1300, 1372, 1440, 1490, 1600, 1662], 'Martinez')
ytop = np.where(mart['M'].any(1))[0].min()
def largest(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return l == (1 + int(np.argmax(st[1:, 4])))
for c in 'rine':  # drop pieces of the t's long crossbar that float over i/n/e
    mart[c] = largest(mart[c])
# she crossed the t over the i instead of dotting it; give the i a dot
ys, xs = np.where(mart['i']); top = ys.min()
cx = int(xs[ys < top + 12].mean()) + 4
yy, xx = np.ogrid[:mart['i'].shape[0], :mart['i'].shape[1]]
mart['i'] = mart['i'] | ((yy - (top - 28))**2 + (xx - cx)**2 <= 81)
brook = word([28, 19, 21, 34, 33], [147, 210, 255, 362, 462, 528], ['', '', '', 'o', '', 'l', 'y'])
brook['o'] = largest(brook['o'])
bm = baseline_of([mart[c] for c in 'arine']); bk = baseline_of([brook['o']])
xh2 = np.median([xh(mart[c], bm) for c in 'arne'])
L = SRC['e1'][0]
Lh = np.ptp(np.where(lauren['L'].any(1))[0])
sc2 = 720 / Lh
r = (xh1 / xh2)  # bring envelope-2 letters to envelope-1 size
use('e1')
SCRIPT = collect([(lauren, bl), (bedford, bb), (ave, ba), (nums, bp_),
          (mart, bm, {c: r for c in 'Martinez'}), (brook, bk, {c: r for c in 'oly'})], sc2)

if __name__ == '__main__':
    make_font('Martinez Caps', CAPS, 30, 30, 300, 'MartinezCaps.otf')
    make_font('Lauren Script', SCRIPT, 0, 0, 280, 'LaurenScript.otf')
