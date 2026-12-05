"""Fill in the letters missing from the envelopes, using her own strokes wherever possible."""
import numpy as np, cv2
from build import CAPS, SCRIPT, G, BR, NROWS, make_font

rng = np.random.default_rng(7)

# ---------- bitmap helpers (units, y up; baseline y=0) ----------
def row(y): return int(round(BR - y / G))
def col(x): return int(round(x / G))
def box(b):
    ys, xs = np.where(b)
    return xs.min()*G, xs.max()*G, (BR - ys.max())*G, (BR - ys.min())*G  # x0,x1,ybot,ytop
def blank(w): return np.zeros((NROWS, col(w) + 4), bool)
def erase(b, x0=-1e9, x1=1e9, y0=-1e9, y1=1e9):
    b = b.copy(); X0, X1 = max(0, col(x0)), max(0, col(x1)); R0, R1 = max(0, row(y1)), max(0, row(y0))
    b[R0:R1+1, X0:X1+1] = False; return b
def keep(b, **kw): return b & ~erase(np.ones_like(b), **kw) if kw else b.copy()
def shift(b, dx=0, dy=0):
    out = np.zeros((NROWS, b.shape[1] + max(0, col(dx)) + 4), bool)
    ys, xs = np.where(b); ys = ys - int(round(dy / G)); xs = xs + col(dx)
    ok = (ys >= 0) & (ys < NROWS) & (xs >= 0); out[ys[ok], xs[ok]] = True; return out
def union(*bs):
    w = max(b.shape[1] for b in bs); out = np.zeros((NROWS, w), bool)
    for b in bs: out[:, :b.shape[1]] |= b
    return out
def trim(b):
    x0 = box(b)[0]; return shift(b, -x0 + G)
def scale(b, sx, sy=None, anchor='base'):
    sy = sx if sy is None else sy
    x0, x1, yb, yt = box(b)
    ys, xs = np.where(b); sub = b[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.float32)
    h, w = max(1, round(sub.shape[0]*sy)), max(1, round(sub.shape[1]*sx))
    sub = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    out = np.zeros((NROWS, w + 4), bool)
    ybot = 0 if anchor == 'base' else yb
    r1 = row(ybot); out[r1-h+1:r1+1, 1:w+1] = sub; return out
def sit(b, y=0):
    return shift(b, 0, y - box(b)[2])
def rot180(b):
    x0, x1, yb, yt = box(b); f = b[:, ::-1][::-1, :]
    return sit(trim(f), yb)
def flip_h(b): return trim(b[:, ::-1])
def largest(b):
    n, l, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8))
    return l == 1 + int(np.argmax(st[1:, 4])) if n > 1 else b

def stroke_width(bs):
    d = [cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 5) for b in bs]
    vals = np.concatenate([x[x > 0] for x in d])
    return float(np.percentile(vals, 90)) * 2 * G

def brush(b, pts, w, pressure=False, jitter=0.06):
    """Draw a smooth stroke through pts (units) with a round nib of width w."""
    p = np.array(pts, float)
    p = np.vstack([p[0], p, p[-1]])
    path = []
    for i in range(1, len(p) - 2):   # Catmull-Rom
        p0, p1, p2, p3 = p[i-1], p[i], p[i+1], p[i+2]
        for t in np.linspace(0, 1, 24, endpoint=False):
            t2, t3 = t*t, t*t*t
            path.append(0.5*((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2 + (-p0+3*p1-3*p2+p3)*t3))
    path.append(p[-2]); path = np.array(path)
    need = int(path[:, 0].max() / G) + col(w) + 6
    if b.shape[1] < need: b = np.hstack([b, np.zeros((NROWS, need - b.shape[1]), bool)])
    img = b.astype(np.uint8)
    noise = np.cumsum(rng.normal(0, 1, len(path))); noise = (noise - noise.mean()) / (np.abs(noise).max() + 1e-9)
    for i, (x, y) in enumerate(path):
        r = w / 2 * (1 + jitter * noise[i])
        if pressure and i > 0:  # thinner on upstrokes, fuller on downstrokes
            dy = path[i][1] - path[i-1][1]; d = np.hypot(*(path[i] - path[i-1])) + 1e-9
            r *= 0.72 + 0.38 * max(0.0, -dy / d)
        cv2.circle(img, (col(x) + 2, row(y)), max(1, int(round(r / G))), 1, -1, lineType=cv2.LINE_AA)
    return img > 0

def serif(b, x, y, w, length=None):
    L = length or w * 2.2
    return brush(b, [(x - L/2, y + rng.normal(0, 6)), (x + L/2, y + rng.normal(0, 6))], w * 0.8)

# ==================== CAPS ====================
C = dict(CAPS)
cw = stroke_width([C[c] for c in 'TIE'])
capH = np.median([box(C[c])[3] for c in 'TIEZ'])
def stem_right(b, y0=380, y1=600):
    cs = keep(b, y0=y0, y1=y1).sum(0); i = int(np.argmax(cs))
    while i + 1 < len(cs) and cs[i + 1] > 0.6 * cs.max(): i += 1
    return (i + 1) * G
def stem_x(b, y0=200, y1=500):
    band = keep(b, y0=y0, y1=y1); cs = band.sum(0)
    return float(np.argmax(cs)) * G

# A: clear the last sliver of the M it overlapped on the envelope
A = C['A']; ax0 = box(A)[0]
C['A'] = sit(largest(erase(erase(A, x1=ax0 + 200), y1=-25)))
# F: her E without the bottom arm
E = C['E']; sx = stem_x(E)
C['F'] = largest(erase(E, x0=sx + cw * 0.9, y1=140))
# P: her R without the swooping leg
R = C['R']; sx = stem_x(R, 380, 600)
sr = stem_right(R)
Pb = largest(erase(R, x0=sr + 8, y1=440))
_row = Pb[row(470)]; bowl_r = (np.where(_row)[0].max()) * G
C['P'] = brush(Pb, [(bowl_r - 25, 475), (bowl_r - 90, 420), (sr + 10, 400)], cw * 0.9)
# H: two of her I's joined by a bar
I = C['I']; ix0, ix1, _, _ = box(I); ic = stem_x(I)
H = union(I, shift(I, 330))
C['H'] = brush(H, [(ic + 20, 360), (ic + 180, 372), (ic + 330, 355)], cw * 0.85)
# C, G, Q, D from her O
O = C['O']; ox0, ox1, oyb, oyt = box(O); ow, oh = ox1 - ox0, oyt - oyb
Ow = scale(O, 1.45, capH / oh)            # widen the narrow O to letter proportions
wx0, wx1, wyb, wyt = box(Ow); ww, wh = wx1 - wx0, wyt - wyb
Cc = erase(Ow, x0=wx0 + ww * 0.62, y0=wyb + wh * 0.30, y1=wyb + wh * 0.72)
C['C'] = Cc
C['G'] = brush(Cc, [(wx0 + ww * 0.55, wyb + wh * 0.38), (wx0 + ww * 0.92, wyb + wh * 0.36), (wx0 + ww * 0.90, wyb + wh * 0.10)], cw * 0.9)
C['Q'] = brush(Ow.copy(), [(wx0 + ww * 0.55, wyb + wh * 0.22), (wx0 + ww * 0.85, wyb - 20), (wx0 + ww * 1.15, wyb - 70)], cw * 0.9)
ir = stem_right(I, 200, 500)
C['D'] = brush(I.copy(), [(ir - 20, capH - 25), (ir + 150, capH - 50), (ir + 290, 470), (ir + 300, 220), (ir + 190, 40), (ir - 20, 15)], cw)
# V and W from the arms of her Y
Y = C['Y']; yx0, yx1, yyb, yyt = box(Y)
arms = keep(Y, y0=yyb + (yyt - yyb) * 0.45)
V = sit(scale(arms, 1.0, capH / (box(arms)[3] - box(arms)[2])))
C['V'] = V
vx0, vx1, _, _ = box(V)
C['W'] = union(V, shift(V, (vx1 - vx0) * 0.62))
# U, J, S, X drawn with a pen matched to her marker
U = brush(blank(500), [(60, capH - 10), (58, 300), (80, 90), (170, 15), (280, 30), (345, 140), (360, 400), (362, capH - 5)], cw)
U = serif(serif(U, 60, capH - 5, cw), 362, capH, cw)
C['U'] = U
J = brush(blank(400), [(250, capH), (252, 300), (240, 90), (180, 10), (95, 20), (50, 110)], cw)
C['J'] = serif(J, 250, capH - 5, cw, cw * 3)
S = brush(blank(450), [(330, capH - 90), (250, capH - 10), (130, capH - 25), (60, capH - 140), (100, 450), (240, 360), (330, 230), (310, 80), (200, 5), (80, 20), (25, 100)], cw)
C['S'] = S
X = brush(blank(450), [(40, capH), (190, 360), (380, 0)], cw)
X = brush(X, [(360, capH), (200, 380), (30, 0)], cw)
for xx, yy in [(40, capH - 5), (360, capH - 5), (30, 5), (380, 5)]: X = serif(X, xx, yy, cw)
C['X'] = X
# digits: 0 from her O, 6 is her 9 turned round, 7 from her Z, 8 from two O's, 3 and 5 drawn
dH = box(C['9'])[3]
C['0'] = scale(O, 1.15 * dH / oh * 0.95, dH / oh)
C['6'] = rot180(C['9'])
Z = C['Z']; zx0, zx1, zyb, zyt = box(Z)
z7 = largest(erase(Z, y1=zyb + 70))
C['7'] = scale(z7, dH / (box(z7)[3] - box(z7)[2]) * 0.95)
o_small = scale(O, 0.95 * dH * 0.45 / oh, dH * 0.45 / oh)
o_big = scale(O, 1.1 * dH * 0.56 / oh, dH * 0.56 / oh)
bx = box(o_big); sx_ = box(o_small)
C['8'] = union(o_big, shift(sit(o_small, bx[3] - 25), ((bx[1] - bx[0]) - (sx_[1] - sx_[0])) / 2 + 10))
dw = cw * 0.95
C['3'] = brush(blank(350), [(40, dH - 60), (140, dH), (250, dH - 70), (230, dH * 0.6), (130, dH * 0.52), (240, dH * 0.42), (270, 130), (180, 10), (60, 20), (20, 80)], dw)
C['5'] = brush(brush(blank(350), [(270, dH), (90, dH - 5), (70, dH * 0.55), (180, dH * 0.6), (270, dH * 0.4), (250, 100), (150, 5), (30, 50)], dw), [(90, dH), (75, dH * 0.55)], dw)
C['.'] = sit(C['.'])
C[','] = brush(blank(120), [(60, 40), (55, -10), (25, -80)], cw)
C["'"] = brush(blank(120), [(60, capH), (50, capH - 160)], cw)
C['!'] = brush(blank(150), [(70, capH), (72, 200)], cw) | sit(C['.'])[:, :0].repeat(1, 1) if False else union(brush(blank(150), [(70, capH), (72, 200)], cw), shift(sit(C['.']), 30))
C['?'] = union(brush(blank(380), [(40, capH - 110), (130, capH), (270, capH - 30), (300, capH - 170), (180, 360), (170, 200)], cw), shift(sit(C['.']), 130))

# ==================== SCRIPT ====================
Sx = dict(SCRIPT)
sw = stroke_width([Sx[c] for c in 'nuiae'])
xh = np.median([box(Sx[c])[3] for c in 'anuer'])

n = Sx['n']; nx0, nx1, _, _ = box(n); nw = nx1 - nx0
n_arch = erase(n, x1=nx0 + nw * 0.40)
# m: her n with one more arch
Sx['m'] = union(n, shift(n_arch, nw * 0.42))
# h: her l with the arch of her n
l = Sx['l']; lx0, lx1, _, _ = box(l)
l_stem = stem_x(l, 40, 260)
l_noexit = erase(l, x0=l_stem + sw * 1.0, y1=140)
ax0 = box(n_arch)[0]
Sx['h'] = union(l_noexit, shift(n_arch, l_stem - ax0 + sw * 0.2))
# k: her l with a looped arm
k_ = brush(l_noexit.copy(), [(l_stem + 10, 150), (l_stem + 120, 330), (l_stem + 170, 300), (l_stem + 110, 220), (l_stem + 40, 200),
                             (l_stem + 120, 170), (l_stem + 160, 60), (l_stem + 220, 10), (l_stem + 280, 50)], sw, pressure=True)
Sx['k'] = k_
# b: her l with a bowl
Sx['b'] = brush(l_noexit.copy(), [(l_stem + 5, 120), (l_stem + 80, 300), (l_stem + 170, 290), (l_stem + 175, 120), (l_stem + 90, 10), (l_stem + 10, 40),
                                  (l_stem + 120, 150), (l_stem + 230, 200)], sw, pressure=True)
# c: her o, opened up
o = Sx['o']; ox0, ox1, oyb, oyt = box(o); oW = ox1 - ox0
Sx['o'] = brush(blank(320), [(190, xh - 50), (120, xh), (40, 260), (35, 80), (110, 0), (195, 90), (200, 280), (150, xh - 10),
                              (170, xh - 30), (250, xh - 40), (300, xh - 20)], sw, pressure=True)
Sx['c'] = brush(blank(320), [(170, xh - 60), (150, xh - 5), (90, xh - 20), (30, 230), (40, 60), (120, 0), (200, 40), (270, 110)], sw, pressure=True)
# g, q, j: her a / i with the loop of her y
a = Sx['a']; a_stem = stem_x(a, 60, 300)
a_noexit = erase(a, x0=a_stem + sw * 0.9, y1=110)
y_ = Sx['y']; y_tail = keep(y_, y1=40)
ytx = box(keep(y_, y0=-10, y1=40))[0]
Sx['g'] = union(a_noexit, shift(y_tail, a_stem - ytx - sw * 0.2))
Sx['q'] = brush(a_noexit.copy(), [(a_stem + 10, 80), (a_stem, -150), (a_stem - 10, -320), (a_stem + 40, -250), (a_stem + 110, -120)], sw, pressure=True)
i_ = Sx['i']; i_stem = stem_x(i_, 60, 300)
i_noexit = erase(i_, x0=i_stem + sw * 0.9, y1=110)
Sx['j'] = union(i_noexit, shift(y_tail, i_stem - ytx - sw * 0.2))
# p: a descending stem joined to her o's bowl
P = brush(blank(400), [(10, 150), (90, xh + 10), (95, 200), (90, -100), (85, -330)], sw, pressure=True)
P = brush(P, [(92, 250), (170, xh - 10), (260, 300), (230, 60), (140, 10), (95, 60), (200, 40), (300, 120)], sw, pressure=True)
Sx['p'] = P
# s, x, w drawn / assembled
Sx['s'] = brush(blank(300), [(0, 60), (80, 250), (130, xh + 20), (125, 300), (190, 150), (170, 40), (90, 0), (40, 50), (150, 30), (260, 110)], sw, pressure=True)
Sx['x'] = brush(brush(blank(320), [(0, 60), (60, xh - 40), (110, xh), (170, 200), (220, 30), (290, 80)], sw, pressure=True),
                [(240, xh - 20), (160, 220), (60, -10)], sw, pressure=True)
u = Sx['u']; v = Sx['v']; ux0, ux1, _, _ = box(u)
Sx['w'] = union(erase(u, x0=ux0 + (ux1 - ux0) * 0.78, y1=150), shift(v, (ux1 - ux0) * 0.55))
# capitals and digits she didn't write in script: borrow her print caps, sized to sit with the script
capS = box(Sx['L'])[3] * 0.82
for ch in 'ACDEFGHIJKNOPQRSTUVWXYZ03456789-':
    src = C[ch]; h = box(src)[3] - box(src)[2]
    target = capS if ch.isalpha() else box(Sx['2'])[3]
    Sx[ch] = sit(scale(src, target / h))
for ch in ",'!?":
    src = C[ch]; Sx[ch] = scale(src, 0.85, anchor='keep')
Sx['.'] = sit(scale(C['.'], 0.85))
Sx['.'] = sit(scale(C['.'], 0.85))
# simple lowercase-from-n trick for 'r'? already have r. done.

if __name__ == '__main__':
    print('caps stroke', round(cw), 'script stroke', round(sw), 'xh', xh)
    make_font('Martinez Caps', C, 30, 30, 300, 'MartinezCaps.otf')
    import build; build.EDGE_SIGMA = 16
    make_font('Lauren Script', Sx, 0, 0, 280, 'LaurenScript.otf')
