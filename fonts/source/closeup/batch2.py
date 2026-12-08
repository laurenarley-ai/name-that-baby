"""Cut letters from the close-up photos. Coordinates are in the 450x600 preview tiles (x10/3 = photo px)."""
import numpy as np, cv2, sys
import build
from options import U, PXU, disk, outline_style
from closeup_letters_common import largest, width_px
from synth import Sx as SX0
S = 10 / 3
XH = 390          # x-height in font units
CAP = 720         # capital height in font units

def keep_parts(m, frac=0.015):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n <= 1: return m
    big = st[1:, 4].max()
    return np.isin(l, [i for i in range(1, n) if st[i, 4] >= frac * big])

def fill_pinholes(m, max_area):
    inv = (~m).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    m = m.copy()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < max_area and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]: m[l == i] = True
    return m

MULTI = {'i'}   # letters made of more than one piece (dot)
CLOSE = {'u': 41, 'n': 25}     # extra sealing for speckled strokes (photo px)
HOLES = {'n': 8000, 'u': 8000}  # these letters have no closed counters
def region(photo, include, exclude=(), multi=False, close=0):
    m = np.load(f'closeup/p{photo}.npy')
    if close:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))) > 0
    keep = np.zeros_like(m)
    for x0, x1, y0, y1 in include:
        keep[int(y0*S):int(y1*S), int(x0*S):int(x1*S)] = True
    for x0, x1, y0, y1 in exclude:
        keep[int(y0*S):int(y1*S), int(x0*S):int(x1*S)] = False
    return keep_parts(m & keep) if multi else largest(m & keep)

def place(m, base_local, ref_local, ref_units):
    """Scale so ref_local tile px == ref_units font units; put base_local row on the baseline."""
    f = ref_units * PXU / (ref_local * S)
    ys, xs = np.where(m); y0, x0 = ys.min(), xs.min()
    sub = m[y0:ys.max()+1, x0:xs.max()+1]
    sub = cv2.resize(sub.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0.5
    H = build.NROWS * U; base = build.BR * U
    top = base - int(round((base_local * S - y0) * f))
    out = np.zeros((H, sub.shape[1] + 20), bool)
    r0, r1 = max(0, top), min(H, top + sub.shape[0])
    out[r0:r1, 10:10 + sub.shape[1]] = sub[r0 - top:r1 - top]
    return out

def style1(m, ref, amount=0.5, holes=2500):
    m = fill_pinholes(m, holes)
    m = build.clean(m)
    m = build.smooth_outline(m, sigma=18 * PXU)
    diff = amount * (width_px(ref) - width_px(m)) / 2
    if abs(diff) >= 1:
        m = (cv2.dilate if diff > 0 else cv2.erode)(m.astype(np.uint8), disk(abs(diff))) > 0
        m = build.smooth_outline(m, sigma=18 * PXU)
    return m

# letter: (photo, include rects, exclude rects, baseline_y, (ref_top_y, ref_bottom_y), ref_units)
L = {
  'l': (3, [(15, 122, 80, 430)], [], 410, (270, 410), XH),
  'y': (3, [(118, 258, 250, 600)], [(0, 160, 430, 500), (240, 300, 430, 500)], 410, (270, 410), XH),
  'd': (4, [(140, 440, 50, 470)], [], 455, (265, 455), XH),
  'f': (5, [(60, 320, 40, 600)], [(255, 450, 262, 600)], 440, (285, 440), XH),
  'o': (5, [(255, 400, 262, 460), (330, 410, 160, 275)], [], 440, (285, 440), XH),
  'z': (8, [(165, 450, 40, 600)], [], 265, (55, 265), XH),
  't': (9, [(95, 255, 100, 560), (255, 440, 0, 190)], [], 520, (290, 520), XH),
  'i': (9, [(250, 375, 195, 540)], [], 520, (290, 520), XH),
  'n': (3, [(270, 425, 230, 432)], [], 410, (270, 410), XH),
  'u': (13, [(105, 425, 190, 476)], [], 465, (215, 465), XH),
  'B': (7, [(120, 400, 180, 600)], [(330, 450, 300, 600)], 555, (200, 555), CAP),
  'M': (11, [(100, 450, 90, 560)], [], 530, (110, 530), CAP),
  'L': (14, [(0, 395, 20, 560)], [], 525, (40, 525), CAP),
}
if __name__ == '__main__':
    ref = outline_style(SX0['c'], 8, 18)
    out = {}
    for ch, (p, inc, exc, base, (t, b), units) in L.items():
        m = place(region(p, inc, exc, ch in MULTI, CLOSE.get(ch, 0)), base, b - t, units)
        out[ch] = style1(m, ref, holes=HOLES.get(ch, 2500))
        np.save(f'closeup/glyph_{ch if ch.islower() else ch + "_cap"}.npy', out[ch])
        print(ch, 'ok')
