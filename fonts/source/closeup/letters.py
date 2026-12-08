import numpy as np, cv2
import build
from options import U, PXU, disk, outline_style
from synth import Sx as SX0, box

def largest(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return l == 1 + int(np.argmax(st[1:, 4]))

def width_px(m):
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    return float(np.percentile(d[d > 0], 90)) * 2

def from_closeup(key, x0=None, x1=None, target_h_units=400):
    m = np.load(f'closeup/{key}.npy').copy()
    if x0 is not None: m[:, :x0] = False
    if x1 is not None: m[:, x1:] = False
    m = largest(m)
    ys, xs = np.where(m); m = m[ys.min():ys.max()+1, xs.min():xs.max()+1]
    f = target_h_units * PXU / m.shape[0]
    m = cv2.resize(m.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0.5
    H = build.NROWS * U; base = build.BR * U
    out = np.zeros((H, m.shape[1] + 20), bool)
    out[base - m.shape[0] + 1: base + 1, 10:10 + m.shape[1]] = m
    return out

def style1_closeup(m, match, amount=1.0):
    """Style 1 (natural): clean + smooth outline, stroke weight matched to the other letters."""
    m = build.clean(m)
    m = build.smooth_outline(m, sigma=18 * PXU)
    diff = amount * (width_px(match) - width_px(m)) / 2
    if abs(diff) >= 1:
        m = (cv2.dilate if diff > 0 else cv2.erode)(m.astype(np.uint8), disk(abs(diff))) > 0
        m = build.smooth_outline(m, sigma=18 * PXU)
    return m

import sys
AMOUNT = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
h_a = box(SX0['a'])[3] - box(SX0['a'])[2]
h_e = box(SX0['e'])[3] - box(SX0['e'])[2]
ref = outline_style(SX0['c'], 8, 18)
rawA = from_closeup('a', x1=1225, target_h_units=h_a); print('natural a stroke px', round(width_px(build.clean(rawA))))
A = style1_closeup(rawA, ref, AMOUNT)
E = style1_closeup(from_closeup('e', x1=1270, target_h_units=round(h_a * 0.85)), ref, AMOUNT)
print('a/e heights', h_a, h_e, 'ref stroke px', round(width_px(ref)), 'a', round(width_px(A)), 'e', round(width_px(E)))
np.save('closeup/A_style1.npy', A); np.save('closeup/E_style1.npy', E)
