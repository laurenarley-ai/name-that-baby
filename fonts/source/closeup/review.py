import numpy as np, cv2
import build
from options import U
G = {}
for ch in 'adefilnotuyz': 
    G[ch] = np.load('closeup/A_style1.npy') if ch == 'a' else np.load('closeup/E_style1.npy') if ch == 'e' else np.load(f'closeup/glyph_{ch}.npy')
for ch in 'BLM': G[ch] = np.load(f'closeup/glyph_{ch}_cap.npy')
def strip(chars, gap=60):
    ps = []
    for c in chars:
        m = G[c]; xs = np.where(m.any(0))[0]; ps.append(m[:, xs.min():xs.max()+1])
    W = sum(p.shape[1] for p in ps) + gap * (len(ps) + 1)
    out = np.zeros((ps[0].shape[0], W), bool); x = gap
    for p in ps: out[:, x:x+p.shape[1]] = p; x += p.shape[1] + gap
    return out
rows = [strip('adefilno'), strip('tuyzBLM')]
base = build.BR * U
lines = []
for r in rows:
    ys = np.where(r.any(1))[0]; r = r[ys.min()-40:ys.max()+40]
    img = np.full(r.shape + (3,), 255, np.uint8); img[r] = 0
    bl = base - (ys.min() - 40); img[bl, ::6] = (0, 0, 255)  # dotted baseline
    lines.append(img)
W = max(l.shape[1] for l in lines)
sheet = np.vstack([cv2.copyMakeBorder(l, 10, 10, 0, W - l.shape[1], cv2.BORDER_CONSTANT, value=(255,255,255)) for l in lines])
cv2.imwrite('closeup/review.png', cv2.resize(sheet, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
