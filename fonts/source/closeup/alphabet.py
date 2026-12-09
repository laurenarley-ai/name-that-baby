import numpy as np, cv2
import build, options
from options import U, PXU, outline_style
Sx = options.Sx  # font glyphs (with the redrawn b)

CLOSE = {ch: f'closeup/glyph_{ch}.npy' for ch in 'dfilnotuyz'}
CLOSE.update({'a': 'closeup/A_style1.npy', 'e': 'closeup/E_style1.npy'})
CLOSE.update({ch: f'closeup/glyph_{ch}_cap.npy' for ch in 'BLM'})
ENVELOPE = set('rv')            # cut from the envelope photos
MADE = set('bcghjkmpqswx')     # drawn or pieced together by me
INK = {'close': (20, 20, 20), 'env': (150, 95, 40), 'made': (60, 120, 220), 'print': (150, 150, 150)}  # BGR

cache = {}
def glyph(ch):
    if ch not in cache:
        cache[ch] = np.load(CLOSE[ch]) if ch in CLOSE else outline_style(Sx[ch], 8, 18)
    return cache[ch]
def kind(ch):
    if ch in CLOSE: return 'close'
    if ch in ENVELOPE: return 'env'
    if ch in MADE: return 'made'
    return 'print'   # capitals borrowed from the print caps

def line(text, gap=55, space=260):
    H = build.NROWS * U; parts = []
    for ch in text:
        if ch == ' ': parts.append(None); continue
        m = glyph(ch); xs = np.where(m.any(0))[0]; parts.append((ch, m[:, xs.min():xs.max()+1]))
    W = sum(int(space * PXU) if p is None else p[1].shape[1] + int(gap * PXU) for p in parts) + 200
    img = np.full((H, W, 3), 255, np.uint8); x = 100
    for p in parts:
        if p is None: x += int(space * PXU); continue
        ch, m = p; img[:, x:x + m.shape[1]][m] = INK[kind(ch)]; x += m.shape[1] + int(gap * PXU)
    return img[:, :x + 100]

rows = ['abcdefghijklm', 'nopqrstuvwxyz', 'ABCDEFGHIJKLM', 'NOPQRSTUVWXYZ', 'Lauren Martinez', 'Olivia Hazel Juniper']
base = build.BR * U
imgs = []
for t in rows:
    im = line(t, gap=55 if ' ' not in t else 30)
    ink = (im < 250).any(2); ys = np.where(ink.any(1))[0]
    top, bot = min(ys.min(), base - 900), max(ys.max(), base + 380)
    imgs.append(im[top - 30:bot + 30])
W = max(i.shape[1] for i in imgs)
sheet = np.vstack([cv2.copyMakeBorder(i, 0, 0, 0, W - i.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in imgs])
# legend
leg = np.full((160, W, 3), 255, np.uint8); x = 100
for k, label in [('close', 'from your close-up photos'), ('env', 'from the envelope photos'), ('made', 'drawn / pieced together by me'), ('print', 'borrowed from your print caps')]:
    cv2.rectangle(leg, (x, 55), (x + 60, 115), INK[k], -1)
    cv2.putText(leg, label, (x + 80, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (60, 60, 60), 3, cv2.LINE_AA)
    x += 160 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)[0][0])
sheet = np.vstack([leg, sheet])
cv2.imwrite('closeup/alphabet_full.png', sheet)
cv2.imwrite('closeup/alphabet.png', cv2.resize(sheet, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
print(sheet.shape)
