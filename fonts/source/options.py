import numpy as np, cv2
from skimage.morphology import skeletonize
import build
from synth import Sx, brush, blank, sw
# one continuous stroke for b instead of the pieced-together version
Sx = dict(Sx)
Sx['b'] = brush(blank(460), [(0, 70), (90, 300), (190, 560), (235, 700), (205, 750), (140, 715), (108, 560), (92, 320), (88, 120),
                             (112, 22), (195, 5), (268, 100), (258, 240), (205, 295), (172, 262), (215, 248), (330, 290)],
                sw, pressure=True)

U = 6                  # output px per normalized px  (normalized px = 4 font units)
PXU = U / build.G      # output px per font unit
LETTERS = 'abcde'

def up(b):
    big = cv2.resize(b.astype(np.float32), None, fx=U, fy=U, interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), U * 0.8) > 0.5
    return build.clean(big)  # pinholes / nicks out

def disk(r):
    r = max(1, int(round(r))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))

def outline_style(b, thin_units, sigma_units):
    m = up(b).astype(np.uint8)
    m = cv2.erode(m, disk(thin_units * PXU / 2))
    return build.smooth_outline(m > 0, sigma=sigma_units * PXU)

def mono_style(b, width_units, sigma_units):
    m = up(b)
    m = build.smooth_outline(m, sigma=20 * PXU)          # tidy before finding the centre line
    sk = skeletonize(m)
    # prune short spurs from the skeleton
    sk = sk.astype(np.uint8)
    for _ in range(int(width_units * PXU * 0.6)):
        nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - sk
        ends = (sk == 1) & (nb <= 1)
        if not ends.any(): break
        sk[ends] = 0
    out = cv2.dilate(sk, disk(width_units * PXU / 2)) > 0
    return build.smooth_outline(out, sigma=sigma_units * PXU)

STYLES = [
    ('1-natural',     'Natural — your stroke, slimmed a touch',      lambda b: outline_style(b, 8, 18)),
    ('2-slim',        'Slim — lighter weight, smooth',               lambda b: outline_style(b, 14, 26)),
    ('3-polished',    'Polished — extra-smooth curves',              lambda b: outline_style(b, 12, 42)),
    ('4-monoline',    'Monoline — even pen width, very clean',       lambda b: mono_style(b, 40, 10)),
    ('5-fine',        'Fine monoline — thinnest, gel-pen feel',      lambda b: mono_style(b, 28, 8)),
]

def layout(masks, gap_units=70):
    """Place letters on a shared baseline, return (H,W) bool."""
    H = masks[0].shape[0]
    pieces = []
    for m in masks:
        xs = np.where(m.any(0))[0]; pieces.append(m[:, xs.min():xs.max()+1])
    gap = int(gap_units * PXU)
    W = sum(p.shape[1] for p in pieces) + gap * (len(pieces) + 1)
    out = np.zeros((H, W), bool); x = gap
    for p in pieces: out[:, x:x+p.shape[1]] = p; x += p.shape[1] + gap
    ys = np.where(out.any(1))[0]; pad = gap
    return out[max(0, ys.min()-pad):ys.max()+pad]

def main():
    rows = []
    for key, label, fn in STYLES:
        strip = layout([fn(Sx[c]) for c in LETTERS])
        # transparent PNG, black ink, anti-aliased edge
        a = cv2.GaussianBlur(strip.astype(np.float32), (0, 0), 0.8)
        rgba = np.zeros(strip.shape + (4,), np.uint8); rgba[..., 3] = (a * 255).astype(np.uint8)
        cv2.imwrite(f'options/script-abcde-{key}.png', rgba)
        rows.append((label, strip))
        print(key, strip.shape)

    # comparison sheet on white
    W = max(s.shape[1] for _, s in rows) + 60
    sheet = []
    for label, s in rows:
        band = np.full((s.shape[0] + 70, W, 3), 255, np.uint8)
        ink = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 0.8)
        band[70:, 30:30+s.shape[1]] = (255 * (1 - ink[..., None])).astype(np.uint8)
        cv2.putText(band, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (90, 90, 90), 2, cv2.LINE_AA)
        band[-2:] = 220
        sheet.append(band)
    sheet = np.vstack(sheet)
    cv2.imwrite('options/compare-abcde.png', cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

if __name__ == '__main__':
    main()
