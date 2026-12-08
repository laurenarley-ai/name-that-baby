import numpy as np, cv2
def largest(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return l == 1 + int(np.argmax(st[1:, 4])) if n > 1 else m
def width_px(m):
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    return float(np.percentile(d[d > 0], 90)) * 2
