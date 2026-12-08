import numpy as np, cv2
from options import outline_style, layout
from synth import Sx as SX0
import options
A = np.load('closeup/A_style1.npy'); E = np.load('closeup/E_style1.npy')
Sx = options.Sx   # includes the redrawn b
masks = [A, outline_style(Sx['b'], 8, 18), outline_style(Sx['c'], 8, 18), outline_style(Sx['d'], 8, 18), E]
strip = layout(masks)
a = cv2.GaussianBlur(strip.astype(np.float32), (0, 0), 0.8)
rgba = np.zeros(strip.shape + (4,), np.uint8); rgba[..., 3] = (a * 255).astype(np.uint8)
cv2.imwrite('options/script-abcde-1-natural-v2.png', rgba)
prev = np.full(strip.shape + (3,), 255, np.uint8); prev[strip] = 0
cv2.imwrite('options/preview-v2.png', cv2.resize(prev, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
