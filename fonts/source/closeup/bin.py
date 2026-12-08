import numpy as np, cv2, sys
from PIL import Image, ImageOps
src = {'e': '/tmp/claude-0/-home-user-name-that-baby/10bcf3fa-bfe2-5d3e-949d-59a960233a16/images/1.jpg',
       'a': '/tmp/claude-0/-home-user-name-that-baby/10bcf3fa-bfe2-5d3e-949d-59a960233a16/images/2.jpg'}
for k, p in src.items():
    im = np.array(ImageOps.exif_transpose(Image.open(p)).convert('RGB'))
    r = cv2.GaussianBlur(im[:, :, 0], (0, 0), 6)
    t, m = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    print(k, im.shape, 'otsu', t)
    np.save(f'closeup/{k}.npy', m > 0)
    v = cv2.cvtColor(255 - m, cv2.COLOR_GRAY2BGR)
    for x in range(0, v.shape[1], 100): v[:, x] = (200, 200, 255) if x % 500 else (0, 0, 255)
    for y in range(0, v.shape[0], 100): v[y, :] = (200, 200, 255) if y % 500 else (0, 0, 255)
    cv2.imwrite(f'closeup/{k}_bin.png', cv2.resize(v, None, fx=0.4, fy=0.4))
