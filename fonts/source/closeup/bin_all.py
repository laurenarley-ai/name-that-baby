import numpy as np, cv2
from PIL import Image, ImageOps
D = '/tmp/claude-0/-home-user-name-that-baby/10bcf3fa-bfe2-5d3e-949d-59a960233a16/images/'
tiles = []
for i in range(3, 15):
    im = np.array(ImageOps.exif_transpose(Image.open(f'{D}{i}.jpg')).convert('RGB'))
    r = cv2.GaussianBlur(im[:, :, 0], (0, 0), 6)
    # adaptive to handle shading / vignetting in some shots
    m = cv2.adaptiveThreshold(r, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 401, 18)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    np.save(f'closeup/p{i}.npy', m > 0)
    v = cv2.cvtColor(255 - m, cv2.COLOR_GRAY2BGR)
    for x in range(0, v.shape[1], 100): v[:, x] = (0, 0, 255) if x % 500 == 0 else (190, 190, 255)
    for y in range(0, v.shape[0], 100): v[y, :] = (0, 0, 255) if y % 500 == 0 else (190, 190, 255)
    v = cv2.resize(v, (450, 600), interpolation=cv2.INTER_AREA)
    cv2.putText(v, str(i), (8, 40), 0, 1.3, (255, 0, 0), 3)
    tiles.append(cv2.copyMakeBorder(v, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(80, 80, 80)))
for k in range(3):
    cv2.imwrite(f'closeup/sheet{k}.png', np.hstack(tiles[k*4:(k+1)*4]))
