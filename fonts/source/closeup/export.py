import numpy as np, cv2, os, shutil
names = {}
for ch in 'adefilnotuyz':
    names[ch] = 'closeup/A_style1.npy' if ch == 'a' else 'closeup/E_style1.npy' if ch == 'e' else f'closeup/glyph_{ch}.npy'
for ch in 'BLM': names[ch] = f'closeup/glyph_{ch}_cap.npy'
os.makedirs('letters', exist_ok=True)
for ch, f in names.items():
    m = np.load(f); ys, xs = np.where(m); pad = 40
    m = m[max(0, ys.min()-pad):ys.max()+pad, max(0, xs.min()-pad):xs.max()+pad]
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
    rgba = np.zeros(m.shape + (4,), np.uint8); rgba[..., 3] = (a * 255).astype(np.uint8)
    fn = f'letters/script-{ch.lower()}' + ('-capital' if ch.isupper() else '') + '.png'
    cv2.imwrite(fn, rgba)
print(len(names), 'letters')
