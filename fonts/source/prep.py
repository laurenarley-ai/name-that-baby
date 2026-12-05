from PIL import Image, ImageOps
import numpy as np, cv2
im = ImageOps.exif_transpose(Image.open('envelope.jpg')).convert('L')
print(im.size)
a = np.array(im)
crop = a[int(a.shape[0]*0.42):int(a.shape[0]*0.86), int(a.shape[1]*0.1):int(a.shape[1]*0.85)]
blur = cv2.GaussianBlur(crop,(5,5),0)
th = cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,61,25)
th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
cv2.imwrite('bin.png', 255-th)
np.save('bin.npy', th)
