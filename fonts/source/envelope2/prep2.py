from PIL import Image, ImageOps
import numpy as np, cv2
im = ImageOps.exif_transpose(Image.open('envelope2.jpg')).convert('RGB')
a = np.array(im); print(a.shape)
# ink is dark blue on kraft: use min channel-ish darkness
g = a[:,:,0].astype(np.float32)  # red channel: blue ink is very dark in red, kraft is bright
crop = g[int(a.shape[0]*0.25):int(a.shape[0]*0.92), int(a.shape[1]*0.06):int(a.shape[1]*0.95)].astype(np.uint8)
blur = cv2.GaussianBlur(crop,(5,5),0)
th = cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,81,30)
th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(th)
keep = np.zeros_like(th)
vis = cv2.cvtColor(255-th, cv2.COLOR_GRAY2BGR)
for i in range(1,n):
    x,y,w,h,ar = st[i]
    if ar < 400: continue
    keep[lab==i]=255
    cv2.rectangle(vis,(x,y),(x+w,y+h),(0,0,255),2)
    cv2.putText(vis,str(i),(x,y+20),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),2)
    print(i,x,y,w,h,ar)
np.save('e2/clean.npy',keep); np.save('e2/lab.npy',lab)
cv2.imwrite('e2/cc.png', cv2.resize(vis,None,fx=0.6,fy=0.6))
