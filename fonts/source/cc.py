import numpy as np, cv2
th = np.load('bin.npy')
th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(th)
keep = np.zeros_like(th)
vis = cv2.cvtColor(255-th, cv2.COLOR_GRAY2BGR)
comps=[]
for i in range(1,n):
    x,y,w,h,a = st[i]
    if a < 120: continue
    keep[lab==i]=255
    comps.append((i,x,y,w,h,a))
    cv2.rectangle(vis,(x,y),(x+w,y+h),(0,0,255),1)
    cv2.putText(vis,str(i),(x,y+12),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,0,0),1)
np.save('clean.npy', keep); np.save('lab.npy', lab)
cv2.imwrite('cc.png', vis)
for c in comps: print(c)
