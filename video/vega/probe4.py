import time, numpy as np, engine as E, render_pro as RP, people
from PIL import Image

W, H = 560, 640
LKEY = E.normalize(np.array([0.30, 0.55, 0.78], np.float32))

def go(name, parts, target, dist, fov=38, sy=None, W_=None, H_=None):
    global W, H
    if W_ : W = W_
    if H_ : H = H_
    V,F,C = people.flatten(parts)
    tp = np.array(target, np.float32)
    cp = np.array([tp[0], tp[1] if sy is None else sy, tp[2]+dist], np.float32)
    cam = E.Camera(cp, tp, fov=fov, W=W, H=H)
    t0=time.time()
    buf,_ = RP.raster_shaded(V,F,C,cam,key=LKEY,kc=(1.0,0.95,0.88),amb=0.16,fill=0.28,rim=0.10,spec=0.09,shin=20.0)
    dt=(time.time()-t0)*1000
    bg = np.linspace(0.05,0.12,H,dtype=np.float32)[:,None,None]*np.array([0.9,0.92,1.0],np.float32)
    buf = np.where((buf.sum(2)>1e-4)[...,None], buf, bg)
    buf = RP.bloom(buf,0.82,0.22,3)
    buf = E.vignette(buf,0.40); buf = E.grade(buf,1.05,1.0,(0.005,0.005,0.009))
    img = E.srgb(buf); print(f"{name} {dt:.0f} ms  {len(F)} tris")
    Image.fromarray(img).save(f"p4_{name}.png"); return img

a = go("face", people.head(0,0,0,1.0,skin="clara",hair="crop"), (0,0.0,0), 0.50, 34)
b = go("mum", people.head(0,0,0,1.0,skin="clara",hair="bob",hair_col=(0.19,0.10,0.055)), (0,0.0,0), 0.55, 34)
c = go("seated", people.person(0,0,0,seated=True,skin="media",shirt=(0.32,0.36,0.44)), (0,0.78,0), 2.9, 40, sy=1.22)
Image.fromarray(np.concatenate([a,b,c],1)).save("probe_D.png")
