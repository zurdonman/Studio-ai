import time, numpy as np, engine as E, render_pro as RP
from PIL import Image
import face

W, H = 640, 640
LKEY = E.normalize(np.array([0.38, 0.50, 0.78], np.float32))

def go(name, dist, fov, yaw=0.0, sy=1.60):
    parts = face.head(0, 1.60, 0, 1.0, yaw=yaw)
    Vs=[];Fs=[];Cs=[];off=0
    for V,F,C in parts:
        Vs.append(V); Fs.append(F+off); Cs.append(C); off+=len(V)
    V=np.vstack(Vs); F=np.vstack(Fs); C=np.vstack(Cs)
    cam = E.Camera(np.array([0.0, sy, dist], np.float32), np.array([0.0, 1.60, 0.0], np.float32), fov=fov, W=W, H=H)
    t0=time.time()
    buf,_ = RP.raster_shaded(V,F,C,cam,key=LKEY,kc=(1.0,0.95,0.88),amb=0.13,fill=0.30,rim=0.16,spec=0.16,shin=30.0)
    dt=(time.time()-t0)*1000
    bg = np.linspace(0.03,0.10,H,dtype=np.float32)[:,None,None]*np.array([0.9,0.95,1.05],np.float32)
    buf = np.where((buf.sum(2)>1e-4)[...,None], buf, bg)
    buf = RP.lens(buf, 0.35)
    buf = E.vignette(buf,0.35); buf = E.grade(buf,1.06,1.02,(0.004,0.004,0.007))
    img = E.srgb(buf)
    print(f"{name} {dt:.0f} ms {len(F)} tris")
    Image.fromarray(img).save(f"p2_{name}.png")
    return img

a=go("front", 0.55, 40)
b=go("three", 0.55, 40, yaw=0.62)
c=go("profile", 0.55, 40, yaw=1.42)
Image.fromarray(np.concatenate([a,b,c],1)).save("probe_B.png")
