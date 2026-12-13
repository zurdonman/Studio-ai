import time, numpy as np, engine as E, render_pro as RP, glb
from PIL import Image

W, H = 560, 620
m = glb.load("models/LeePerrySmith.glb")[0]
V = m["V"]; F = m["F"]; UV = m["UV"]
# normalizar: alto de cabeza 0.235 m, centro en el origen
V = V / 34.0
# sin voltear: el escaneo ya viene Y-up
col = np.asarray(Image.open("models/Map-COL.jpg").convert("RGB").resize((1024, 1024)), np.float32)/255.0
VC = glb.sample_tex(col, UV)
print("VC", VC.shape, VC.min(), VC.max())
LKEY = E.normalize(np.array([0.35, 0.55, 0.75], np.float32))

def go(name, yaw, dist=0.62, fov=38):
    R = E.rot_y(yaw)
    Vr = V @ R.T
    cam = E.Camera(np.array([0.0, 0.0, dist], np.float32), np.array([0,0.01,0], np.float32), fov=fov, W=W, H=H)
    t0=time.time()
    buf,_ = RP.raster_shaded(Vr, F, VC, cam, key=LKEY, kc=(1.0,0.95,0.88), amb=0.16, fill=0.26,
                             rim=0.10, spec=0.10, shin=22.0, VCOL=VC)
    dt=(time.time()-t0)*1000
    bg = np.linspace(0.04,0.13,H,dtype=np.float32)[:,None,None]*np.array([0.85,0.9,1.0],np.float32)
    buf = np.where((buf.sum(2)>1e-4)[...,None], buf, bg)
    buf = RP.bloom(buf, 0.8, 0.25, 3)
    buf = E.vignette(buf,0.42); buf = E.grade(buf,1.05,1.0,(0.004,0.004,0.008))
    img = E.srgb(buf)
    print(f"{name} {dt:.0f} ms")
    Image.fromarray(img).save(f"p3_{name}.png")
    return img

a=go("front", 0.0); b=go("three", 0.55); c=go("profile", 1.45)
Image.fromarray(np.concatenate([a,b,c],1)).save("probe_C.png")
