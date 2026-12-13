import numpy as np, engine as E, render_pro as RP, house as HS, people as PP
from PIL import Image
W,H = 720, 404
LKEY = E.normalize(np.array([0.45,0.70,0.55],np.float32))

def shot(parts, campos, target, fov, name, amb=0.55, fill=0.30):
    V,F,C = PP.flatten(parts)
    cam = E.Camera(np.array(campos,np.float32), np.array(target,np.float32), fov=fov, W=W, H=H)
    buf,zb = RP.raster_shaded(V,F,C,cam,key=LKEY,amb=amb,fill=fill,rim=0.10,spec=0.05,kpower=0.75)
    img = E.srgb(np.clip(buf,0,1))
    Image.fromarray(img).save(f"t_{name}.png")
    print(name, len(F), "tris")

shot(HS.salon(), (-1.2,1.55,2.9), (0.6,1.0,-1.4), 52, "salon")
shot(HS.cocina(), (6.2,1.55,0.6), (4.6,0.95,-2.4), 55, "cocina")
shot(HS.pasillo(), (0.0,1.55,3.9), (0.0,1.3,7.4), 55, "pasillo")
shot(HS.sotano(), (0.0,-1.2,4.4), (0.0,-1.9,6.6), 52, "sotano")
