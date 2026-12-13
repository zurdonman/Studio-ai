"""Aplica el cacheo de plano completo (la sitcom es estatica; el pulso lo da la camara)."""
s = open("scene.py").read()

if "hand_held" not in s:
    s = s.replace('''def render_sala(kind, p, t, idx):''',
'''def hand_held(buf, t, amount=1.0):
    """Micro-movimiento de camara: 1 px de deriva. Lo unico que se mueve en un plano fijo."""
    dx = int(round(0.9 * amount * np.sin(t * 0.7 + 0.3)))
    dy = int(round(0.7 * amount * np.sin(t * 0.53 + 1.1)))
    if dx == 0 and dy == 0:
        return buf
    return np.roll(np.roll(buf, dy, 0), dx, 1)


_FULL = {}


def render_room_cached(kind, parts, cam_p, tgt, fov, light, t, idx, **kw):
    """Cachea el render completo del plano (estatico) y devuelve una copia."""
    key = (kind, idx, tuple(cam_p), tuple(tgt), fov)
    if key not in _FULL:
        V, F, C = PP.flatten(parts)
        cam = E.Camera(np.array(cam_p, np.float32), np.array(tgt, np.float32),
                       fov=fov, W=W, H=H)
        buf, zb = RP.raster_shaded(V, F, C, cam, key=light, **kw)
        _FULL[key] = (buf, cam, zb)
    buf, cam, zb = _FULL[key]
    return hand_held(buf, t), cam, zb


def render_sala(kind, p, t, idx):''')

# sala: usar el cache cuando ya existe
s = s.replace('''    parts = rooms + cast
    ck = ("sala", kind, idx, tuple(cam_p), tuple(tgt), fov)''',
'''    parts = rooms + cast
    ck = ("sala", kind, idx, tuple(cam_p), tuple(tgt), fov)
    if ck in _FULL:
        return hand_held(_FULL[ck][0], t), _FULL[ck][1], _FULL[ck][2]''')
s = s.replace('''    if kind in ("ventana_pov",):
        buf = night_window(buf, cam, t)
    _FULL[ck] = buf''',
'''    if kind in ("ventana_pov",):
        buf = night_window(buf, cam, t)
    _FULL[ck] = (buf.copy(), cam, zb)''')

# sotano / pasillo / escalera tambien cacheados
s = s.replace('''    # ---- SOTANO
    if kind in ("sot_wide", "sot_mesa", "sot_marta", "sot_silla", "sot_nico", "sot_final"):
        b, _, _ = render_sotano(kind, t)
        return finish(b, t, kind, exposure=0.92)''',
'''    # ---- SOTANO
    if kind in ("sot_wide", "sot_mesa", "sot_marta", "sot_silla", "sot_nico", "sot_final"):
        key = ("sot", kind, idx)
        if key not in _FULL:
            _FULL[key] = render_sotano(kind, t)[0]
        return finish(hand_held(_FULL[key], t, 0.8), t, kind, exposure=0.92)''')

s = s.replace('''    if kind in ("lore_cocina",):
        b, _, _ = render_room(CASA["cocina"]["parts"],
                              p["cam"], p["tgt"], p["fov"], COC_LIGHT, amb=0.46)''',
'''    if kind in ("lore_cocina",):
        b, _, _ = render_room_cached("cocina", CASA["cocina"]["parts"],
                                     p["cam"], p["tgt"], p["fov"], COC_LIGHT, t, idx,
                                     amb=0.46)''')

s = s.replace('''    if kind in ("lore_pasillo", "pasadizo"):
        parts = CASA["pasillo"]["parts"]
        if kind == "pasadizo":
            parts = parts + CASA["cast_pasillo"]
        b, _, _ = render_room(parts, p.get("cam", (0.0, 1.58, 4.05)),
                              p.get("tgt", (0.0, 1.25, 7.5)), p.get("fov", 56),
                              PAS_LIGHT, amb=0.40)''',
'''    if kind in ("lore_pasillo", "pasadizo"):
        parts = CASA["pasillo"]["parts"]
        if kind == "pasadizo":
            parts = parts + CASA["cast_pasillo"]
        b, _, _ = render_room_cached(kind, parts, p.get("cam", (0.0, 1.58, 4.05)),
                                     p.get("tgt", (0.0, 1.25, 7.5)), p.get("fov", 56),
                                     PAS_LIGHT, t, idx, amb=0.40)''')

s = s.replace('''    if kind == "escalera":
        parts = CASA["pasillo"]["parts"] + CASA["cast_escalera"]
        b, _, _ = render_room(parts, (0.0, 1.55, 5.0), (0.0, 1.1, 7.5), 52, PAS_LIGHT,
                              amb=0.34)''',
'''    if kind == "escalera":
        parts = CASA["pasillo"]["parts"] + CASA["cast_escalera"]
        b, _, _ = render_room_cached("escalera", parts, (0.0, 1.55, 5.0), (0.0, 1.1, 7.5),
                                     52, PAS_LIGHT, t, idx, amb=0.34)''')

open("scene.py", "w").write(s)
print("cache aplicado:", "_FULL" in s, "hand_held" in s)
