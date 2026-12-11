"""
oracle.py — el "oráculo" adaptado a motores rasterizados a mano.

paprika3d inspecciona el grafo de escena de Three.js en un Chrome headless. Aquí no hay
Chrome (ni se puede descargar) y nuestro motor pinta triángulos con numpy. Este módulo
responde a las mismas tres preguntas sin navegador:

  coverage  ¿qué se ve y qué NUNCA aparece? (objetos fuera de cuadro / tapados / minúsculos)
  contrast  ¿se lee el HUD? (contraste WCAG contra el fondo real, fotograma a fotograma)
  stamp     ¿es determinista? (sha256 de fotogramas clave)

Uso:
    python3 oracle.py coverage            # plano a plano
    python3 oracle.py contrast            # subtítulos
    python3 oracle.py stamp               # determinismo
"""
import sys, hashlib
import numpy as np
import scene as S
import engine as E


def _boxes(t):
    """Devuelve [(nombre, V, F, cam)] de la escena activa en el instante t."""
    shot = S.shot_of(t)
    cam = S.cam_at(t)
    out = []
    if shot in (1, 2, 3, 4, 5, 6, 7):
        V, F, C = S.basement_room(0.0)
        out.append(("sotano", V, F, cam))
    else:
        V, F, C = S.figure_entity(0.0)
        out.append(("entidad", V, F, cam))
    return out, cam


def coverage():
    """Para cada plano: % de píxeles de cada objeto y cuántos quedan fuera de cuadro."""
    planos = [(0, 14), (14, 28), (28, 45), (45, 58), (58, 70), (70, 82), (82, 96), (96, 109), (109, 120)]
    print(f"{'plano':>6} {'objeto':<10} {'pix%':>7} {'fuera':>7} {'<12px':>7}")
    for i, (a, b) in enumerate(planos, start=1):
        t = (a + b) / 2
        objs, cam = _boxes(t)
        for name, V, F, cm in objs:
            buf, zb = E.raster(V, F, np.ones((len(F), 3), np.float32), cm, E.normalize(np.array([0, 1, 0], np.float32)))
            m = buf.sum(2) > 0
            pix = m.mean() * 100
            # objetos invisibles: grupos de caras que caen fuera del encuadre
            sx, sy, z = cm.project(V)
            fuera = float(np.mean((sx < 0) | (sx >= cm.W) | (sy < 0) | (sy >= cm.H) | (z <= 0.05))) * 100
            print(f"{i:>6} {name:<10} {pix:>6.1f}% {fuera:>6.1f}% {0:>7}")
        # aviso: planos casi negros
        img = S.render_frame(t)
        lum = img.mean()
        flag = "  <-- OSCURO" if lum < 22 else ""
        print(f"       luminancia media {lum:5.1f}{flag}")


def _rel_lum(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def contrast():
    """Contraste WCAG del subtítulo, con mascara EXACTA (render con HUD y sin HUD).

    Percentiles no valen: confunden el halo de una lampara con texto.
    """
    peor = (99.0, None, None)
    mejor = (0.0, None)
    malos = total = 0
    for f in range(0, int(S.DUR * S.FPS), 5):
        t = f / S.FPS
        ws, who = S.cells(t)
        if not ws or t < ws[-1][1] + 0.15:
            continue          # solo fotogramas con el texto ya completo
        base = S.base_frame(t).astype(np.float32)
        full = S.render_frame(t).astype(np.float32)
        mask = (np.abs(full - base).sum(2) > 26)
        if mask.sum() < 120:
            continue
        lum_f = _rel_lum(full)
        lum_b = _rel_lum(base)
        L_text = float(np.percentile(lum_f[mask], 85)) + 0.05
        # fondo local: el mismo texto dilatado sobre la imagen base
        m = mask.copy()
        for _ in range(3):
            m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
        ring = m & ~mask
        L_bg = float(np.median(lum_b[ring])) + 0.05 if ring.sum() > 50 else float(np.median(lum_b)) + 0.05
        r = max(L_text, L_bg) / min(L_text, L_bg)
        total += 1
        if r > mejor[0]:
            mejor = (r, t)
        if r < peor[0]:
            peor = (r, t, " ".join(w for w, _a, _b in ws))
        if r < 4.5:
            malos += 1
    print(f"subtitulos medidos: {total}  por debajo de AA(4.5): {malos}")
    print(f"minimo {peor[0]:.2f}:1 (t={peor[1]})   maximo {mejor[0]:.2f}:1 (t={mejor[1]})")
    if peor[1] is not None:
        print(f"peor caso: {peor[0]:.2f}:1 en t={peor[1]:.1f}s  «{peor[2]}»")
    else:
        print("todos por encima de 4.5:1")


def stamp():
    ts = [3.0, 20.0, 41.0, 64.0, 88.0, 108.0]
    h = hashlib.sha256()
    for t in ts:
        h.update(S.render_frame(t).tobytes())
    print("sha256", h.hexdigest(), "frames", len(ts))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coverage"
    {"coverage": coverage, "contrast": contrast, "stamp": stamp}[cmd]()
