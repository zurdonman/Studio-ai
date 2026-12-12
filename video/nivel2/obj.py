"""
Carga un .obj exportado por sculta-3d y lo triangula para el rasterizador numpy.

Por qué existe: `sculta-3d` modela con booleanos, barridos y superficies de revolucion
(cosas que a mano en `engine.py` son inviables), pero no anima. Este puente convierte
su `.obj` en (V, F) listos para `E.raster`, asi que el atrezo se modela con sculta y
se anima/ilumina con nuestro motor.

Uso:
    from obj import load_obj
    V, F, groups = load_obj("sotano.obj")          # groups: dict nombre -> (i0, i1)
"""
import numpy as np


def load_obj(path):
    V, groups, faces, gidx, cur = [], {}, [], [], None
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("o "):
                cur = line.split(None, 1)[1].strip()
                groups[cur] = [len(V), len(V)]
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(V) + i)
                # abanico (n-gono -> triangulos)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
                    gidx.append(cur)          # el grupo se guarda POR CARA
                if cur:
                    groups[cur][1] = max(groups[cur][1], len(V))
    V = np.asarray(V, np.float32)
    F = np.asarray(faces, np.int32)
    return V, F, gidx, {k: tuple(v) for k, v in groups.items()}


if __name__ == "__main__":
    import sys
    V, F, g = load_obj(sys.argv[1] if len(sys.argv) > 1 else "sotano.obj")
    print(f"{len(V)} vertices, {len(F)} triangulos, {len(g)} grupos")
    for k, (a, b) in g.items():
        print(f"  {k}: {b - a} vertices")
