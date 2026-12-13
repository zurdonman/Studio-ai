"""Genera subs.json: (t0, dur, texto, quien) por frase, alineado con las voces."""
import json

SEGS = json.load(open("audio/segs.json"))

TXT = {
"narrador": "Esta es la casa de los Vega... Tres dormitorios, un jardín pequeño y una familia absolutamente normal... Está Marta, que dirige la familia como quien dirige un aeropuerto... Está Iván, que todavía cree que arregla las cosas... Está Lucía, dieciséis años, que no le importa nada... Y está Nico, doce, que lo oye todo... Todos los martes cenan juntos, aunque todavía no saben por qué",
"marta": "La pizza está tibia porque has tardado once minutos... No, no está fría. Está tibia. Es distinto... Iván, cariño, la abuela ha vuelto a llamar... Dice que hoy no viene... Ha dicho, y cito... no vengo... Vale... Lucía, el móvil en la mesa no... Lucía... Lucía... Se llama... se llama...",
"ivan": "¡Llego, llego! Venía por el puente y había un camión... No, no he comprado el pan. El pan no estaba en la lista... La lista tenía... bueno, la lista la tenía tú... Yo lo del wifi lo he mirado, ¿eh?... El router está caliente. Eso significa que funciona... Es ciencia",
"lucia": "Vale. Vale, mamá, ya lo dejo... Oye, hay un hombre en el jardín... Detrás del árbol... No, no está mirando la casa. Está mirando... la ventana... Sí, mamá, ya sé que son las ocho. Está oscuro a las ocho",
"nico": "Mamá... El sótano está encendido otra vez... Ya sé que no tenemos sótano... Por eso lo digo",
"tv": "Última hora... Los técnicos del ayuntamiento confirman que bajo las viviendas de esta calle no figura ningún sótano, buhardilla ni planta inferior... Repetimos... Bajo esta casa no hay nada",
}

# (fichero, indice_seg_inicio, indice_seg_fin, t0, quien)
PLACE = [
    ("narrador", 0, 99, 0.40, "narrador"),
    ("ivan", 0, 2, 30.60, "ivan"),
    ("marta", 0, 5, 40.00, "marta"),
    ("marta", 5, 9, 50.50, "marta"),
    ("nico", 0, 2, 60.00, "nico"),
    ("lucia", 0, 4, 70.50, "lucia"),
    ("marta", 9, 13, 82.00, "marta"),
    ("tv", 0, 99, 96.00, "tv"),
    ("nico", 2, 99, 106.00, "nico"),
    ("ivan", 0, 2, 117.00, "ivan"),
    ("marta", 13, 99, 138.00, "marta"),
    ("lucia", 4, 99, 148.00, "lucia"),
]

out = []
for f, s0, s1, t0, who in PLACE:
    segs = SEGS[f][s0:s1]
    if not segs:
        continue
    span0 = segs[0][0]
    span1 = segs[-1][0] + segs[-1][1]
    frases = [p.strip() for p in TXT[f].split("...") if p.strip()]
    # reparto: cada frase ocupa un tramo proporcional a su longitud
    if who == "narrador":
        frases = frases
    total_chars = sum(len(x) for x in frases)
    cur = span0
    for fr in frases:
        d = (span1 - span0) * len(fr) / total_chars
        out.append([round(t0 + cur, 2), round(d, 2), fr, who])
        cur += d

json.dump(out, open("subs.json", "w"), ensure_ascii=False, indent=0)
print(len(out), "subtitulos")
for x in out[:4] + out[-3:]:
    print(f"  {x[0]:6.1f} +{x[1]:5.2f}  [{x[3]}] {x[2][:52]}")
