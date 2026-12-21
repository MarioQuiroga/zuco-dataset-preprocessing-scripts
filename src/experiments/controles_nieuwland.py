"""
Experimento 7: dos controles sobre el resultado del experimento 6.

Usa los resúmenes que ya bajó prueba_nieuwland.py (data/nieuwland); no descarga nada.

1. Preguntas de comprensión. Las mismas 21 oraciones tienen pregunta en las dos listas.
   Responder (apretar un botón, parpadear) puede dejar una huella en la oración que se lee
   después, igual para todos. Se sacan, persona por persona, las oraciones que leyó justo
   después de una pregunta.
2. Laboratorio. Un grupo sale siempre de Bristol y el otro de York: distinto equipo,
   distintas personas, distinta sala.

Se informan cuatro versiones, todas con el EEG limpio del experimento 6:
- todo:                 lo mismo que el experimento 6, para comparar
- sin_pregunta:         sin las oraciones que siguen a una pregunta
- entre_labs:           Bristol contra York
- entre_labs_sin_preg:  las dos cosas juntas

Regla fijada antes de correr: el resultado se sostiene si sin_pregunta, entre_labs y
entre_labs_sin_preg llegan, cada uno, a 65 % de acierto por pares y p < 0,01 con 20
lectores por grupo. Si alguno no pasa, el resultado del experimento 6 queda en duda.

Uso
    python src/experiments/controles_nieuwland.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import prueba_desempate as D
import prueba_nieuwland as N

# Ítems con pregunta de comprensión: iguales en las dos listas (events.tsv de NEMAR).
CON_PREGUNTA = {2, 5, 8, 11, 14, 20, 24, 29, 36, 43, 47, 51, 54, 57, 58, 63, 64, 65, 70, 74, 79}


def despues_de_pregunta(carpeta, oracion_de_item):
    """Para cada persona, las oraciones (índice de armar) que leyó justo después de una pregunta."""
    sal = []
    for s, *_ in N.PERSONAS:
        with np.load(carpeta / f"{s}.npz") as z:
            item, orden = z["item"], z["orden"]
        por_orden = dict(zip(orden, item))
        sal.append({oracion_de_item[por_orden[o + 1]] for o, it in por_orden.items()
                    if it in CON_PREGUNTA and o + 1 in por_orden})
    return sal


def evaluar_grupos(R, A_de, B_de, n, sorteos, oracion, posicion, vecinos, rng):
    r = []
    for _ in range(sorteos):
        A = rng.choice(A_de, n, replace=False)
        B = rng.choice(B_de, n, replace=False)
        r.append(D.por_oracion(R, A, B, oracion, posicion, vecinos))
    return np.nanmean(np.array(r), axis=0)


def analizar(X, oracion, posicion, palabras, despues, a, avisar=print):
    S = len(X)
    labs = np.array([s.startswith("sub-bris") for s, *_ in N.PERSONAS])
    bris, york = np.flatnonzero(labs), np.flatnonzero(~labs)
    sin = X.copy()
    for s, oraciones in enumerate(despues):
        sin[s, np.isin(oracion, list(oraciones))] = np.nan

    lugar = N.una_por_valor(posicion, 15)
    largo = np.hstack([N.una_por_valor(N.letras(palabras, oracion, k), 10) for k in N.VECINAS])
    M = np.c_[lugar, largo]
    n, previa = N.letras(palabras, oracion), N.letras(palabras, oracion, -1)
    limpio = {"con": N.descontar(X, M), "sin": N.descontar(sin, M)}
    todos = np.arange(S)
    mezcla = lambda k, rng: (lambda p: (p[:k], p[k:2 * k]))(rng.permutation(S))
    versiones = {
        "todo": ("con", None),
        "sin_pregunta": ("sin", None),
        "entre_labs": ("con", (bris, york)),
        "entre_labs_sin_preg": ("sin", (bris, york)),
    }
    maximo = min(len(bris), len(york), S // 2)
    tam = sorted({k for k in (1, 2, 4, 8, 12, 16) if k < maximo} | {maximo})

    def medir(R, grupos, k, sorteos, rng):
        if grupos is None:
            r = [D.por_oracion(R, *mezcla(k, rng), oracion, posicion, a.vecinos)
                 for _ in range(sorteos)]
            return np.nanmean(np.array(r), axis=0)
        return evaluar_grupos(R, *grupos, k, sorteos, oracion, posicion, a.vecinos, rng)

    filas = []
    for v, (cual, grupos) in versiones.items():
        R = limpio[cual]
        rng = np.random.default_rng(a.semilla)
        for k in tam:
            pares, top = medir(R, grupos, k, a.sorteos, rng)
            filas.append(dict(version=v, lectores=k, pares=np.nanmean(pares), top1=np.nanmean(top),
                              oraciones=int(np.isfinite(pares).sum())))
        ult = filas[-1]
        nulos = {"corrido": [], "mismo_largo": []}
        for i in range(a.permutaciones):
            for nombre, Z in (("corrido", N.corrido(R, oracion, posicion, rng)),
                              ("mismo_largo", N.mismo_largo(R, n, previa, rng))):
                x = medir(Z, grupos, maximo, a.sorteos_azar, rng)
                nulos[nombre].append(np.nanmean(x[0]))
            if (i + 1) % 50 == 0:
                avisar(f"   {v}: azar {i + 1} de {a.permutaciones}")
        for nombre, z in nulos.items():
            z = np.array(z)
            ult[f"azar_{nombre}"] = z.mean()
            ult[f"azar_{nombre}_p95"] = np.quantile(z, .95)
            ult[f"p_{nombre}"] = (1 + (z >= ult["pares"]).sum()) / (1 + len(z))
        ult["p"] = max(ult["p_corrido"], ult["p_mismo_largo"])
    return pd.DataFrame(filas)


def grafico(res, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    estilos = {"todo": ("Todo (experimento 6)", "#9aa5b1", "s"),
               "sin_pregunta": ("Sin oraciones después de pregunta", "#1f6feb", "o"),
               "entre_labs": ("Bristol contra York", "#d97706", "^"),
               "entre_labs_sin_preg": ("Las dos cosas", "#7c3aed", "D")}
    for v, (etq, color, marca) in estilos.items():
        d = res[res.version == v]
        ax.plot(d.lectores, 100 * d.pares, marker=marca, color=color, label=etq)
    ax.axhline(50, color="black", ls="--", lw=1, label="Azar")
    ax.axhline(N.MINIMO, color="#d97706", ls=":", lw=1.5, label="Mínimo fijado")
    ax.set_xticks(sorted(res.lectores.unique()))
    ax.set_xlabel("Lectores combinados en cada grupo")
    ax.set_ylabel("Acierto por pares (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def opciones(args=None):
    ap = argparse.ArgumentParser(description="Controles del experimento 6.")
    ap.add_argument("--datos", type=Path, default=Path("data/nieuwland"))
    ap.add_argument("--vecinos", type=int, default=10)
    ap.add_argument("--sorteos", type=int, default=60)
    ap.add_argument("--sorteos-azar", type=int, default=10)
    ap.add_argument("--permutaciones", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("resultados/controles_nieuwland"))
    return ap.parse_args(args)


def main():
    a = opciones()
    falta = [s for s, *_ in N.PERSONAS if not (a.datos / f"{s}.npz").exists()]
    if falta:
        raise SystemExit(f"Faltan {len(falta)} resúmenes en {a.datos}. Corré antes prueba_nieuwland.py.")
    X, oracion, posicion, palabras = N.armar(a.datos)
    oracion_de_item = indice_items(a.datos)
    despues = despues_de_pregunta(a.datos, oracion_de_item)
    print(f"{len(X)} lectores, {oracion.max() + 1} oraciones. Después de una pregunta: "
          f"{np.mean([len(d) for d in despues]):.0f} oraciones por persona, en promedio")
    res = analizar(X, oracion, posicion, palabras, despues, a)
    a.salida.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.salida / "resultados.csv", index=False)
    grafico(res, a.salida / "curva.png")

    orden = ["todo", "sin_pregunta", "entre_labs", "entre_labs_sin_preg"]
    print("\nAcierto por pares (azar 50 %), según lectores por grupo:")
    print((100 * res.pivot(index="lectores", columns="version", values="pares"))[orden].round(1).to_string())
    print("\nCon 20 lectores por grupo:")
    fin = res[res.p.notna()].set_index("version")
    for v in orden:
        f = fin.loc[v]
        print(f"   {v:20s} {100 * f.pares:.1f} % | top-1 {100 * f.top1:.1f} % | {f.oraciones} oraciones | "
              f"corrido {100 * f.azar_corrido:.1f} % | mismo largo {100 * f.azar_mismo_largo:.1f} %, "
              f"hasta {100 * f.azar_mismo_largo_p95:.1f} % | p = {f.p:.3f}")
    pasa = [v for v in orden[1:] if fin.loc[v, "p"] < 0.01 and 100 * fin.loc[v, "pares"] >= N.MINIMO]
    if len(pasa) == 3:
        print("\n=> SE SOSTIENE: pasa los tres controles.")
    else:
        print(f"\n=> EN DUDA: no pasan {', '.join(v for v in orden[1:] if v not in pasa)}.")
    print(f"\nGuardado en {a.salida}/: resultados.csv y curva.png")


def indice_items(carpeta):
    """Ítem -> índice de oración, con el mismo orden que usa prueba_nieuwland.armar."""
    orden = {}
    for s, *_ in N.PERSONAS:
        with np.load(carpeta / f"{s}.npz") as z:
            for it, o in zip(z["item"], z["orden"]):
                orden.setdefault(it, []).append(o)
    items = sorted(orden, key=lambda it: np.median(orden[it]))
    return {int(it): i for i, it in enumerate(items)}


if __name__ == "__main__":
    main()
