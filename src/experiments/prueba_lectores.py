"""
Prueba chica: ¿combinar lectores ayuda a reconocer qué oración estaban leyendo?

Idea
----
1. Para cada lector y cada oración se arma una "firma": el promedio de la potencia
   EEG de todas las palabras de esa oración.
2. Se sortean dos grupos de lectores SIN personas en común (A y B) y se promedia la
   firma de cada grupo.
3. Con la firma de A se busca la misma oración en B. El azar es conocido.
4. Se repite con 1, 2, 4, 8... lectores por grupo. Si hay señal compartida, la curva sube.

No se entrena ningún modelo.

Controles
---------
- Solo compiten oraciones vecinas en el orden de la sesión, y se resta la tendencia
  lenta: en ZuCo todos leyeron en el mismo orden, así que el cansancio o el secado del
  gel podrían delatar el momento de la sesión en lugar de la oración.
- "eeg_limpio" descuenta, lector por lector, lo que se explica por el largo de la
  oración, el largo de las palabras y los tiempos de lectura, propios y del grupo.
- "mirada_y_texto" hace la misma búsqueda usando solo esas variables, sin EEG.
- Lo que la mirada mide con error (la dificultad del texto) no se puede descontar del
  todo. En datos simulados sin señal propia de la oración, ese resto llegó a ~54 %. Por eso
  se pide un mínimo de 58 % para decir que hay señal (--minimo).
- El azar se mide desfasando las oraciones de cada lector (--permutaciones).

Uso
---
    python src/experiments/bajar_zuco.py                                    # baja los datos
    python src/experiments/prueba_lectores.py --resumen data/zuco_palabras
    python src/experiments/prueba_lectores.py --csv data/matfiles_csv       # si ya los tenés
    python src/experiments/prueba_lectores.py --mat data/Matlabfiles

Necesita numpy, pandas y matplotlib (y h5py para --mat).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

BANDAS = ["ALPHA", "BETA", "GAMMA", "THETA"]
LETRA = {"ALPHA": "a", "BETA": "b", "GAMMA": "g", "THETA": "t"}
# Cada banda trae 306 columnas: 105 canales + 48 diferencias + 105 canales + 48 diferencias.
# Se usan solo los canales.
COLS_CANALES = list(range(0, 105)) + list(range(153, 258))
MIRADA = ["FFD", "GD", "TRT", "nFix"]
N_EEG = len(BANDAS) * len(COLS_CANALES)


# ---------------------------------------------------------------- lectura de datos

def sujeto_y_tarea(nombre):
    m = re.search(r"results([A-Za-z]+)_(NR|TSR|SR)", nombre)
    return (m.group(1), m.group(2)) if m else (None, None)


def resumir_oracion(eeg, mirada, palabras):
    """Firma EEG + variables de control de una oración para un lector."""
    largo = np.mean([len(re.sub(r"\W", "", p)) for p in palabras])
    control = np.r_[np.nanmean(mirada, axis=0), len(palabras), largo]
    return np.nanmean(eeg, axis=0), control


def leer_csv(ruta):
    """Devuelve [({posición: palabra}, firma, control)] en orden de lectura.

    El CSV no guarda el número de oración. Se reconstruye con word_idx, que vuelve a
    empezar en cada oración.
    """
    cols = [f"{b}_EEG_{i}" for b in BANDAS for i in COLS_CANALES]
    df = pd.read_csv(ruta, usecols=cols + MIRADA + ["word_idx", "word"],
                     dtype={"word": str}, keep_default_na=True)
    num = df[cols + MIRADA + ["word_idx"]].apply(pd.to_numeric, errors="coerce")
    df = pd.concat([num, df["word"].fillna("nan")], axis=1)
    df = df[df["word_idx"].notna()]
    corte = df["word_idx"].diff().fillna(-1) <= 0
    salida = []
    for _, g in df.groupby(corte.cumsum().to_numpy(), sort=True):
        if len(g) < 3:
            continue
        pos = dict(zip(g["word_idx"].astype(int), g["word"]))
        firma, control = resumir_oracion(
            g[cols].to_numpy(float), g[MIRADA].to_numpy(float), g["word"].tolist())
        salida.append((pos, firma, control))
    return salida


def palabras_mat(ruta):
    """Extrae de un .mat original las palabras fijadas, con su EEG y su mirada."""
    import h5py

    def valor(f, ref):
        d = f[ref]
        return np.asarray(d).ravel() if d.ndim == 2 else None

    d = {k: [] for k in ("oracion", "posicion", "palabra", "eeg", "mirada")}
    with h5py.File(ruta, "r") as f:
        datos = f["sentenceData"]
        for i in range(len(datos["word"])):
            w = f[datos["word"][i][0]]
            if not isinstance(w, h5py.Group) or "FFD_a1" not in w:
                continue
            for j in range(len(w["content"])):
                partes = [valor(f, w[f"FFD_{LETRA[b]}{k}"][j][0]) for b in BANDAS for k in (1, 2)]
                if any(p is None or len(p) != 105 for p in partes):
                    continue
                ojos = [valor(f, w[c][j][0]) for c in ("FFD", "GD", "TRT", "nFixations")]
                d["oracion"].append(i)
                d["posicion"].append(j)
                d["palabra"].append("".join(chr(c[0]) for c in f[w["content"][j][0]]))
                d["eeg"].append(np.concatenate(partes))
                d["mirada"].append([np.nan if o is None else float(o[0]) for o in ojos])
    return {"oracion": np.array(d["oracion"], int), "posicion": np.array(d["posicion"], int),
            "palabra": np.array(d["palabra"], str), "eeg": np.array(d["eeg"], np.float32),
            "mirada": np.array(d["mirada"], np.float32)}


def agrupar(d):
    """Pasa de palabras a oraciones: [({posición: palabra}, firma, control)]."""
    salida = []
    for i in np.unique(d["oracion"]):
        m = d["oracion"] == i
        if m.sum() < 3:
            continue
        palabras = d["palabra"][m].tolist()
        firma, control = resumir_oracion(d["eeg"][m].astype(float),
                                         d["mirada"][m].astype(float), palabras)
        salida.append((dict(zip(d["posicion"][m].tolist(), palabras)), firma, control))
    return salida


def leer_mat(ruta):
    return agrupar(palabras_mat(ruta))


def leer_resumen(ruta):
    with np.load(ruta) as z:
        return agrupar({k: z[k] for k in z.files})


def alinear(lectores):
    """Reconoce la misma oración entre lectores comparando palabra y posición.

    Devuelve EEG [lector, oración, feature], control [lector, oración, variable] y
    las palabras de cada oración, en el orden de la sesión.
    """
    refs = []
    _asignar(lectores, refs)                       # 1.ª pasada: descubrir las oraciones
    asignadas = _asignar(lectores, refs)           # 2.ª pasada: con los textos completos
    orden = [[] for _ in refs]
    for segmentos, mapa in zip(lectores, asignadas):
        for k, r in mapa.items():
            orden[r].append(k / max(1, len(segmentos) - 1))
    nuevo = [int(r) for r in np.argsort([np.median(o) if o else np.inf for o in orden]) if orden[r]]
    lugar = {r: i for i, r in enumerate(nuevo)}
    S, O = len(lectores), len(nuevo)
    eeg = np.full((S, O, N_EEG), np.nan, np.float32)
    ctl = np.full((S, O, len(MIRADA) + 2), np.nan, np.float32)
    for s, segmentos in enumerate(lectores):
        for k, (_, firma, control) in enumerate(segmentos):
            eeg[s, lugar[asignadas[s][k]]] = firma
            ctl[s, lugar[asignadas[s][k]]] = control
    palabras = [[refs[r][p] for p in sorted(refs[r])] for r in nuevo]
    return eeg, ctl, palabras


def _asignar(lectores, refs):
    asignadas = []
    for segmentos in lectores:
        usados, mapa = set(), {}
        for k, (pos, _, _) in enumerate(segmentos):
            mejor, puntaje = None, 0
            for r, ref in enumerate(refs):
                if r in usados:
                    continue
                comunes = pos.keys() & ref.keys()
                iguales = sum(pos[p] == ref[p] for p in comunes)
                if iguales >= 3 and iguales >= 0.8 * len(comunes) and iguales > puntaje:
                    mejor, puntaje = r, iguales
            if mejor is None:
                refs.append({})
                mejor = len(refs) - 1
            usados.add(mejor)
            for p, t in pos.items():
                refs[mejor].setdefault(p, t)
            mapa[k] = mejor
        asignadas.append(mapa)
    return asignadas


# ---------------------------------------------------------------- preparación de señales

def zscore(x):
    """Normaliza cada variable dentro de un lector y recorta valores extremos."""
    med = np.nanmean(x, axis=0)
    de = np.nanstd(x, axis=0)
    de[~(de > 0)] = np.nan
    return np.clip((x - med) / de, -5, 5)


def quitar_tendencia(x, ventana):
    """Resta el promedio de las oraciones vecinas (deriva lenta de la sesión)."""
    media = pd.DataFrame(x).rolling(2 * ventana + 1, center=True, min_periods=3).mean()
    return x - media.to_numpy()


def descontar(x, control):
    """Saca de x lo que se predice linealmente con las variables de control."""
    ok = np.isfinite(control).all(axis=1) & np.isfinite(x).any(axis=1)
    salida = np.full_like(x, np.nan)
    if ok.sum() <= control.shape[1] + 2:
        return salida
    M = np.c_[np.ones(ok.sum()), control[ok]]
    Y = np.nan_to_num(x[ok])
    coef, *_ = np.linalg.lstsq(M, Y, rcond=None)
    salida[ok] = Y - M @ coef
    return salida


def del_texto(palabras):
    """Variables que dependen solo del texto: cantidad de palabras y largo medio."""
    largos = [[len(re.sub(r"\W", "", p)) for p in o] for o in palabras]
    return np.array([[len(x), np.log(len(x)), np.mean(x)] for x in largos])


def preparar(eeg, ctl, texto, ventana):
    """Arma las tres versiones que se comparan.

    Para limpiar no alcanza con las variables de cada lector: miden con error lo que es
    común a todos (por ejemplo el largo de la oración), y ese resto reaparece al
    promediar. Por eso se descuentan también el texto completo y el promedio de la
    mirada entre lectores.
    """
    crudo, limpio, mirada = [], [], []
    with np.errstate(all="ignore"):
        comun = np.nanmean([zscore(c.astype(float)) for c in ctl], axis=0)
    comun = zscore(np.c_[texto, comun])
    comun = np.c_[comun, comun ** 2]
    for s in range(len(eeg)):
        falta = ~np.isfinite(eeg[s]).any(axis=1)
        c = quitar_tendencia(zscore(ctl[s].astype(float)), ventana)
        e = quitar_tendencia(zscore(eeg[s].astype(float)), ventana)
        g = quitar_tendencia(np.where(falta[:, None], np.nan, comun), ventana)
        crudo.append(e)
        limpio.append(zscore(descontar(e, np.c_[c, g])))
        mirada.append(c)
    return {"eeg_crudo": np.array(crudo), "eeg_limpio": np.array(limpio),
            "mirada_y_texto": np.array(mirada)}


# ---------------------------------------------------------------- evaluación

def promedio_grupo(x, grupo):
    sub = x[grupo]
    hay = np.isfinite(sub)
    n = hay.sum(axis=0)
    suma = np.where(hay, sub, 0).sum(axis=0)
    m = np.where(n > 0, suma / np.maximum(n, 1), 0.0)
    m = m - m.mean(axis=1, keepdims=True)
    norma = np.linalg.norm(m, axis=1, keepdims=True)
    return np.where(norma > 0, m / np.where(norma > 0, norma, 1), np.nan)


def puntajes(x, A, B, vecinos):
    """Acierto por pares (azar 50 %) y top-1 entre oraciones vecinas."""
    sim = promedio_grupo(x, A) @ promedio_grupo(x, B).T
    n = len(sim)
    pares, top1, azar1 = [], [], []
    for s in (sim, sim.T):
        for i in range(n):
            if not np.isfinite(s[i, i]):
                continue
            ini = min(max(0, i - vecinos // 2), max(0, n - vecinos - 1))
            cand = np.arange(ini, min(n, ini + vecinos + 1))
            rivales = s[i, cand[cand != i]]
            rivales = rivales[np.isfinite(rivales)]
            if len(rivales) == 0:
                continue
            pares.append(np.mean(s[i, i] > rivales) + 0.5 * np.mean(s[i, i] == rivales))
            top1.append(float(s[i, i] > rivales.max()))
            azar1.append(1 / (len(rivales) + 1))
    return np.mean(pares), np.mean(top1), np.mean(azar1)


def curva(x, tamanios, sorteos, vecinos, rng):
    filas = []
    for n in tamanios:
        r = []
        for _ in range(sorteos):
            p = rng.permutation(len(x))
            r.append(puntajes(x, p[:n], p[n:2 * n], vecinos))
        filas.append((n, *np.mean(r, axis=0)))
    return filas


def desfasar(x, rng, minimo):
    """Corre las oraciones de cada lector una cantidad distinta: rompe la coincidencia
    entre lectores y conserva cómo varía la señal dentro de cada uno."""
    n = x.shape[1]
    corrimientos = rng.choice(np.arange(minimo, n - minimo), size=len(x), replace=False)
    return np.stack([np.roll(x[s], c, axis=0) for s, c in enumerate(corrimientos)])


def main():
    ap = argparse.ArgumentParser(description="¿Combinar lectores ayuda a reconocer la oración?")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", type=Path, help="carpeta con los CSV (matfiles_csv)")
    g.add_argument("--mat", type=Path, help="carpeta con los .mat originales de ZuCo")
    g.add_argument("--resumen", type=Path, help="carpeta que arma bajar_zuco.py")
    ap.add_argument("--tarea", default="NR", choices=["NR", "TSR", "SR"])
    ap.add_argument("--excluir", nargs="*", default=["YMH"],
                    help="lectores a dejar afuera (YMH: datos incompletos)")
    ap.add_argument("--vecinos", type=int, default=10, help="oraciones rivales por búsqueda")
    ap.add_argument("--ventana", type=int, default=10, help="oraciones a cada lado para la tendencia")
    ap.add_argument("--sorteos", type=int, default=40, help="grupos al azar por tamaño")
    ap.add_argument("--permutaciones", type=int, default=200)
    ap.add_argument("--minimo", type=float, default=58,
                    help="acierto por pares (%%) desde el que se considera que hay señal")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("resultados/prueba_lectores"))
    a = ap.parse_args()

    carpeta, patron, leer = next(x for x in (
        (a.resumen, "*.npz", leer_resumen), (a.csv, "*.csv", leer_csv),
        (a.mat, "*.mat", leer_mat)) if x[0])
    lectores, nombres = [], []
    for ruta in sorted(carpeta.rglob(patron)):
        sujeto, tarea = sujeto_y_tarea(ruta.name)
        if tarea != a.tarea or sujeto in a.excluir or sujeto in nombres:
            continue
        segmentos = leer(ruta)
        print(f"{sujeto}: {len(segmentos)} oraciones")
        if segmentos:
            lectores.append(segmentos)
            nombres.append(sujeto)
    if len(lectores) < 4:
        raise SystemExit(f"Solo encontré {len(lectores)} lectores de la tarea {a.tarea} en "
                         f"{carpeta}. Los archivos tienen que llamarse como resultsYAC_NR.")

    eeg, ctl, palabras = alinear(lectores)
    presentes = np.isfinite(eeg).any(axis=2).sum(axis=0)
    ok = presentes >= 0.7 * len(lectores)
    eeg, ctl = eeg[:, ok], ctl[:, ok]
    palabras = [o for o, v in zip(palabras, ok) if v]
    textos = [" ".join(o) for o in palabras]
    print(f"\n{len(lectores)} lectores, {ok.sum()} oraciones compartidas "
          f"({(~ok).sum()} descartadas por tener pocos lectores)")
    if ok.sum() < 5 * a.ventana:
        raise SystemExit("Quedaron muy pocas oraciones compartidas: revisar la alineación.")

    a.salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"oracion": range(len(textos)), "lectores": presentes[ok],
                  "texto": textos}).to_csv(a.salida / "oraciones.csv", index=False)

    versiones = preparar(eeg, ctl, del_texto(palabras), a.ventana)
    maximo = len(lectores) // 2
    tamanios = sorted({n for n in (1, 2, 4, 6, 8, 12, 16, 20) if n < maximo} | {maximo})

    filas = []
    for nombre, x in versiones.items():
        rng = np.random.default_rng(a.semilla)
        for n, par, t1, az in curva(x, tamanios, a.sorteos, a.vecinos, rng):
            filas.append(dict(version=nombre, lectores=n, pares=par, top1=t1, azar_top1=az))
    res = pd.DataFrame(filas)

    # Azar empírico, con el mismo procedimiento
    nulos = []
    for nombre, x in versiones.items():
        rng = np.random.default_rng(a.semilla + 1)
        for _ in range(a.permutaciones):
            y = desfasar(x, rng, 2 * a.ventana)
            for n, par, *_ in curva(y, [tamanios[0], maximo], max(3, a.sorteos // 8), a.vecinos, rng):
                nulos.append((nombre, n, par))
    nulos = pd.DataFrame(nulos, columns=["version", "lectores", "pares"])
    for (nombre, n), gr in nulos.groupby(["version", "lectores"]):
        fila = (res.version == nombre) & (res.lectores == n)
        obs = res.loc[fila, "pares"].iloc[0]
        res.loc[fila, "azar_p95"] = gr["pares"].quantile(0.95)
        res.loc[fila, "p"] = (1 + (gr["pares"] >= obs).sum()) / (1 + len(gr))
    res.to_csv(a.salida / "resultados.csv", index=False)

    print("\nAcierto por pares (azar 50 %) según lectores por grupo:")
    print((100 * res.pivot(index="lectores", columns="version", values="pares")).round(1).to_string())
    print("\nAcierto top-1 entre", a.vecinos + 1, "oraciones "
          f"(azar {100 * res.azar_top1.mean():.1f} %):")
    print((100 * res.pivot(index="lectores", columns="version", values="top1")).round(1).to_string())

    L = res[res.version == "eeg_limpio"].set_index("lectores")
    p, sube = L.loc[maximo, "p"], L.loc[maximo, "pares"] - L.loc[1, "pares"]
    print(f"\neeg_limpio con {maximo} lectores por grupo: p = {p:.3f}; "
          f"cambio frente a 1 lector: {100 * sube:+.1f} puntos")
    if p < 0.05 and sube > 0 and 100 * L.loc[maximo, "pares"] >= a.minimo:
        print("=> Hay señal compartida y sumar lectores ayuda: conviene seguir.")
    elif p < 0.05 and sube > 0:
        print(f"=> Dudoso: supera el azar pero no llega a {a.minimo:.0f} %. Un efecto así de chico "
              "puede venir de la dificultad del texto, que no se descuenta del todo.")
    else:
        print("=> Con estos datos no aparece una señal compartida que crezca al sumar lectores.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    estilos = {"eeg_crudo": ("EEG sin descontar nada", "#9aa5b1", "s"),
               "eeg_limpio": ("EEG limpio", "#1f6feb", "o"),
               "mirada_y_texto": ("Solo mirada y largo del texto", "#d97706", "^")}
    for nombre, (etq, color, marca) in estilos.items():
        d = res[res.version == nombre]
        ax.plot(d.lectores, 100 * d.pares, marker=marca, color=color, label=etq)
    ax.axhline(50, color="black", ls="--", lw=1, label="Azar")
    ax.set_xticks(tamanios)
    ax.set_xlabel("Lectores combinados en cada grupo")
    ax.set_ylabel("Acierto por pares (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(a.salida / "curva.png", dpi=160)
    print(f"\nGuardado en {a.salida}/: resultados.csv, oraciones.csv y curva.png")


if __name__ == "__main__":
    main()
