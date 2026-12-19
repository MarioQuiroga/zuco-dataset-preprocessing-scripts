"""
Segunda prueba: ¿la señal compartida es del cerebro o se filtra de la mirada?

La primera prueba dio un efecto chico, que podía venir de la dificultad del texto: cambia
la mirada de todos y también su EEG. Esta prueba lo resuelve con los mismos datos:

1. Azar calibrado. Arma lectores artificiales cuyo EEG depende de la mirada igual que en
   los datos reales, pero sin nada propio de cada texto. Eso mide cuánto acierto da la
   filtración sola. Si los datos reales lo superan, hay algo más que mirada.
2. Palabra por palabra. La primera prueba promediaba toda la oración y perdía el detalle.
   Acá se compara la secuencia: palabra 1 con palabra 1, palabra 2 con palabra 2, etc.

Se informan dos versiones y se corrige por haber probado dos (Holm):
- oracion:  la firma promedio de la primera prueba
- palabra:  la secuencia de palabras

Para decir que hay señal se pide p corregido < 0,01. En 20 simulaciones sin señal propia del
texto, el azar calibrado quedó a menos de un punto del acierto obtenido.

Uso
---
    python src/experiments/prueba_desempate.py --resumen data/zuco_palabras

Para ver de qué parte de la cabeza viene la señal (control de movimientos oculares, que
ensucian sobre todo los electrodos de adelante):

    python src/experiments/prueba_desempate.py --zona atras
    python src/experiments/prueba_desempate.py --zona adelante

"Mirada" acá son tiempos y cantidad de fijaciones. No incluye hacia dónde ni cuánto se
movió el ojo: esos datos no están en el resumen por palabra.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import prueba_lectores as P

N_PCA = 64

# Orden de los 105 canales según el código oficial de ZuCo (zuco-benchmark, config.py), que
# nombra 104; se asume que el último es Cz. "Atrás" son los 54 que quedan detrás de Cz en el
# gorro GSN-HydroCel; "adelante", los otros 51.
CANALES = [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28, 29,
           30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 50, 51, 52, 53,
           54, 55, 57, 58, 59, 60, 61, 62, 64, 65, 66, 67, 69, 70, 71, 72, 74, 75, 76, 77, 78,
           79, 80, 82, 83, 84, 85, 86, 87, 89, 90, 91, 92, 93, 95, 96, 97, 98, 100, 101, 102,
           103, 104, 105, 106, 108, 109, 110, 111, 112, 114, 115, 116, 117, 118, 120, 121, 122,
           123, 124, 129]
ATRAS = [31, 37, 41, 42, 45, 46, 47, 50, 51, 52, 53, 54, 55, 57, 58, 59, 60, 61, 62, 64, 65, 66,
         67, 69, 70, 71, 72, 74, 75, 76, 77, 78, 79, 80, 82, 83, 84, 85, 86, 87, 89, 90, 91, 92,
         93, 95, 96, 97, 98, 100, 101, 102, 103, 108]
warnings.filterwarnings("ignore", message="Mean of empty slice")


# ---------------------------------------------------------------- datos

def cargar(carpeta, tarea, excluir, zona="todas"):
    detras = np.isin(CANALES, ATRAS)
    sirve = {"todas": detras | True, "atras": detras, "adelante": ~detras}[zona]
    canales = np.flatnonzero(sirve)
    datos, segmentos, ids = [], [], []
    for ruta in sorted(carpeta.glob("*.npz")):
        sujeto, t = P.sujeto_y_tarea(ruta.name)
        if t != tarea or sujeto in excluir:
            continue
        with np.load(ruta) as z:
            d = {k: z[k] for k in z.files}
        d["eeg"] = d["eeg"][:, (np.arange(8)[:, None] * 105 + canales).ravel()]
        n, c = np.unique(d["oracion"], return_counts=True)
        segmentos.append(P.agrupar(d))
        ids.append(n[c >= 3])
        # media de las dos mitades de cada banda: 4 bandas x canales
        e = d["eeg"].reshape(len(d["eeg"]), 4, 2, len(canales))
        d["eeg"] = e.mean(axis=2).reshape(len(e), -1)
        datos.append(d)
    return datos, segmentos, ids


def armar(datos, segmentos, ids):
    """Arma las matrices por oración y por palabra, con las oraciones en orden de sesión."""
    S = len(datos)
    refs = []
    P._asignar(segmentos, refs)
    asignadas = P._asignar(segmentos, refs)
    orden = [[] for _ in refs]
    for seg, mapa in zip(segmentos, asignadas):
        for k, r in mapa.items():
            orden[r].append(k / max(1, len(seg) - 1))
    buenas = [r for r in range(len(refs)) if len(orden[r]) >= 0.7 * S]
    buenas.sort(key=lambda r: np.median(orden[r]))
    lugar = {r: i for i, r in enumerate(buenas)}
    O = len(buenas)

    # nivel oración
    eo = np.full((S, O, len(segmentos[0][0][1])), np.nan, np.float32)
    co = np.full((S, O, 6), np.nan)
    for s in range(S):
        for k, (_, firma, control) in enumerate(segmentos[s]):
            if asignadas[s][k] in lugar:
                i = lugar[asignadas[s][k]]
                eo[s, i], co[s, i] = firma, control
    texto_o = P.del_texto([[refs[r][p] for p in sorted(refs[r])] for r in buenas])

    # nivel palabra: lista plana de (oración, posición)
    ficha, oracion, posicion, texto = {}, [], [], []
    for r in buenas:
        ps = sorted(refs[r])
        for q, p in enumerate(ps):
            ficha[(r, p)] = len(oracion)
            oracion.append(lugar[r])
            posicion.append(q)
            texto.append([len(P.re.sub(r"\W", "", refs[r][p])), q, np.log1p(q),
                          len(ps), float(q == 0), float(q == len(ps) - 1)])
    T = len(oracion)

    cov, zs, indices = 0, [], []
    for s, d in enumerate(datos):
        a_ref = {int(o): asignadas[s][k] for k, o in enumerate(ids[s])}
        idx = np.array([ficha.get((a_ref.get(int(o)), int(p)), -1)
                        for o, p in zip(d["oracion"], d["posicion"])])
        z = np.nan_to_num(P.zscore(d["eeg"][idx >= 0].astype(float))).astype(np.float32)
        cov = cov + z.T @ z
        zs.append(z)
        indices.append(idx)
    _, V = np.linalg.eigh(np.asarray(cov, float))
    V = V[:, ::-1][:, :min(N_PCA, V.shape[1])].astype(np.float32)
    ep = np.full((S, T, V.shape[1]), np.nan, np.float32)
    cp = np.full((S, T, 4), np.nan)
    for s, d in enumerate(datos):
        ok = indices[s] >= 0
        ep[s, indices[s][ok]] = zs[s] @ V
        cp[s, indices[s][ok]] = d["mirada"][ok]
    return {"oracion": (eo, co, texto_o, np.arange(O), np.zeros(O, int)),
            "palabra": (ep, cp, np.array(texto, float), np.array(oracion), np.array(posicion))}


# ---------------------------------------------------------------- limpieza

def quitar_deriva(x, oracion, ventana):
    """Resta una curva suave de toda la sesión y después la media de las oraciones vecinas.

    La curva hace falta por los extremos, donde la ventana queda de un solo lado.
    """
    O = oracion.max() + 1
    M = np.polynomial.legendre.legvander(2 * oracion / max(1, O - 1) - 1, 3)
    x = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
    hay = np.isfinite(x)
    suma = np.zeros((O, x.shape[1]))
    np.add.at(suma, oracion, np.where(hay, x, 0))
    n = np.zeros((O, x.shape[1]))
    np.add.at(n, oracion, hay)
    with np.errstate(all="ignore"):
        m = np.where(n > 0, suma / n, np.nan)
    hay_o = np.isfinite(m)
    cs = np.vstack([np.zeros(m.shape[1]), np.cumsum(np.where(hay_o, m, 0), 0)])
    cn = np.vstack([np.zeros(m.shape[1]), np.cumsum(hay_o, 0)])
    a = np.maximum(0, np.arange(O) - ventana)
    b = np.minimum(O, np.arange(O) + ventana + 1)
    with np.errstate(all="ignore"):
        media = (cs[b] - cs[a]) / (cn[b] - cn[a])
    return x - media[oracion]


def regresores(C, texto):
    """Lo común a todos los lectores: texto, mirada promedio y cuántos fijaron."""
    with np.errstate(all="ignore"):
        hay = np.isfinite(C).all(axis=2)
        n = hay.sum(0)
        comun = np.where(hay[..., None], C, 0).sum(0) / np.maximum(n, 1)[:, None]
    comun[n == 0] = 0
    return np.nan_to_num(P.zscore(np.c_[texto, hay.mean(0), comun]))


def limpiar(E, C, texto, oracion, ventana):
    """Descuenta de cada lector lo que explican su mirada, la del grupo y el texto."""
    g = regresores(C, texto)
    G = np.c_[g, g ** 2]
    R = np.full(E.shape, np.nan, np.float32)
    for s in range(len(E)):
        ok = np.isfinite(E[s]).all(axis=1) & np.isfinite(C[s]).all(axis=1)
        o = oracion[ok]
        M = np.c_[np.ones(ok.sum()), quitar_deriva(np.c_[C[s][ok], G[ok]], o, ventana)]
        Y = quitar_deriva(E[s][ok].astype(float), o, ventana)
        # ridge mínimo: hay columnas casi repetidas
        A = M.T @ M + 1e-6 * ok.sum() * np.eye(M.shape[1])
        b = np.linalg.solve(A, M.T @ Y)
        R[s, ok] = Y - M @ b
    return R


# ---------------------------------------------------------------- evaluación

def matriz(R, grupo, oracion, posicion):
    hay = np.isfinite(R[grupo]).all(axis=2)
    n = hay.sum(0)
    m = np.where(hay[..., None], R[grupo], 0).sum(0) / np.maximum(n, 1)[:, None]
    O, L, F = oracion.max() + 1, posicion.max() + 1, R.shape[2]
    X = np.zeros((O, L, F), np.float32)
    H = np.zeros((O, L), np.float32)
    X[oracion, posicion] = m
    H[oracion, posicion] = n > 0
    return X, H


def por_oracion(R, A, B, oracion, posicion, vecinos):
    """Para cada oración: acierto por pares y top-1 contra sus vecinas (en ambos sentidos)."""
    Xa, Ha = matriz(R, A, oracion, posicion)
    Xb, Hb = matriz(R, B, oracion, posicion)
    O = len(Xa)
    num = Xa.reshape(O, -1) @ Xb.reshape(O, -1).T
    den = np.sqrt(((Xa ** 2).sum(2) @ Hb.T) * (Ha @ (Xb ** 2).sum(2).T))
    with np.errstate(all="ignore"):
        sim = np.where(den > 0, num / den, np.nan)
    ini = np.clip(np.arange(O) - vecinos // 2, 0, max(0, O - vecinos - 1))
    cand = ini[:, None] + np.arange(min(vecinos + 1, O))[None]
    propia = cand == np.arange(O)[:, None]
    pares, top = np.zeros((2, O)), np.zeros((2, O))
    for q, s in enumerate((sim, sim.T)):
        v = s[np.arange(O)[:, None], cand]
        d = np.diag(s)[:, None]
        valido = np.isfinite(v) & ~propia & np.isfinite(d)
        k = valido.sum(1)
        with np.errstate(all="ignore"):
            pares[q] = np.where(k > 0, ((d > v) & valido).sum(1) / k, np.nan)
            top[q] = np.where(k > 0, ((d > v) | ~valido).all(1), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(pares, 0), np.nanmean(top, 0)


def evaluar(R, n, sorteos, oracion, posicion, vecinos, rng):
    r = []
    for _ in range(sorteos):
        p = rng.permutation(len(R))
        r.append(por_oracion(R, p[:n], p[n:2 * n], oracion, posicion, vecinos))
    return np.nanmean(np.array(r), axis=0)          # [pares / top-1, oración]


def ajustar_mirada(E, C, texto, oracion, ventana):
    """Cuánto del EEG de cada lector sigue a la mirada, corregido por error de medición.

    Modelo: mirada = común + desvío propio; EEG = b1 * desvío + b2 * común + resto.
    b2 sale de cruzar el EEG de un lector con la mirada promedio de los DEMÁS, y se divide
    por la covarianza de la parte común sin el ruido del promedio. Sin esa corrección la
    filtración se subestima.
    """
    S, N, nc = len(E), len(oracion), C.shape[2]
    ok = np.isfinite(E).all(axis=2) & np.isfinite(C).all(axis=2)
    t = P.zscore(texto)
    t = np.nan_to_num(np.c_[t, t ** 2])

    def residuo(x, o, m):
        M = np.c_[np.ones(len(o)), quitar_deriva(m, o, ventana)]
        A = M.T @ M + 1e-6 * len(o) * np.eye(M.shape[1])
        y = quitar_deriva(x, o, ventana)
        return y - M @ np.linalg.solve(A, M.T @ y)

    Er, Cr = [], np.zeros((S, N, nc))
    for s in range(S):
        Er.append(residuo(E[s, ok[s]].astype(float), oracion[ok[s]], t[ok[s]]))
        Cr[s, ok[s]] = residuo(C[s, ok[s]], oracion[ok[s]], t[ok[s]])
    n = ok.sum(0)
    comun = Cr.sum(0) / np.maximum(n, 1)[:, None]
    varias = n >= 2
    peso = np.where(ok & varias, 1, 0)
    dentro = np.einsum("st,sti,stj->ij", peso, Cr - comun, Cr - comun) / (n[varias] - 1).sum()
    total = np.cov(comun[varias].T, bias=True)
    w, V = np.linalg.eigh(total - dentro * np.mean(1 / n[varias]))
    w = np.where(w > 0.02 * max(w.max(), 1e-12), w, 0)
    comp = (V * w) @ V.T                                      # covarianza común
    inv = (V * np.where(w > 0, 1 / np.where(w > 0, w, 1), 0)) @ V.T
    # mirada común reescalada para que tenga la varianza que corresponde
    wt, Vt = np.linalg.eigh(total + 1e-9 * np.eye(nc))
    latente = comun @ ((Vt / np.sqrt(wt)) @ Vt.T) @ ((V * np.sqrt(w)) @ V.T)

    partes = []
    for s in range(S):
        k = ok[s]
        otros = (Cr[:, k].sum(0) - Cr[s, k]) / np.maximum(n[k] - 1, 1)[:, None]
        u = n[k] >= 2
        e, c = Er[s], Cr[s, k]
        cruz_otros = otros[u].T @ e[u] / u.sum()
        cruz_propia = c.T @ e / len(c)
        b2 = inv @ cruz_otros
        prop = c.T @ c / len(c) - comp
        b1 = np.linalg.solve(prop + 1e-3 * np.trace(prop) / nc * np.eye(nc),
                             cruz_propia - cruz_otros)
        desvio = c - comun[k]
        partes.append((k, desvio, e - desvio @ b1 - comun[k] @ b2, b1, b2))
    return latente, partes


def lectores_artificiales(latente, partes, minimo, rng):
    """EEG que depende de la mirada como en los datos, sin nada más en común.

    Cada lector conserva qué palabras miró. Su desvío y su resto de EEG se corren juntos a
    otro lugar del texto, para que no coincidan con los de los demás.
    """
    S, N = len(partes), len(latente)
    E2 = np.full((S, N, partes[0][2].shape[1]), np.nan, np.float32)
    C2 = np.full((S, N, latente.shape[1]), np.nan)
    for s, (k, desvio, resto, b1, b2) in enumerate(partes):
        c = int(rng.integers(minimo, len(desvio) - minimo))
        d = np.roll(desvio, c, axis=0)
        C2[s, k] = latente[k] + d
        E2[s, k] = np.roll(resto, c, axis=0) + d @ b1 + latente[k] @ b2
    return E2, C2


def analizar(E, C, texto, oracion, posicion, versiones, a, avisar=print):
    """Curvas reales, azar calibrado y p para un nivel (oración o palabra)."""
    S = len(E)
    E = np.stack([P.zscore(e.astype(float)) for e in E]).astype(np.float32) \
        if E.shape[2] != N_PCA else E
    E = np.where(np.isfinite(E).any(axis=2, keepdims=True), np.nan_to_num(E), np.nan)
    C = np.stack([P.zscore(c) for c in C])
    for s in range(S):                               # una variable suelta que falte -> media
        con = np.isfinite(C[s]).any(axis=1)
        C[s][con] = np.nan_to_num(C[s][con])
    R = limpiar(E, C, texto, oracion, a.ventana)
    maximo = S // 2
    tam = sorted({n for n in (1, 2, 4, 6, 8, 12, 16) if n < maximo} | {maximo})

    real = {}
    for v in versiones:
        rng = np.random.default_rng(a.semilla)
        real[v] = {n: evaluar(R, n, a.sorteos, oracion, posicion, a.vecinos, rng) for n in tam}

    rng = np.random.default_rng(a.semilla + 1)
    latente, partes = ajustar_mirada(E, C, texto, oracion, a.ventana)
    minimo = int(0.06 * min(k.sum() for k, *_ in partes))      # unas 20 oraciones
    nulo = {v: [] for v in versiones}
    for k in range(a.permutaciones):
        E2, C2 = lectores_artificiales(latente, partes, minimo, rng)
        R2 = limpiar(E2, C2, texto, oracion, a.ventana)
        for v in versiones:
            x = evaluar(R2, maximo, a.sorteos_azar, oracion, posicion, a.vecinos, rng)
            nulo[v].append(np.nanmean(x, axis=1))
        if (k + 1) % 25 == 0:
            avisar(f"   azar calibrado: {k + 1} de {a.permutaciones}")

    filas = []
    for v in versiones:
        z = np.array(nulo[v])
        for n in tam:
            pares, top = real[v][n]
            f = dict(version=v, lectores=n, pares=np.nanmean(pares), top1=np.nanmean(top))
            if n == maximo:
                b = np.array_split(np.arange(len(pares)), max(2, len(pares) // 10))
                r = np.random.default_rng(a.semilla + 2)
                bs = [np.nanmean(pares[np.concatenate([b[i] for i in r.integers(0, len(b), len(b))])])
                      for _ in range(2000)]
                f.update(ic_bajo=np.quantile(bs, .025), ic_alto=np.quantile(bs, .975),
                         filtracion=z[:, 0].mean(), filtracion_p95=np.quantile(z[:, 0], .95),
                         filtracion_top1=z[:, 1].mean(),
                         p=(1 + (z[:, 0] >= f["pares"]).sum()) / (1 + len(z)))
            filas.append(f)
    return filas


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    aj = np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1))
    sal = np.empty(len(p))
    sal[o] = np.minimum(aj, 1)
    return sal


def opciones(args=None):
    ap = argparse.ArgumentParser(description="¿La señal compartida es más que mirada?")
    ap.add_argument("--resumen", type=Path, default=Path("data/zuco_palabras"))
    ap.add_argument("--tarea", default="NR")
    ap.add_argument("--excluir", nargs="*", default=["YMH"])
    ap.add_argument("--vecinos", type=int, default=10)
    ap.add_argument("--ventana", type=int, default=10)
    ap.add_argument("--sorteos", type=int, default=40)
    ap.add_argument("--sorteos-azar", type=int, default=10)
    ap.add_argument("--permutaciones", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--zona", default="todas", choices=["todas", "atras", "adelante"],
                    help="qué electrodos usar")
    ap.add_argument("--salida", type=Path, default=Path("resultados/prueba_desempate"))
    return ap.parse_args(args)


def main():
    a = opciones()
    if a.permutaciones < 200:
        raise SystemExit("Con menos de 200 permutaciones el p no puede bajar de 0,01.")
    print("Leyendo los datos... (la prueba completa tarda unos 10 minutos)")
    datos, segmentos, ids = cargar(a.resumen, a.tarea, a.excluir, a.zona)
    if len(datos) < 8:
        raise SystemExit(f"Encontré {len(datos)} lectores en {a.resumen}; hacen falta al menos 8.")
    niveles = armar(datos, segmentos, ids)
    del datos, segmentos
    print(f"Electrodos: {a.zona}. {len(niveles['oracion'][0])} lectores, {len(niveles['oracion'][2])} oraciones, "
          f"{len(niveles['palabra'][2])} palabras")

    filas = []
    for nivel, versiones in (("oracion", ["oracion"]), ("palabra", ["palabra"])):
        print(f"Nivel {nivel}:")
        filas += analizar(*niveles[nivel], versiones, a)
    res = pd.DataFrame(filas)
    fin = res[res.p.notna()].copy()
    fin["p_holm"] = holm(fin.p)
    a.salida.mkdir(parents=True, exist_ok=True)
    archivo = "resultados.csv" if a.zona == "todas" else f"resultados_{a.zona}.csv"
    res.merge(fin[["version", "lectores", "p_holm"]], how="left").to_csv(
        a.salida / archivo, index=False)

    orden = ["oracion", "palabra"]
    for col, tit in (("pares", "Acierto por pares (azar 50 %)"),
                     ("top1", "Acierto top-1 (el azar está en la última tabla)")):
        print(f"\n{tit}, según lectores por grupo:")
        print((100 * res.pivot(index="lectores", columns="version", values=col))[orden].round(1).to_string())
    print("\nCon todos los lectores, contra lo que daría la mirada sola:")
    for f in fin.itertuples():
        print(f"   {f.version:8s} {100 * f.pares:.1f} % (IC 95 % {100 * f.ic_bajo:.1f} a "
              f"{100 * f.ic_alto:.1f}) | filtración {100 * f.filtracion:.1f} %, "
              f"hasta {100 * f.filtracion_p95:.1f} % | p corregido = {f.p_holm:.3f}\n"
              f"            top-1 {100 * f.top1:.1f} % | filtración {100 * f.filtracion_top1:.1f} %")
    si = fin[fin.p_holm < 0.01]
    if len(si):
        m = si.loc[si.pares.idxmax()]
        print(f"\n=> Hay señal compartida más allá de los tiempos de mirada. La mejor versión es "
              f"'{m.version}', con {100 * m.pares:.1f} %.")
    else:
        print("\n=> No se puede separar de lo que daría la mirada sola.")
    print(f"\nGuardado en {a.salida}/{archivo}")


if __name__ == "__main__":
    main()
