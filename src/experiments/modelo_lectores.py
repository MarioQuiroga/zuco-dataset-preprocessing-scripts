"""
Modelos chicos que aprenden lo que comparten los lectores.

En lugar de perseguir embeddings de GPT, aprenden comparando personas: dos lectores que
leyeron la misma oración tienen que quedar cerca, y los que leyeron otra, lejos.

Compara, siempre sobre oraciones que el modelo NO vio al entrenar:
- base:    promedio simple, sin entrenar (lo mismo que en las pruebas anteriores)
- filtro:  lineal. Da más peso a los patrones de EEG que coinciden entre lectores
- pesos:   el filtro, y además pesan más los lectores que más se parecen al resto
- red:     red chica con pérdida contrastiva (necesita torch; si no está, se saltea)

Cómo se evalúa
- 6 bloques de oraciones seguidas. Se entrena con 5 y se prueba en el otro, dejando afuera
  10 oraciones a cada lado para que no se filtre nada por cercanía.
- Los grupos de lectores que se comparan no tienen personas en común.
- "filtración" es lo que acierta cada modelo, entrenado de nuevo, con lectores artificiales
  que solo comparten la mirada (la misma idea que en prueba_desempate.py).
- "mejora" es cuánto gana sobre la base después de descontar la filtración de cada uno.
  Regla fijada antes de correr: un modelo sirve si su mejora tiene p corregido < 0,05.

Uso
    python src/experiments/modelo_lectores.py
    python src/experiments/modelo_lectores.py --sin-red      # sin torch, más rápido
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import prueba_desempate as D
import prueba_lectores as P

DIM = 64
PATRONES = 6          # patrones de EEG ligados a la mirada que se borran
MODELOS = ["base", "filtro", "pesos", "red"]


# ---------------------------------------------------------------- datos

def reducir(E):
    """Normaliza cada lector y pasa a 64 componentes. No usa qué oración es cada una."""
    E = np.stack([P.zscore(e.astype(float)) for e in E])
    E = np.where(np.isfinite(E).any(axis=2, keepdims=True), np.nan_to_num(E), np.nan)
    if E.shape[2] > DIM:
        X = E[np.isfinite(E).all(axis=2)]
        _, V = np.linalg.eigh(X.T @ X)
        E = E @ V[:, ::-1][:, :DIM]
    return E.astype(np.float32)


def limpiar(E, C, texto, oracion, ventana):
    """Limpieza de prueba_desempate.py y, además, borra los patrones que siguen a la mirada.

    La limpieza común deja un resto, porque la mirada se mide con error, y un modelo que
    aprende lo encuentra y lo agranda. Ese resto vive en pocos patrones de EEG: los que
    cambian con la mirada y el texto. Se estiman y se sacan del todo.
    """
    R = D.limpiar(E, C, texto, oracion, ventana)
    g = D.regresores(C, texto)
    G = np.c_[g, g ** 2]
    coef = []
    for s in range(len(E)):
        ok = np.isfinite(E[s]).all(axis=1) & np.isfinite(C[s]).all(axis=1)
        M = D.quitar_deriva(np.c_[C[s][ok], G[ok]], oracion[ok], ventana)
        Y = D.quitar_deriva(E[s][ok].astype(float), oracion[ok], ventana)
        w, V = np.linalg.eigh(M.T @ M / len(M))            # en ejes sin correlación
        ejes = (V * np.sqrt(np.maximum(w, 0))) @ V.T
        coef.append(ejes @ np.linalg.solve(M.T @ M + 1e-2 * len(M) * np.eye(M.shape[1]), M.T @ Y))
    # patrones comunes (promedio entre lectores) y los de la mirada propia
    coef = np.mean(coef, axis=0)
    _, _, V = np.linalg.svd(coef, full_matrices=False)
    V = V[:PATRONES]
    return (R - (R @ V.T) @ V).astype(np.float32)


# ---------------------------------------------------------------- modelos

def a_largo_uno(X):
    """Lleva cada vector a largo 1.

    El ruido de una oración es más chico cuanto más palabras promedia. Sin esto, la red usa
    el tamaño del vector para adivinar el largo de la oración: con puro ruido llegaba a 76 %.
    """
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9) * np.sqrt(X.shape[-1])


def covarianzas(X):
    """Covarianza entre lectores de la misma oración (señal) y dentro de ella (ruido)."""
    ok = np.isfinite(X).all(axis=2)
    Z = np.where(ok[..., None], X, 0).astype(float)
    Z = Z - (Z[ok].mean(0) * ok[..., None])
    n = ok.sum(0)
    suma = Z.sum(0)
    total = np.einsum("soi,soj->ij", Z, Z, optimize=True)
    pares = suma.T @ suma - total                     # suma de x_s x_r' con s distinto de r
    senal = pares / (n * (n - 1)).sum()
    ruido = total / n.sum() - senal
    return (senal + senal.T) / 2, (ruido + ruido.T) / 2


def blanqueo(ruido, mezcla=0.1):
    R = (1 - mezcla) * ruido + mezcla * np.trace(ruido) / len(ruido) * np.eye(len(ruido))
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-9 * w.max()))) @ V.T


def ajustar_filtro(X):
    """Matriz que achica el ruido y agranda lo que coincide entre lectores."""
    senal, ruido = covarianzas(X)
    B = blanqueo(ruido)
    M = B @ senal @ B
    iso = max(np.trace(M) / len(M), 1e-6)
    w, V = np.linalg.eigh(0.5 * M + 0.5 * iso * np.eye(len(M)))
    return B @ V * np.sqrt(np.maximum(w, 0))


def ajustar_pesos(Z):
    """Cuánto sigue cada lector al promedio de los demás, acercado a la media."""
    ok = np.isfinite(Z).all(axis=2)
    Y = np.where(ok[..., None], Z, 0)
    n, suma = ok.sum(0), Y.sum(0)
    g = []
    for s in range(len(Z)):
        k = ok[s] & (n > 1)
        otros = (suma[k] - Y[s, k]) / (n[k] - 1)[:, None]
        g.append((Y[s, k] * otros).sum() / np.sqrt((Y[s, k] ** 2).sum() * (otros ** 2).sum()))
    g = np.maximum(g, 0)
    return np.ones(len(Z)) if g.mean() <= 0 else 0.5 + 0.5 * g / g.mean()


def entrenar_red(X, semilla, pasos=300):
    """Red chica: entrada de 64, una capa oculta de 32 más un atajo lineal, salida de 32."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    _, ruido = covarianzas(X)
    B = blanqueo(ruido).astype(np.float32)
    ok = np.isfinite(X).all(axis=2)
    Z = torch.tensor(a_largo_uno(np.where(ok[..., None], X, 0) @ B).astype(np.float32))
    M = torch.tensor(ok.astype(np.float32))

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.atajo = nn.Linear(X.shape[2], 32, bias=False)
            self.oculta = nn.Sequential(nn.Linear(X.shape[2], 32), nn.GELU(),
                                        nn.Dropout(0.3), nn.Linear(32, 32))

        def forward(self, x):
            return self.atajo(x) + self.oculta(x)

    red = Red()
    opt = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=0.1)
    S, O = ok.shape
    for _ in range(pasos):
        # dos grupos de lectores al azar leen las mismas 64 oraciones
        o = torch.tensor(rng.choice(O, min(64, O), replace=False))
        p, k = rng.permutation(S), int(rng.integers(2, S // 2 + 1))
        grupos = []
        for g in (p[:k], p[k:2 * k]):
            g = torch.tensor(g)
            m = M[g][:, o]
            s = (red(Z[g][:, o]) * m[..., None]).sum(0) / m.sum(0).clamp(min=1)[:, None]
            grupos.append(F.normalize(s, dim=1))
        sim = grupos[0] @ grupos[1].T / 0.1
        y = torch.arange(len(o))
        perdida = (F.cross_entropy(sim, y) + F.cross_entropy(sim.T, y)) / 2
        opt.zero_grad()
        perdida.backward()
        opt.step()
    red.eval()

    def aplicar(W):
        bien = np.isfinite(W).all(axis=2)
        with torch.no_grad():
            Y = a_largo_uno(np.where(bien[..., None], W, 0) @ B).astype(np.float32)
            s = red(torch.tensor(Y)).numpy()
        return np.where(bien[..., None], s, np.nan)
    return aplicar


def transformar(modelo, entreno, prueba, semilla):
    """Entrena con unas oraciones y devuelve las de prueba ya transformadas."""
    if modelo == "base":
        return prueba
    if modelo == "red":
        return entrenar_red(entreno, semilla)(prueba)
    A = ajustar_filtro(entreno)
    if modelo == "filtro":
        return prueba @ A
    return (prueba @ A) * ajustar_pesos(entreno @ A)[:, None, None]


# ---------------------------------------------------------------- evaluación

def artificiales(latente, partes, largo, rng):
    """Lectores artificiales que solo comparten la mirada (ver prueba_desempate.py).

    El resto del EEG de cada lector se cambia de lugar entre oraciones con parecida cantidad
    de palabras leídas. Así el azar conserva que las oraciones largas tienen menos ruido.
    """
    S, N = len(partes), len(latente)
    E2 = np.full((S, N, partes[0][2].shape[1]), np.nan, np.float32)
    C2 = np.full((S, N, latente.shape[1]), np.nan)
    for s, (k, desvio, resto, b1, b2) in enumerate(partes):
        n = len(desvio)
        # orden por largo, con un corrimiento al azar de los cortes entre grupos de 30
        orden = np.lexsort((rng.random(n), largo[s, k]))
        origen = np.empty(n, int)
        cortes = np.arange(int(rng.integers(15, 31)), n - 14, 30)
        for g in np.split(orden, cortes):
            vuelta = rng.permutation(g)
            origen[vuelta] = np.roll(vuelta, 1)          # nadie queda en su lugar
        C2[s, k] = latente[k] + desvio[origen]
        E2[s, k] = resto[origen] + desvio[origen] @ b1 + latente[k] @ b2
    return E2, C2


def validar(R, modelos, tamanios, sorteos, a, semilla):
    """Acierto por oración de cada modelo, siempre en bloques que no vio al entrenar."""
    O = R.shape[1]
    sal = {m: {n: [] for n in tamanios} for m in modelos}
    for b, test in enumerate(np.array_split(np.arange(O), a.bloques)):
        dist = np.maximum(test[0] - np.arange(O), np.arange(O) - test[-1])
        entreno = R[:, dist > a.ventana]
        for m in modelos:
            Z = transformar(m, entreno, R[:, test], semilla + b).astype(np.float32)
            rng = np.random.default_rng(semilla + 100 + b)       # mismos grupos para todos
            for n in tamanios:
                sal[m][n].append(D.evaluar(Z, n, sorteos, np.arange(len(test)),
                                           np.zeros(len(test), int), a.vecinos, rng))
    return {m: {n: np.concatenate(v, axis=1) for n, v in d.items()} for m, d in sal.items()}


def correr(E, C, texto, oracion, a, modelos, avisar=print):
    E = reducir(E)
    C = np.stack([P.zscore(c) for c in C])
    for s in range(len(C)):
        con = np.isfinite(C[s]).any(axis=1)
        C[s][con] = np.nan_to_num(C[s][con])
    R = limpiar(E, C, texto, oracion, a.ventana)
    maximo = len(E) // 2
    tam = sorted({n for n in (1, 2, 4, 6, 8, 12, 16) if n < maximo} | {maximo})
    avisar("Entrenando y probando con los datos reales...")
    real = validar(R, modelos, tam, a.sorteos, a, a.semilla)

    latente, partes = D.ajustar_mirada(E, C, texto, oracion, a.ventana)
    rng = np.random.default_rng(a.semilla + 1)
    nulo = {m: [] for m in modelos}
    for k in range(a.permutaciones):
        E2, C2 = artificiales(latente, partes, C[:, :, 4], rng)
        R2 = limpiar(E2, C2, texto, oracion, a.ventana)
        # la red es lenta: se repite menos veces
        ms = [m for m in modelos if m != "red" or k < a.permutaciones_red]
        x = validar(R2, ms, [maximo], a.sorteos_azar, a, a.semilla + 1000 * (k + 1))
        for m in ms:
            nulo[m].append(np.nanmean(x[m][maximo], axis=1))
        if (k + 1) % 10 == 0:
            avisar(f"   filtración: {k + 1} de {a.permutaciones}")

    filas, base = [], real["base"][maximo][0]
    n_base = np.array(nulo["base"])[:, 0]
    bloques = np.array_split(np.arange(len(base)), max(2, len(base) // 10))
    for m in modelos:
        z = np.array(nulo[m])
        for n in tam:
            f = dict(modelo=m, lectores=n, pares=np.nanmean(real[m][n][0]),
                     top1=np.nanmean(real[m][n][1]))
            if n == maximo:
                f.update(filtracion=z[:, 0].mean(), filtracion_p95=np.quantile(z[:, 0], .95),
                         filtracion_top1=z[:, 1].mean(),
                         p=(1 + (z[:, 0] >= f["pares"]).sum()) / (1 + len(z)))
                if m != "base":
                    d = real[m][n][0] - base
                    dz = z[:, 0] - n_base[:len(z)]
                    r = np.random.default_rng(a.semilla + 2)
                    bs = np.array([np.nanmean(d[np.concatenate(
                        [bloques[i] for i in r.integers(0, len(bloques), len(bloques))])])
                        for _ in range(4000)])
                    bs = bs - r.choice(dz, 4000)      # incluye la incertidumbre de la filtración
                    f.update(mejora=np.nanmean(d) - dz.mean(), mejora_bajo=np.quantile(bs, .025),
                             mejora_alto=np.quantile(bs, .975),
                             p_mejora=min(1, (1 + (bs <= 0).sum()) / 4001))
            filas.append(f)
    return pd.DataFrame(filas)


def opciones(args=None):
    ap = argparse.ArgumentParser(description="Modelos chicos que aprenden comparando lectores.")
    ap.add_argument("--resumen", type=Path, default=Path("data/zuco_palabras"))
    ap.add_argument("--tarea", default="NR")
    ap.add_argument("--excluir", nargs="*", default=["YMH"])
    ap.add_argument("--zona", default="todas", choices=["todas", "atras", "adelante"])
    ap.add_argument("--sin-red", action="store_true")
    ap.add_argument("--bloques", type=int, default=6)
    ap.add_argument("--vecinos", type=int, default=10)
    ap.add_argument("--ventana", type=int, default=10)
    ap.add_argument("--sorteos", type=int, default=60)
    ap.add_argument("--sorteos-azar", type=int, default=15)
    ap.add_argument("--permutaciones", type=int, default=100)
    ap.add_argument("--permutaciones-red", type=int, default=20)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("resultados/modelo_lectores"))
    return ap.parse_args(args)


def main():
    a = opciones()
    modelos = list(MODELOS)
    if not a.sin_red:
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            print("No está instalado torch: salteo la red (pip install torch).")
            a.sin_red = True
    if a.sin_red:
        modelos.remove("red")
    print("Leyendo los datos...")
    datos, segmentos, ids = D.cargar(a.resumen, a.tarea, a.excluir, a.zona)
    if len(datos) < 8:
        raise SystemExit(f"Encontré {len(datos)} lectores en {a.resumen}; hacen falta al menos 8.")
    E, C, texto, oracion, _ = D.armar(datos, segmentos, ids)["oracion"]
    del datos, segmentos
    print(f"Electrodos: {a.zona}. {len(E)} lectores, {len(texto)} oraciones")
    res = correr(E, C, texto, oracion, a, modelos)

    fin = res[res.p.notna()].copy()
    con = fin.modelo != "base"
    fin.loc[con, "p_mejora_holm"] = D.holm(fin.loc[con, "p_mejora"])
    a.salida.mkdir(parents=True, exist_ok=True)
    archivo = "resultados.csv" if a.zona == "todas" else f"resultados_{a.zona}.csv"
    res.merge(fin[["modelo", "lectores", "p_mejora_holm"]], how="left").to_csv(
        a.salida / archivo, index=False)

    for col, tit in (("pares", "Acierto por pares (azar 50 %)"), ("top1", "Acierto top-1 (azar 9 %)")):
        print(f"\n{tit} en oraciones no vistas, según lectores por grupo:")
        print((100 * res.pivot(index="lectores", columns="modelo", values=col))[modelos].round(1).to_string())
    print("\nCon todos los lectores:")
    for f in fin.itertuples():
        t = (f"   {f.modelo:7s} {100 * f.pares:.1f} % | filtración {100 * f.filtracion:.1f} %, "
             f"hasta {100 * f.filtracion_p95:.1f} %")
        if f.modelo != "base":
            t += (f" | mejora {100 * f.mejora:+.1f} puntos (IC 95 % {100 * f.mejora_bajo:+.1f} a "
                  f"{100 * f.mejora_alto:+.1f}), p corregido = {f.p_mejora_holm:.3f}")
        print(t)
    si = fin[con & (fin.p_mejora_holm < 0.05)]
    if len(si):
        m = si.loc[si.mejora.idxmax()]
        print(f"\n=> Aprender ayuda. El que más mejora es '{m.modelo}': {100 * m.pares:.1f} %.")
    else:
        print("\n=> Ningún modelo le gana claramente al promedio simple con estos datos.")
    print(f"\nGuardado en {a.salida}/{archivo}")


if __name__ == "__main__":
    main()
