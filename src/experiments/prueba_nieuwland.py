"""
Experimento 6: ¿cuántos lectores hacen falta para reconocer qué oración leyeron?

Datos: Nieuwland et al. (2018), eLife 7:e33468, en NEMAR (nm000228, licencia CC-BY 4.0).
Las palabras aparecen de a una, dos por segundo y en el mismo lugar, así que casi no hay
movimientos de los ojos. Es la prueba chica: 40 personas, 20 de Bristol y 20 de York.

Qué hace, todo en una corrida:
1. Baja de a una persona (unos 6,4 GB en total), guarda un resumen de pocos MB y borra el
   original. Si se corta, volver a correrlo sigue desde donde quedó.
2. Toma la señal EEG de cada palabra en el tiempo: 9 tramos de 50 ms en 26 canales.
3. Arma dos grupos de personas distintas y busca la misma oración entre 11 vecinas.

Solo se usan las palabras anteriores al artículo crítico: son idénticas para todos.

Controles
- Se descuenta, persona por persona, lo que sigue a los parpadeos y movimientos laterales.
- "crudo" descuenta solo el lugar de la palabra en la oración. "limpio" descuenta además el
  largo de la palabra, el de las cuatro anteriores y el de las tres siguientes. Las vecinas
  hacen falta porque el filtrado reparte su respuesta: sin ellas, en datos simulados donde
  solo importaba el largo, la prueba llegaba a 70 % y decía que había señal.
- Dos azares. "corrido": las oraciones de cada persona se corren a otro lugar. "mismo largo":
  cada palabra se cambia por otra con igual largo y una anterior de largo parecido; mide lo
  que se acierta solo por el largo. El p que se informa es el peor de los dos.

Regla fijada antes de ver los datos: se sigue si "limpio", con 20 lectores por grupo, llega
a 65 % de acierto por pares y p < 0,01. Si no, se deja de buscar señal.

Uso
    pip install requests numpy scipy pandas matplotlib
    python src/experiments/prueba_nieuwland.py
"""
import argparse
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

import prueba_desempate as D

URL = os.environ.get("NEMAR_URL", "https://data.nemar.org/nm000228/v1.1.1")
CANALES = ["F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8",
           "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2"]
TRAMOS, PASO = 9, 0.05              # 0 a 450 ms: antes de que aparezca la siguiente
VECINAS = range(-4, 4)              # palabras cuyo largo se descuenta (0 = la propia)
MINIMO = 65.0

# Elegidas antes de ver su EEG: por laboratorio, las 10 primeras de cada lista entre las que
# el estudio original incluyó. (persona, bytes, sha256)
PERSONAS = [
    ("sub-bris01", 130874704, "3ec5aeed31e2dcc446b67999ffc9fc6eca21919025d723b9f1506f3b9d5f9ee0"),
    ("sub-bris02", 132017056, "88a0a441c1b6fa2b59ecfc36114f06862ae141e81ba08bb09580940a9cb853d2"),
    ("sub-bris03", 135292618, "294933c2bbc425429a95dc3f37b05f90846664c5976a645cf80fe53f9999e91d"),
    ("sub-bris04", 132991654, "d036557322bd9d8677907af224ad124da0a22f6d471352610d0ee1a26716f3b9"),
    ("sub-bris05", 128080186, "eed7eb133958b40bdbdbcdfe02d678d8e2e500ba21ddabaf10fc3d976f480386"),
    ("sub-bris06", 135355069, "a94ced83b49e5ba3916027e5ba351e452b57c855d4f74ae78ada7a1f55070c48"),
    ("sub-bris07", 142710379, "a91cf18295ab24959e91daff00d42f72c90dedd845a086a4efb484f3faeec837"),
    ("sub-bris08", 141262600, "0e70e83b780e12fc8cc5979f6a6b91aa643acacd1c8e141fb7bf25b3ed56fa72"),
    ("sub-bris09", 142517929, "1423211d27d98d16cb6c1cb2b9227bc4c1a2ffc8bc6c995398fbc7bf1e1b5b44"),
    ("sub-bris10", 129715960, "32b6e33e5bc5ee88658419e8c7c9250db2940902f8664ce8ec77d804d5da0176"),
    ("sub-bris11", 127971994, "80653e9809cc02649975807cd6c403e2c227ba6be328c7e8afdc5dc3773bfdb2"),
    ("sub-bris12", 146073700, "d6cead6db6fc462dd74fb64b32f91f41372d6719a4df658c5cdb635922fd029d"),
    ("sub-bris13", 136543465, "f9b3081df0336f01b59398c52e9fce89299f0e6a1d261ff836acb96940b3d8b4"),
    ("sub-bris14", 127121929, "8f8fec4b8bd8791df738c78bd85ad20d97dd034833c25e4475104de95a1df47e"),
    ("sub-bris15", 142569694, "b5b910641e3cd637df05bf2d8e7cd1470be3692147a5d1f6a6e5d8524cfe4951"),
    ("sub-bris16", 140877712, "2b51016abf2c2d241cd0e2b66a6890dac6522fc4f83bd57fbd46dd5c946dd104"),
    ("sub-bris17", 129527554, "175ad955a998042b035bcca8189c07024544b0d5d32eaa28dec97d6c91965a5f"),
    ("sub-bris18", 138861379, "c154b7d37158881435286bbf5737a5cf3fba97a1b9b750794d81684ca3d7217a"),
    ("sub-bris19", 129431329, "063cce04f013eaeb2f28e64f83d1226fae521de3e987b4bc61306693ea412407"),
    ("sub-bris20", 137120779, "73652cd8baa6434d12b75fe71131e07243175c070dd54b38f34004148072357e"),
    ("sub-york1", 223952300, "ab715174dd447de176c60de78d60a5a9ebe4eae4633c290b415a2e51c1119a8f"),
    ("sub-york2", 181301996, "f5cf2d4b13c0407c8deff397a18273b1eda62d54fa00914e4a0b48ff3bcdfc92"),
    ("sub-york3", 197076146, "d728fbe9cc143aa912ab829a0c1338d9164848ddd9a893c23d1afc49ed29525d"),
    ("sub-york4", 186662876, "0bee458aab3eba07065022a9ef5ee9c4f8fb754fa9d8d27a4a14edf12b286420"),
    ("sub-york5", 190431488, "300141ed6afbcde0587d8d7074196ccc0c537eadbd87af74db4a67fbb1196ac8"),
    ("sub-york6", 204216674, "3cb1074b5b3b3eb28117f6943b4f0db6d7bd492cc7e3dfeabae2ab98f5993c5a"),
    ("sub-york7", 188943878, "c89ed7c946409b04aa8110860c8a1d85cd05a6f0d4562fbd14e7e44878b5b46f"),
    ("sub-york8", 183087074, "8c96e15e0c73ee44594d238b201f4589c32a6c4bcd259f5668a1e12d0b2b9bba"),
    ("sub-york9", 188745530, "d7844487f12b943575b0e96524b466e2500446cd2e326b5a5d647bc2f9893b81"),
    ("sub-york10", 191324054, "04ca794dd7e72a4613d10905900b4dc76ca027ce8f442823923c4f4ffc04dddd"),
    ("sub-york12", 211258028, "7068fb3880abe5d37160bb8b405f1a743ddaacffcce77399c0fbcbd67899c428"),
    ("sub-york13", 201043106, "09158e9c2bc91f3e37e9b7a182d963db35495718be2e686998ec135eccc763de"),
    ("sub-york14", 178332260, "5a1e72523cbeceedbfa31b38dd2530405e07c7c47eebfcf431252679f3a14d30"),
    ("sub-york15", 170596688, "8fba4c0d066119d145319c90f571c05083c0dcfa70da61a536884b3d11d9f8be"),
    ("sub-york16", 164343755, "b0ec41d0752aa7a30521c7f52bf19f754839d9d825ab94b0da1e41b035657afa"),
    ("sub-york17", 166332206, "4e01a95be18fe55a0bbe933564814a8bef0d1b12f176c536d728354ffabc86c9"),
    ("sub-york18", 172381820, "3bf2076425a795a459eba493bd1a3448e219ca8860d9458fcddf41c2c9618ddc"),
    ("sub-york19", 173671082, "6484e908b849a0c64a126b59651c2f4d72f539ae19aa29d606b97c9531276cd6"),
    ("sub-york20", 180117392, "4dedd7bf5e70048041c73959fa253c9d363a69c8a5de875aec69d78dc54460cb"),
    ("sub-york23", 174464474, "432604d7dc7ae06a67af5887fecf273aa2186c0bd79d6c0e76aea76e7f2d2c7b"),
]


# ---------------------------------------------------------------- de cada persona a palabras

def leer_bdf(ruta):
    """Abre un BDF (24 bits) y devuelve la frecuencia y una función que lee un canal."""
    with open(ruta, "rb") as f:
        cab = f.read(256)
        ns = int(cab[252:256])
        h = f.read(256 * ns)
    campo, p = {}, 0
    for nombre, n in (("canal", 16), ("_a", 80), ("_b", 8), ("fmin", 8), ("fmax", 8), ("dmin", 8),
                      ("dmax", 8), ("_c", 80), ("muestras", 8), ("_d", 32)):
        campo[nombre] = [h[p + i * n:p + (i + 1) * n].decode("latin1").strip() for i in range(ns)]
        p += ns * n
    m = np.array(campo["muestras"], int)
    inicio = int(cab[184:192])
    registro = int(m.sum()) * 3
    total = (os.path.getsize(ruta) - inicio) // registro
    crudo = np.memmap(ruta, np.uint8, "r", inicio, (total, registro))
    desde = np.r_[0, np.cumsum(m)] * 3
    dur = float(cab[244:252])

    def canal(nombre):
        i = campo["canal"].index(nombre)
        b = np.asarray(crudo[:, desde[i]:desde[i + 1]]).reshape(-1, 3).astype(np.int32)
        x = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(x >= 1 << 23, x - (1 << 24), x)
        fmin, fmax = float(campo["fmin"][i]), float(campo["fmax"][i])
        dmin, dmax = float(campo["dmin"][i]), float(campo["dmax"][i])
        return (x - dmin) * (fmax - fmin) / (dmax - dmin) + fmin

    i = campo["canal"].index("Fz")
    return m[i] / dur, canal


def marcas(eventos):
    """[(ítem, instantes de las palabras anteriores al artículo)], en orden de lectura."""
    v = pd.to_numeric(eventos["value"], errors="coerce").to_numpy()
    t = eventos["onset"].to_numpy(float)
    sal = []
    for i in np.flatnonzero((v >= 201) & (v <= 204)):       # 201 a 204: artículo crítico
        item = next((int(v[j]) - 100 for j in range(i + 1, min(i + 5, len(v)))
                     if 101 <= v[j] <= 180), None)
        js, j = [], i - 1
        previo = t[i]
        while j >= 0 and v[j] in (254, 255) and previo - t[j] < 0.7:
            js.append(t[j])
            previo = t[j]
            j -= 1
        sal.append((item, js[::-1]))
    return sal


def resumir(ruta_bdf, eventos):
    from scipy.signal import butter, sosfiltfilt
    fs, canal = leer_bdf(ruta_bdf)
    textos = {int(i): c.split() for i, c in
              eventos[["item_number", "sentence_context"]].dropna().drop_duplicates().to_numpy()}
    sos = butter(4, [0.5, 30], "bandpass", fs=fs, output="sos")
    ve = lambda n: sosfiltfilt(sos, canal(n)).astype(np.float32)
    X = np.stack([ve(c) for c in CANALES])
    # ojos: parpadeos (frente) y movimientos laterales (sienes), antes de cambiar la referencia
    ojos = np.stack([ve("Fp1") + ve("Fp2") - 2 * X[CANALES.index("Cz")],
                     X[CANALES.index("F7")] - X[CANALES.index("F8")]]).astype(float)
    # referencia promedio, sin los canales rotos
    de = np.log(X.std(axis=1) + 1e-12)
    mad = np.median(np.abs(de - np.median(de))) + 1e-6
    sanos = np.abs(de - np.median(de)) < max(5 * mad, 0.7)
    X -= X[sanos].mean(axis=0)
    ojos -= ojos.mean(axis=1, keepdims=True)
    A = ojos @ ojos.T
    for k in range(len(X)):
        X[k] -= (np.linalg.solve(A, ojos @ X[k].astype(float)) @ ojos).astype(np.float32)
    X[~sanos] = 0
    suma = np.concatenate([np.zeros((len(X), 1)), np.cumsum(X, axis=1, dtype=float)], axis=1)
    d = {k: [] for k in ("item", "orden", "posicion", "palabra", "eeg")}
    borde = np.round(np.arange(TRAMOS + 1) * PASO * fs).astype(int)
    for orden, (item, ts) in enumerate(marcas(eventos)):
        palabras = textos.get(item)
        if palabras is None or len(palabras) != len(ts):
            continue                                        # marcas incompletas: se descarta
        for q, (w, t) in enumerate(zip(palabras, ts)):
            b = int(round(t * fs)) + borde
            if b[-1] >= suma.shape[1]:
                continue
            d["item"].append(item)
            d["orden"].append(orden)
            d["posicion"].append(q)
            d["palabra"].append(w)
            d["eeg"].append(((suma[:, b[1:]] - suma[:, b[:-1]]) / np.diff(b)).ravel())
    return {"item": np.array(d["item"], int), "orden": np.array(d["orden"], int),
            "posicion": np.array(d["posicion"], int), "palabra": np.array(d["palabra"], str),
            "eeg": np.array(d["eeg"], np.float32), "sanos": sanos}


def preparar_personas(salida, conservar):
    import requests
    from bajar_zuco import bajar
    salida.mkdir(parents=True, exist_ok=True)
    for i, (s, tam, sha) in enumerate(PERSONAS, 1):
        listo = salida / f"{s}.npz"
        if listo.exists():
            continue
        print(f"[{i}/{len(PERSONAS)}] {s}", flush=True)
        base = f"{URL}/{s}/eeg/{s}_task-delong_"
        r = requests.get(base + "events.tsv", timeout=60)
        r.raise_for_status()
        eventos = pd.read_csv(io.StringIO(r.text), sep="\t", low_memory=False)
        bdf = salida / f"{s}.bdf"
        if not bdf.exists():
            bajar({"attributes": {"name": s, "size": tam, "extra": {"hashes": {"sha256": sha}}},
                   "links": {"download": base + "eeg.bdf"}}, bdf)
        datos = resumir(bdf, eventos)
        tmp = salida / f"{s}_tmp.npz"
        np.savez_compressed(tmp, **datos)
        tmp.replace(listo)
        print(f"   {len(datos['palabra'])} palabras, canales rotos: {int((~datos['sanos']).sum())}")
        if not conservar:
            bdf.unlink()


# ---------------------------------------------------------------- análisis

def armar(salida):
    """EEG [persona, palabra, variable], con las oraciones en el orden en que se leyeron."""
    datos = []
    for s, *_ in PERSONAS:
        with np.load(salida / f"{s}.npz") as z:
            datos.append({k: z[k] for k in z.files})
    orden, texto = {}, {}
    for d in datos:
        for it, o, q, w in zip(d["item"], d["orden"], d["posicion"], d["palabra"]):
            orden.setdefault(it, []).append(o)
            texto[(it, q)] = w
    items = sorted(orden, key=lambda it: np.median(orden[it]))
    lugar = {it: i for i, it in enumerate(items)}
    fichas = sorted(texto, key=lambda k: (lugar[k[0]], k[1]))
    indice = {k: t for t, k in enumerate(fichas)}
    X = np.full((len(datos), len(fichas), datos[0]["eeg"].shape[1]), np.nan, np.float32)
    for s, d in enumerate(datos):
        t = [indice[k] for k in zip(d["item"], d["posicion"])]
        x = d["eeg"].astype(float)
        c = x - np.median(x, axis=0)
        mad = 1.4826 * np.median(np.abs(c), axis=0)
        X[s, t] = np.where(mad > 0, np.clip(c / np.where(mad > 0, mad, 1), -5, 5), 0)
    return (X, np.array([lugar[k[0]] for k in fichas]), np.array([k[1] for k in fichas]),
            [texto[k] for k in fichas])


def letras(palabras, oracion, salto=0):
    """Largo de la palabra que está a `salto` lugares (0 si cae fuera de la oración)."""
    n = np.array([sum(c.isalnum() for c in w) for w in palabras])
    j = np.arange(len(n)) + salto
    dentro = (j >= 0) & (j < len(n))
    j = np.clip(j, 0, len(n) - 1)
    return np.where(dentro & (oracion[j] == oracion), n[j], 0)


def descontar(X, M):
    """Saca de cada persona lo que explican las columnas de M."""
    R = np.full_like(X, np.nan)
    for s in range(len(X)):
        ok = np.isfinite(X[s]).all(axis=1)
        A = M[ok].T @ M[ok] + 1e-3 * ok.sum() * np.eye(M.shape[1]) / 100
        R[s, ok] = X[s, ok] - M[ok] @ np.linalg.solve(A, M[ok].T @ X[s, ok].astype(float))
    return R


def una_por_valor(v, tope):
    v = np.minimum(v, tope)
    return (v[:, None] == np.unique(v)[None]).astype(float)


def corrido(R, oracion, posicion, rng):
    """Corre las oraciones de cada persona a otro lugar de la sesión."""
    O, L = oracion.max() + 1, posicion.max() + 1
    S = np.full_like(R, np.nan)
    for s in range(len(R)):
        caja = np.full((O, L, R.shape[2]), np.nan, np.float32)
        caja[oracion, posicion] = R[s]
        S[s] = np.roll(caja, int(rng.integers(6, O - 5)), axis=0)[oracion, posicion]
    return S


def mismo_largo(R, n, previa, rng):
    """Cambia cada palabra por otra del mismo largo, con una anterior de largo parecido."""
    grupo = np.minimum(n, 10) * 10 + np.digitize(previa, [1, 4, 6])
    S = np.full_like(R, np.nan)
    for s in range(len(R)):
        for g in np.unique(grupo):
            k = np.flatnonzero((grupo == g) & np.isfinite(R[s]).all(axis=1))
            S[s, k] = R[s, rng.permutation(k)]
    return S


def analizar(X, oracion, posicion, palabras, a, avisar=print):
    n, previa = letras(palabras, oracion), letras(palabras, oracion, -1)
    lugar = una_por_valor(posicion, 15)
    largo = np.hstack([una_por_valor(letras(palabras, oracion, k), 10) for k in VECINAS])
    versiones = {"crudo": descontar(X, lugar), "limpio": descontar(X, np.c_[lugar, largo])}
    maximo = len(X) // 2
    tam = sorted({k for k in (1, 2, 4, 8, 12, 16) if k < maximo} | {maximo})
    filas = []
    for v, R in versiones.items():
        rng = np.random.default_rng(a.semilla)
        for k in tam:
            pares, top = D.evaluar(R, k, a.sorteos, oracion, posicion, a.vecinos, rng)
            filas.append(dict(version=v, lectores=k, pares=np.nanmean(pares), top1=np.nanmean(top)))
        ult = filas[-1]
        bloques = np.array_split(np.arange(len(pares)), max(2, len(pares) // 5))
        bs = [np.nanmean(pares[np.concatenate([bloques[i] for i in
                                              rng.integers(0, len(bloques), len(bloques))])])
              for _ in range(2000)]
        ult.update(ic_bajo=np.quantile(bs, .025), ic_alto=np.quantile(bs, .975))
        nulos = {"corrido": [], "mismo_largo": []}
        for i in range(a.permutaciones):
            for nombre, S in (("corrido", corrido(R, oracion, posicion, rng)),
                              ("mismo_largo", mismo_largo(R, n, previa, rng))):
                x = D.evaluar(S, maximo, a.sorteos_azar, oracion, posicion, a.vecinos, rng)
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
    for v, color, marca, etq in (("crudo", "#9aa5b1", "s", "EEG sin descontar el largo"),
                                 ("limpio", "#1f6feb", "o", "EEG limpio")):
        d = res[res.version == v]
        ax.plot(d.lectores, 100 * d.pares, marker=marca, color=color, label=etq)
    ax.axhline(50, color="black", ls="--", lw=1, label="Azar")
    ax.axhline(MINIMO, color="#d97706", ls=":", lw=1.5, label="Mínimo fijado")
    ax.set_xticks(sorted(res.lectores.unique()))
    ax.set_xlabel("Lectores combinados en cada grupo")
    ax.set_ylabel("Acierto por pares (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def opciones(args=None):
    ap = argparse.ArgumentParser(description="¿Cuántos lectores hacen falta? Prueba chica.")
    ap.add_argument("--datos", type=Path, default=Path("data/nieuwland"))
    ap.add_argument("--conservar", action="store_true", help="no borrar los EEG originales")
    ap.add_argument("--vecinos", type=int, default=10)
    ap.add_argument("--sorteos", type=int, default=60)
    ap.add_argument("--sorteos-azar", type=int, default=10)
    ap.add_argument("--permutaciones", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("resultados/prueba_nieuwland"))
    return ap.parse_args(args)


def main():
    a = opciones()
    preparar_personas(a.datos, a.conservar)
    X, oracion, posicion, palabras = armar(a.datos)
    print(f"{len(X)} lectores, {oracion.max() + 1} oraciones, {len(palabras)} palabras")
    res = analizar(X, oracion, posicion, palabras, a)
    a.salida.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.salida / "resultados.csv", index=False)
    grafico(res, a.salida / "curva.png")

    for col, tit in (("pares", "Acierto por pares (azar 50 %)"), ("top1", "Acierto top-1 (azar cerca de 9 %)")):
        print(f"\n{tit}, según lectores por grupo:")
        print((100 * res.pivot(index="lectores", columns="version", values=col)).round(1).to_string())
    print("\nCon todos los lectores:")
    fin = res[res.p.notna()].set_index("version")
    for v, f in fin.iterrows():
        print(f"   {v:7s} {100 * f.pares:.1f} % (IC 95 % {100 * f.ic_bajo:.1f} a {100 * f.ic_alto:.1f}) | "
              f"corrido {100 * f.azar_corrido:.1f} %, hasta {100 * f.azar_corrido_p95:.1f} % | "
              f"mismo largo {100 * f.azar_mismo_largo:.1f} %, hasta {100 * f.azar_mismo_largo_p95:.1f} % | "
              f"p = {f.p:.3f}")
    f = fin.loc["limpio"]
    if f.p < 0.01 and 100 * f.pares >= MINIMO:
        print(f"\n=> PASA: {100 * f.pares:.1f} % (mínimo {MINIMO:.0f} %). Seguimos con este dataset.")
    elif f.p < 0.01:
        print(f"\n=> NO PASA: hay señal, pero {100 * f.pares:.1f} % no llega a {MINIMO:.0f} %.")
    else:
        print("\n=> NO PASA: no se distingue del azar.")
    print(f"\nGuardado en {a.salida}/: resultados.csv y curva.png")


if __name__ == "__main__":
    main()
