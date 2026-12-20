"""
¿Por qué cayó el acierto al borrar los patrones de EEG ligados a la mirada?

En modelo_lectores.py se borran 6 patrones de EEG que siguen a la mirada y al texto, y el
promedio simple bajó de 57,6 % a 52,1 %. Hay dos explicaciones posibles:

a) La señal compartida estaba justo en esos patrones: venía de la mirada más de lo que
   estimó la prueba de desempate, o usa los mismos patrones de EEG que ella.
b) Esos patrones son fuertes, y borrar 6 cualesquiera igual de fuertes habría bajado lo mismo.

Cómo se separan: se borran muchas veces 6 patrones de control, con la misma fuerza que los
de la mirada pero con otra forma, y se compara la caída.

Regla fijada antes de correr: la caída esperable es la de un control más la filtración que
se pierde al borrar (medida con lectores artificiales). Si la caída real supera a esa suma
con p < 0,01, la señal está ligada a los patrones de la mirada (a). Si no, no se distingue
de (b). Sin sumar la filtración, la regla daba (a) hasta con puro ruido.

Cada patrón es una combinación de los 64 componentes del EEG. El control le cambia al azar
el signo a cada componente: pesa lo mismo en cada uno, pero apunta a otro lado. Si ambos se
parecen demasiado el control no sirve; por eso se informa el parecido (0 a 1).

Uso
    python src/experiments/diagnostico_patrones.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import modelo_lectores as M
import prueba_desempate as D
import prueba_lectores as P


def patrones_mirada(E, C, texto, oracion, ventana, cuantos):
    """Los mismos patrones que borra modelo_lectores.py, sin borrarlos."""
    antes = M.PATRONES
    R = D.limpiar(E, C, texto, oracion, ventana)
    M.PATRONES = cuantos
    try:
        # limpiar() devuelve R sin los patrones: la diferencia está en el espacio que ocupan
        dif = R - M.limpiar(E, C, texto, oracion, ventana)
    finally:
        M.PATRONES = antes
    X = dif[np.isfinite(dif).all(axis=2)].astype(float)
    _, V = np.linalg.eigh(X.T @ X)
    return R, V[:, ::-1][:, :cuantos].T


def borrar(R, V):
    return (R - (R @ V.T) @ V).astype(np.float32)


def acierto(R, n, a, semilla):
    O = R.shape[1]
    x = D.evaluar(R.astype(np.float32), n, a.sorteos, np.arange(O), np.zeros(O, int), a.vecinos,
                  np.random.default_rng(semilla))        # siempre los mismos grupos
    return np.nanmean(x[0])


def correr(E, C, texto, oracion, a, avisar=print):
    E = M.reducir(E)
    C = np.stack([P.zscore(c) for c in C])
    for s in range(len(C)):
        con = np.isfinite(C[s]).any(axis=1)
        C[s][con] = np.nan_to_num(C[s][con])
    n = len(E) // 2
    R, V = patrones_mirada(E, C, texto, oracion, a.ventana, M.PATRONES)
    X = R[np.isfinite(R).all(axis=2)]
    varianza = lambda W: float(((X @ W.T) ** 2).sum() / (X ** 2).sum())

    versiones = {"todo": lambda r, v: r,
                 "sin_mirada": lambda r, v: borrar(r, v),
                 "solo_mirada": lambda r, v: (r @ v.T) @ v}
    real = {k: acierto(f(R, V), n, a, a.semilla) for k, f in versiones.items()}

    avisar("Borrando patrones de control...")
    rng = np.random.default_rng(a.semilla + 1)
    control, parecido, var_c = [], [], []
    for _ in range(a.controles):
        W = V * rng.choice([-1.0, 1.0], V.shape[1])
        control.append(acierto(borrar(R, W), n, a, a.semilla))
        parecido.append(((V @ W.T) ** 2).sum() / len(V))
        var_c.append(varianza(W))
    control = np.array(control)

    latente, partes = D.ajustar_mirada(E, C, texto, oracion, a.ventana)
    nulo = {k: [] for k in versiones}
    for k in range(a.permutaciones):
        E2, C2 = M.artificiales(latente, partes, C[:, :, 4], rng)
        R2, V2 = patrones_mirada(E2, C2, texto, oracion, a.ventana, M.PATRONES)
        for v, f in versiones.items():
            nulo[v].append(acierto(f(R2, V2), n, a, a.semilla + k + 1))
        if (k + 1) % 25 == 0:
            avisar(f"   filtración: {k + 1} de {a.permutaciones}")

    filas = [dict(version=k, pares=real[k], filtracion=np.mean(nulo[k]),
                  filtracion_p95=np.quantile(nulo[k], .95),
                  p=(1 + (np.array(nulo[k]) >= real[k]).sum()) / (1 + a.permutaciones))
             for k in versiones]
    filas.append(dict(version="sin_control", pares=control.mean(),
                      control_p05=np.quantile(control, .05), control_p95=np.quantile(control, .95)))
    caida_real = real["todo"] - real["sin_mirada"]
    caida_nula = np.array(nulo["todo"]) - np.array(nulo["sin_mirada"])
    esperable = ((real["todo"] - control)[:, None] + caida_nula[None]).ravel()
    queda = (real["sin_mirada"] - np.mean(nulo["sin_mirada"]))
    habia = (real["todo"] - np.mean(nulo["todo"]))
    caida = dict(caida_mirada=caida_real, caida_control=real["todo"] - control.mean(),
                 caida_filtracion=caida_nula.mean(), esperable_p95=np.quantile(esperable, .95),
                 p_caida=(1 + (esperable >= caida_real).sum()) / (1 + len(esperable)),
                 habia=habia, queda=queda,
                 varianza_mirada=varianza(V), varianza_control=np.mean(var_c),
                 parecido=np.mean(parecido))
    return pd.DataFrame(filas), caida


def opciones(args=None):
    ap = argparse.ArgumentParser(description="¿La señal está en los patrones de la mirada?")
    ap.add_argument("--resumen", type=Path, default=Path("data/zuco_palabras"))
    ap.add_argument("--tarea", default="NR")
    ap.add_argument("--excluir", nargs="*", default=["YMH"])
    ap.add_argument("--vecinos", type=int, default=10)
    ap.add_argument("--ventana", type=int, default=10)
    ap.add_argument("--sorteos", type=int, default=40)
    ap.add_argument("--controles", type=int, default=200)
    ap.add_argument("--permutaciones", type=int, default=100)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("resultados/diagnostico_patrones"))
    return ap.parse_args(args)


def main():
    a = opciones()
    print("Leyendo los datos...")
    datos, segmentos, ids = D.cargar(a.resumen, a.tarea, a.excluir)
    if len(datos) < 8:
        raise SystemExit(f"Encontré {len(datos)} lectores en {a.resumen}; hacen falta al menos 8.")
    E, C, texto, oracion, _ = D.armar(datos, segmentos, ids)["oracion"]
    del datos, segmentos
    print(f"{len(E)} lectores, {len(texto)} oraciones")
    res, c = correr(E, C, texto, oracion, a)
    a.salida.mkdir(parents=True, exist_ok=True)
    res.assign(**c).to_csv(a.salida / "resultados.csv", index=False)

    r = res.set_index("version")
    print(f"\nAcierto por pares con {len(E) // 2} lectores por grupo (azar 50 %):")
    for k, t in (("todo", "Con todos los patrones"),
                 ("sin_mirada", "Sin los 6 de la mirada"),
                 ("solo_mirada", "Solo los 6 de la mirada")):
        print(f"   {t:26s} {100 * r.pares[k]:.1f} % | filtración {100 * r.filtracion[k]:.1f} %, "
              f"hasta {100 * r.filtracion_p95[k]:.1f} % | p = {r.p[k]:.3f}")
    print(f"   {'Sin 6 de control':26s} {100 * r.pares['sin_control']:.1f} % "
          f"(90 % entre {100 * r.control_p05['sin_control']:.1f} y {100 * r.control_p95['sin_control']:.1f})")
    print(f"\nLos 6 de la mirada son el {100 * c['varianza_mirada']:.0f} % de la variación del EEG; "
          f"los de control, el {100 * c['varianza_control']:.0f} %. Parecido: {c['parecido']:.2f}")
    print(f"Caída al borrar los de la mirada: {100 * c['caida_mirada']:.1f} puntos. Esperable: "
          f"{100 * (c['caida_control'] + c['caida_filtracion']):.1f} (control "
          f"{100 * c['caida_control']:.1f} + filtración {100 * c['caida_filtracion']:.1f}), "
          f"hasta {100 * c['esperable_p95']:.1f}. p = {c['p_caida']:.3f}")
    print(f"Señal por encima de la filtración: {100 * c['habia']:.1f} puntos antes de borrar, "
          f"{100 * c['queda']:.1f} después")
    if c["parecido"] > 0.7:
        print("\n=> El control se parece demasiado a los patrones de la mirada: no se puede decidir.")
    elif c["p_caida"] < 0.01:
        print("\n=> La señal compartida está ligada a los patrones de la mirada.")
    else:
        print("\n=> No se distingue de borrar 6 patrones cualesquiera igual de fuertes.")
    print(f"\nGuardado en {a.salida}/resultados.csv")


if __name__ == "__main__":
    main()
