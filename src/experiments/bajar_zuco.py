"""
Baja de ZuCo 2.0 solo lo que usa la prueba: los 18 .mat de lectura normal (unos 34 GB).

Va de a un lector: baja el .mat (entre 1,2 y 2,5 GB), guarda un resumen por palabra de
pocos MB en --salida y borra el .mat que acaba de bajar. Así alcanza con unos 5 GB libres.
Si se corta, volvé a correrlo: sigue desde donde quedó.

    pip install requests h5py numpy pandas
    python src/experiments/bajar_zuco.py                 # los 18 lectores
    python src/experiments/bajar_zuco.py --cantidad 8    # los 8 más livianos, para empezar
    python src/experiments/bajar_zuco.py --conservar     # no borra los .mat

Datos: ZuCo 2.0, Hollenstein et al. (LREC 2020), https://osf.io/2urht/
"""
import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import requests

from prueba_lectores import palabras_mat

API = os.environ.get("OSF_API", "https://api.osf.io/v2")
CARPETA = ["task1 - NR", "Matlab files"]


def listar(url):
    """Todas las entradas de una carpeta de OSF, página por página."""
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        d = r.json()
        yield from d["data"]
        url = d["links"].get("next")


def buscar_archivos():
    url = f"{API}/nodes/2urht/files/osfstorage/"
    for nombre in CARPETA:
        hija = next((e for e in listar(url) if e["attributes"]["name"] == nombre), None)
        if hija is None:
            raise SystemExit(f"No encontré la carpeta '{nombre}' en OSF. Puede haber cambiado: "
                             "mirá https://osf.io/2urht/files/osfstorage")
        url = hija["relationships"]["files"]["links"]["related"]["href"]
    return [e for e in listar(url) if e["attributes"]["name"].endswith("_NR.mat")]


def bajar(entrada, destino, intentos=8):
    """Descarga con reanudación y verificación de tamaño y suma de control (md5 o sha256)."""
    a = entrada["attributes"]
    url = entrada["links"].get("download") or entrada["links"]["upload"]
    sumas = (a.get("extra") or {}).get("hashes") or {}
    tipo = "md5" if sumas.get("md5") else "sha256"
    parcial = destino.with_suffix(".parcial")
    for intento in range(intentos):
        hecho = parcial.stat().st_size if parcial.exists() else 0
        if hecho < a["size"]:
            try:
                with requests.get(url, stream=True, timeout=60,
                                  headers={"Range": f"bytes={hecho}-"} if hecho else {}) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        hecho = 0              # el servidor no reanudó: empezar de cero
                    with open(parcial, "ab" if hecho else "wb") as f:
                        for parte in r.iter_content(1 << 20):
                            f.write(parte)
                            hecho += len(parte)
                            print(f"\r   {hecho / 1e9:.2f} de {a['size'] / 1e9:.2f} GB",
                                  end="", flush=True)
            except requests.RequestException as e:
                print(f"\n   se cortó ({type(e).__name__}); reintento", flush=True)
                time.sleep(min(60, 2 ** intento))
                continue
            print()
        if hecho == a["size"]:
            h = hashlib.new(tipo)
            with open(parcial, "rb") as f:
                for parte in iter(lambda: f.read(1 << 20), b""):
                    h.update(parte)
            if not sumas.get(tipo) or h.hexdigest() == sumas[tipo]:
                parcial.replace(destino)
                return
            print("   el archivo llegó dañado; lo bajo de nuevo", flush=True)
            parcial.unlink()
        elif hecho > a["size"]:
            parcial.unlink()
    raise SystemExit(f"No pude bajar {a['name']}. Volvé a correr el script para seguir.")


def main():
    ap = argparse.ArgumentParser(description="Baja y resume ZuCo 2.0 (lectura normal).")
    ap.add_argument("--cantidad", type=int, help="bajar solo los N archivos más livianos")
    ap.add_argument("--conservar", action="store_true", help="no borrar los .mat")
    ap.add_argument("--mat", type=Path, default=Path("data/Matlabfiles"))
    ap.add_argument("--salida", type=Path, default=Path("data/zuco_palabras"))
    a = ap.parse_args()
    a.mat.mkdir(parents=True, exist_ok=True)
    a.salida.mkdir(parents=True, exist_ok=True)

    archivos = sorted(buscar_archivos(), key=lambda e: e["attributes"]["size"])
    archivos = archivos[:a.cantidad]
    print(f"{len(archivos)} archivos, {sum(e['attributes']['size'] for e in archivos) / 1e9:.1f} GB")
    for i, e in enumerate(archivos, 1):
        nombre = e["attributes"]["name"]
        resumen = a.salida / nombre.replace(".mat", ".npz")
        print(f"[{i}/{len(archivos)}] {nombre}")
        if resumen.exists():
            print("   ya está resumido")
            continue
        mat = a.mat / nombre
        propio = not mat.exists()
        if propio:
            bajar(e, mat)
        datos = palabras_mat(mat)
        temporal = resumen.with_name(resumen.stem + "_tmp.npz")
        np.savez_compressed(temporal, **datos)
        temporal.replace(resumen)
        print(f"   {len(datos['palabra'])} palabras leídas, {resumen.stat().st_size / 1e6:.0f} MB")
        if propio and not a.conservar:
            mat.unlink()
    print(f"\nListo. Ahora:\n  python src/experiments/prueba_lectores.py --resumen {a.salida}")


if __name__ == "__main__":
    main()
