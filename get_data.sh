#!/bin/bash
# Baja de ZuCo 2.0 (https://osf.io/2urht/) solo la lectura normal, ya resumida por palabra.
# La versión anterior clonaba el proyecto entero, buscaba una carpeta "dropbox" que hoy no
# existe (se llama "osfstorage") y después borraba lo descargado.
set -e
pip install requests h5py numpy pandas matplotlib
python src/experiments/bajar_zuco.py "$@"
