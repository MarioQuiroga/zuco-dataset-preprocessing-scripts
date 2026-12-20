# zuco-dataset-preprocessing-scripts

## Install
```
virtualenv venv -p 3.10
source venv/bin/activate
pip install -r requirements.txt
```
## Get data
```
bash get_data.sh                  # los 18 lectores: unos 34 GB de descarga, 5 GB libres
bash get_data.sh --cantidad 8     # los 8 más livianos, para empezar
```

## Experimentos en curso: combinar lectores
Qué se probó, por qué y qué dio cada paso: [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md). Ahí están también los comandos.

## Objetivos del proyecto (etapa anterior)
El objetivo del proyecto consiste en entrenar y testear distintos modelos para la clasificación de palabras a partir de datos EEG de personas leyendo textos en voz baja. Se crearán diferentes notebooks, representando todo el estudio hecho sobre el dataset:
* Preprocesamiento: Notebook para explicar y crear los archivos que serán utilizados en el entrenamiento del modelo.
* Obtención y formateo de los datos para los diferentes modelos a ajustar.
* Ajuste de un modelo de clasificación simple basado en una red neuronal.
* Ajuste de un modelo de atención con cabezales de atención para las diferentes bandas en los datos EEG.
* Ajuste de una GAN.

Estos modelos deben ajustarse para obtener embeddings de señales EEG que sean parecidos a los embeddings de las palabras de esos datos EEG. Luego, se usará el motor de búsqueda Faiss para obtener las palabras en la clasificación.
