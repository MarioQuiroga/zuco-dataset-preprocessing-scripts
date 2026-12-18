# zuco-dataset-preprocessing-scripts — Contexto del proyecto

> Documento de referencia para usar como base de conocimiento (knowledge base). Complementa el volcado de código plano (`proyecto_resumido.txt` / `codigo_completo.txt`) explicando **qué es** cada pieza, **cómo se relacionan** y **por qué existen**.

## 1. Qué es el proyecto

Es el código de una **tesis de grado** cuyo objetivo es entrenar modelos que conviertan señales EEG (electroencefalograma) — capturadas mientras una persona lee palabras en silencio — en **embeddings semánticos de texto**. La idea final es "decodificar" qué palabra estaba leyendo una persona a partir de su actividad cerebral, usando búsqueda por similitud de embeddings (Faiss) en vez de una clasificación tradicional de N clases fijas.

Flujo conceptual de la tesis:

```
Señal EEG (por palabra, por banda de frecuencia)  →  modelo EEG→embedding  →  embedding predicho
Palabra real                                       →  modelo de lenguaje    →  embedding "target"
                                                    →  comparar (cosine / Faiss) → ¿coincide la palabra?
```

Los objetivos declarados en el `README.md` son:
1. Preprocesamiento del dataset (extraer y formatear datos para entrenar).
2. Ajustar un modelo de clasificación simple (red neuronal).
3. Ajustar un modelo de atención (attention heads por banda EEG: alpha/beta/gamma/theta).
4. Ajustar una GAN (mencionada como objetivo, sin implementación visible en el código actual).
5. Usar Faiss para hacer la búsqueda semántica final (embedding EEG → palabra más cercana).

## 2. El dataset: ZuCo

- **ZuCo** (Zurich Cognitive Language Processing Corpus): dataset público de EEG + eye-tracking de personas leyendo oraciones en inglés en silencio (tareas *NR* = normal reading, *TSR* = task-specific reading, etc.).
- Se descarga desde OSF (`https://osf.io/2urht/`) con `get_data.sh` (usa `osfclient`) o manualmente, y se guarda en `data/` (carpeta **no versionada**, ver `.gitignore`).
- Formato original: archivos `.mat` (MATLAB, formato HDF5 v7.3) organizados por sujeto/tarea. Contienen, por oración y por palabra dentro de la oración:
  - **Features de fijación ocular (eye-tracking)**: `FFD` (first fixation duration), `GD` (gaze duration), `GPT` (go-past time), `TRT` (total reading time), `SFD` (single fixation duration), `nFixations`.
  - **Features EEG agregadas por banda de frecuencia**, cruzadas con esos mismos eventos de fijación: p. ej. `FFD_a1`, `FFD_a1_diff`, `FFD_b1`, `FFD_g1`, `FFD_t1`, etc. (bandas alpha/beta/gamma/theta, con variantes 1/2 y su "diff").
  - EEG e eye-tracking crudos (`rawEEG`, `rawET`), no usados directamente en el pipeline actual (se prioriza lo agregado).
  - El listado completo de claves posibles por palabra está documentado en [word_level_feature_keys.json](word_level_feature_keys.json) (dump literal de las keys que expone h5py para cada `wordData`).

## 3. Pipeline end-to-end

```
data/*.mat (HDF5/MATLAB, por sujeto)
        │  src/preprocessing/helpers/read_matlab_files_to_csv.py (getWordLevelData, word_level_data_to_rows)
        │  usa src/preprocessing/helpers/data_loading_helpers.py (extract_word_level_data)
        ▼
data/matfiles_csv/*.csv   ← un CSV por archivo .mat de sujeto, generado por
                             src/preprocessing/word_level_data_to_csv.py
        │  cada fila = una palabra leída; columnas = 1224 features EEG (306×4 bandas) + FFD/GD/GPT/TRT/nFix/word_idx/word
        ▼
src/models/utils/preprocessing.py (load_data / load_all_data)
        │  limpia palabras (clean_word), filtra stopwords/palabras inválidas (valid_word),
        │  balancea por cantidad de ejemplos por palabra (train_test_split_eeg_data)
        ▼
Features EEG (X) + labels de palabra (y, texto)
        │
        ├─► Embeddings target de la palabra:
        │     - GPT2 (get_embeddings, vía HuggingFace `transformers`)
        │     - Word2Vec preentrenado GoogleNews (get_embeddings_word2vec, vía `gensim`)
        │
        ▼
Modelo EEG→embedding (entrenamiento, notebooks 2-* y 3-*)
        - EEGToEmbeddingModel      (MLP simple: Linear→ReLU→Dropout→Linear→ReLU→Linear)
        - AttentionEEGToEmbeddingModel (separa el vector en 4 bandas [alpha/beta/gamma/theta] +
          features generales, aplica nn.MultiheadAttention entre bandas, pooling, y combina
          con las features generales para producir el embedding final)
        ▼
Evaluación: eval_model_as_classifier
        - indexa los embeddings target únicos por palabra en un índice Faiss (FaissIndexer.py)
        - para cada embedding EEG predicho, busca las k palabras más cercanas (search) y mide
          accuracy (¿la palabra real está entre las k más cercanas?)
```

## 4. Estructura de carpetas

```
zuco-dataset-preprocessing-scripts/
├── README.md                    Objetivos del proyecto + instalación (ES)
├── COPILOT_INSTRUCTIONS.md      Convenciones para asistentes de IA (imports, estructura, buenas prácticas)
├── requirements.txt             Dependencias "base" (NO incluye torch/transformers/faiss/gensim,
│                                 ver sección 7 — instalar aparte)
├── get_data.sh                  Descarga el dataset ZuCo desde OSF con osfclient
├── word_level_feature_keys.json Dump de referencia de todas las keys disponibles por palabra en los .mat
├── LICENSE
├── .gitignore                   Ignora data/ y src/checkpoints/ (pesados, no van a git)
├── proyecto_resumido.txt        Dump plano del código de los notebooks (generado por script)
├── codigo_completo.txt          Dump plano de todo el código fuente (generado por script)
├── data/                        (no versionado) .mat originales + data/matfiles_csv/ (CSVs procesados)
└── src/
    ├── preprocessing/
    │   ├── helpers/
    │   │   ├── data_loading_helpers.py       Parseo de bajo nivel de los .mat (h5py): extract_word_level_data,
    │   │   │                                  extract_all_fixations, load_matlab_string, clean_word, is_real_word
    │   │   ├── read_matlab_files.py           Script exploratorio/de prueba (rutas hardcodeadas, uso ad-hoc)
    │   │   ├── read_matlab_files_to_csv.py    getWordLevelData, word_level_data_to_rows, saveCSVFile, get_file_names
    │   │   └── pandas_helper.py               Wrapper trivial de pd.read_csv
    │   ├── word_level_data_to_csv.py          Script "batch": recorre data/Matlabfiles/*.mat → data/matfiles_csv/*.csv
    │   ├── proccesing_csv_files.py            Análisis exploratorio de frecuencia de palabras sobre los CSV (matplotlib)
    │   └── read_to_test.py                    Script exploratorio ad-hoc (similar a read_matlab_files.py)
    │
    ├── models/
    │   ├── EEGToEmbeddingModel.py             Modelo baseline (MLP) + train_model_to_embedding + eval_model_as_classifier
    │   ├── AttentionEEG2EMBMdel.py             Modelo con atención multi-banda (AttentionEEGToEmbeddingModel) +
    │   │                                        split_eeg_vector + train/eval
    │   └── utils/
    │       ├── preprocessing.py               load_data/load_all_data, get_embeddings (GPT2), get_embeddings_word2vec,
    │       │                                    train_test_split_eeg_data, clean_word, valid_word, get_stop_words
    │       ├── EEGTextDataset.py               Dataset de PyTorch (eeg_data, labels)
    │       ├── FaissIndexer.py                 Wrapper de Faiss (IndexFlatL2 / IndexFlatIP) + búsqueda k-NN de palabras
    │       └── checkpoints.py                  save_checkpoint / load_checkpoint (+ preproccessDataFrameWords, filtrado
    │                                            de DataFrame por frecuencia de palabra)
    │
    ├── checkpoints/attention/                 (no versionado) Pesos .pth guardados de entrenamientos del modelo de atención
    │                                            (variantes "cosine" y "normalize", varios epochs, y checkpoints sueltos
    │                                            model.pth / model100.pth / model150.pth)
    │
    └── notebooks/                              Notebooks = "experimentos", cada uno es una corrida/variante de estudio
        ├── 1-DataAnalysis.ipynb                 Análisis exploratorio general: conteo de palabras, distribución de
        │                                          frecuencias, filtrado de stopwords
        ├── 1-DataAnalysisByPerson.ipynb          Igual pero desagregado por sujeto/persona
        ├── 1-DataAnalysisByPersonFiltered.ipynb  Variante filtrada del análisis por persona
        ├── Enhanced_Data_Analysis.ipynb          Análisis más completo: correlaciones, PCA, clustering sobre el dataset
        ├── 2-ClasiffierModelTrain.ipynb          Entrenamiento del enfoque de clasificación simple
        ├── 3-AttentionModelTrain.ipynb           Entrenamiento del modelo de atención (config base)
        ├── 3-AttentionModelTrain copy.ipynb      Copia/variante de lo anterior (iteración de experimento)
        ├── 3-AttentionModelTrainCosine.ipynb     Variante entrenando con CosineEmbeddingLoss
        ├── 3-AttentionModelTrainMSELoss.ipynb    Variante entrenando con MSELoss
        └── Clustering.ipynb                      Clustering de embeddings/resultados
```

## 5. Formato de los CSV procesados (`data/matfiles_csv/*.csv`)

Cada fila = una palabra (token) leída por un sujeto en una oración. Columnas (definidas en `get_headers_word_level_data_to_rows`, [read_matlab_files_to_csv.py](src/preprocessing/helpers/read_matlab_files_to_csv.py)):

- `ALPHA_EEG_0..305`, `BETA_EEG_0..305`, `GAMMA_EEG_0..305`, `THETA_EEG_0..305` → 4 × 306 = **1224 columnas** de features EEG agregadas por banda de frecuencia.
- `FFD`, `GD`, `GPT`, `TRT`, `nFix` → features de eye-tracking a nivel palabra.
- `word_idx` → posición de la palabra dentro de la oración.
- `word` → la palabra en texto plano (label).

Nota: en `AttentionEEG2EMBMdel.py` (`split_eeg_vector`) se asume un vector EEG de **305×4 + 7 = 1227** posiciones (no 1224+5), lo que sugiere que la dimensión exacta varió entre iteraciones del preprocesamiento — **hay que verificar contra el CSV real antes de reusar ese código**.

## 6. Modelos implementados

### 6.1 `EEGToEmbeddingModel` (baseline)
MLP simple (`Linear(eeg_dim,512) → ReLU → Dropout → Linear(512,256) → ReLU → Linear(256,embedding_dim)`). Entrena con `MSELoss` contra el embedding target de la palabra (GPT2 o Word2Vec). Evalúa buscando el embedding más cercano con Faiss entre los embeddings target únicos.

### 6.2 `AttentionEEGToEmbeddingModel` (modelo de atención)
Separa el vector EEG en sus 4 bandas (alpha/beta/gamma/theta) + un bloque de "features generales" (FFD/GD/GPT/TRT/nFix...). Aplica:
1. Embedding lineal por banda + positional embeddings.
2. `nn.MultiheadAttention` entre las 4 bandas (para que el modelo aprenda a pesar la relevancia relativa de cada banda).
3. Add & Norm + Feed-Forward Network (estilo bloque Transformer).
4. Pooling (promedio) de las bandas + embedding de las features generales.
5. Combinación final → embedding de salida.

Se entrena típicamente con `CosineEmbeddingLoss` (existen variantes con MSE también, ver notebooks `3-AttentionModelTrain*`). Los checkpoints guardados en `src/checkpoints/attention/` reflejan estas variantes ("cosine" vs "normalize").

### 6.3 Embeddings target de palabras
Dos opciones intercambiables en `preprocessing.py`:
- **GPT2** (`get_embeddings`): usa `transformers.GPT2Model`, promedia el `last_hidden_state` por palabra.
- **Word2Vec** (`get_embeddings_word2vec`): usa `gensim` + vectores preentrenados de Google News (`GoogleNews-vectors-negative300.bin`, 300 dim — **no está en el repo, hay que conseguirlo aparte**).

### 6.4 Búsqueda / evaluación (Faiss)
`FaissIndexer.py` indexa los embeddings target únicos (uno por palabra distinta) con `IndexFlatL2` o `IndexFlatIP`. `eval_model_as_classifier` (en ambos modelos) predice el embedding a partir del EEG y hace top-k search para ver si la palabra correcta aparece entre las k más cercanas → esta es la métrica de "accuracy" del proyecto (no es clasificación cerrada de N clases, es recuperación semántica).

## 7. Dependencias

`requirements.txt` solo lista lo básico de análisis de datos (numpy, pandas, scipy, matplotlib, h5py). **Faltan explícitas** (se usan en el código pero no están pineadas en el archivo):
- `torch` (modelos, entrenamiento)
- `transformers` (GPT2Tokenizer/GPT2Model)
- `faiss` (faiss-cpu o faiss-gpu, búsqueda de embeddings)
- `gensim` (Word2Vec)
- `scikit-learn` (train_test_split, shuffle, cosine_similarity)

Si se usa este README como base para reproducir el entorno, conviene actualizar `requirements.txt` con estas.

## 8. Convenciones del proyecto (de `COPILOT_INSTRUCTIONS.md`)

- Imports absolutos, agregando `src/` (o subcarpetas) al `PYTHONPATH` al inicio de cada notebook:
  ```python
  import sys, os
  sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
  ```
- Documentar funciones/clases nuevas.
- Nombres descriptivos para scripts/notebooks.
- Actualizar `requirements.txt` al agregar dependencias.
- Checkpoints y datos grandes **no van a git** (`data/`, `src/checkpoints/` están en `.gitignore`).
- No eliminar código antiguo en refactors sin aprobación (de ahí el volumen de código comentado que se ve en los modelos: son iteraciones anteriores dejadas como referencia, no "dead code" a limpiar sin más).

## 9. Cosas a tener en cuenta / estado real del código

- **No es un repo git** en este momento en la máquina local (sin historial versionado todavía).
- Rutas **hardcodeadas** a nivel usuario (`/home/mario/Desktop/tesina/...`, `/Volumes/methlab/...`) en varios scripts exploratorios (`read_matlab_files.py`, `read_to_test.py`, `proccesing_csv_files.py`, notebooks) — no son reusables tal cual en otra máquina sin editar el path.
- Los notebooks `3-AttentionModelTrain*` son variantes de un mismo experimento (base, "copy", Cosine, MSELoss) más que módulos separados — reflejan iteración de tesis, no una API estable.
- Hay inconsistencia de dimensiones EEG entre el CSV (1224 features EEG + 5 = 1229 columnas de datos, sin contar `word_idx`/`word`) y lo asumido en `split_eeg_vector` (305×4+7=1227) — señal de que el preprocesamiento cambió de tamaño en algún punto (posible bug o iteración no sincronizada, revisar antes de reentrenar).
- La GAN mencionada en los objetivos del README **no tiene implementación visible** en el código actual — es un objetivo pendiente/futuro.
- `scripts` de preprocesamiento (`read_matlab_files.py`, `read_to_test.py`) son exploratorios/de un solo uso (prints de debug, sin `if __name__ == "__main__"` claro en algunos), a diferencia de `word_level_data_to_csv.py` que sí es el script "oficial" de batch para generar los CSV.

## 10. Cómo correr el proyecto (resumen)

```bash
virtualenv venv -p 3.10
source venv/bin/activate
pip install -r requirements.txt
# + instalar torch, transformers, faiss-cpu, gensim, scikit-learn (ver sección 7)

sh get_data.sh   # o descargar manualmente desde https://osf.io/2urht/ a data/

# Generar CSVs por sujeto a partir de los .mat:
python src/preprocessing/word_level_data_to_csv.py

# Luego, desde src/notebooks/, correr en orden:
# 1-DataAnalysis*.ipynb → exploración
# 2-ClasiffierModelTrain.ipynb → baseline
# 3-AttentionModelTrain*.ipynb → modelo de atención
```
