# Copilot Instructions for zuco-dataset-preprocessing-scripts

## Project Context
Este proyecto es parte de una tesis de grado y está orientado al procesamiento del dataset ZuCo, entrenamiento y evaluación de modelos de clasificación de señales EEG a embeddings de texto, y la generación de reportes experimentales en notebooks.

## Estructura del Proyecto
- `src/`  
  Código fuente principal, modelos, utilidades y notebooks.
- `data/`  
  Datos para entrenamiento de los modelos.
- `requirements.txt`  
  Dependencias del proyecto.
- `README.md`  
  Objetivos del proyecto.

Para más detalles sobre los objetivos y uso general del proyecto, consulta también el archivo `README.md`

## Convenciones y Buenas Prácticas
- Usa **imports absolutos** en notebooks y scripts.
- Los notebooks deben comenzar con la configuración del `PYTHONPATH`:
  ```python
  import sys, os
  sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
  ```
- Documenta las funciones y clases nuevas.
- Usa nombres descriptivos para scripts y notebooks.
- Si agregas dependencias, actualiza `requirements.txt`.
- Los checkpoints y datos grandes no deben subirse a git.

## Instrucciones para Copilot
- Si generas código, sigue la estructura y convenciones de este archivo.
- Si propones refactorizaciones, no elimines código antiguo sin aprobación.
- Si detectas imports problemáticos, sugiere agregar el path de `src/` al `PYTHONPATH`.
- Los notebooks deben poder importar cualquier módulo de `src/` usando la configuración de path indicada.
- Los experimentos principales están en `src/notebooks`.
- Los datos procesados están en `data/matfiles_csv/`.
- Los checkpoints de modelos van en `src/checkpoints/`.

## Ejemplo de importación en notebooks
```python
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from models.utils.preprocessing import load_all_data
```
---

**Este archivo sirve como referencia para Copilot y otros asistentes de IA para mantener coherencia y contexto en el desarrollo del proyecto.**
