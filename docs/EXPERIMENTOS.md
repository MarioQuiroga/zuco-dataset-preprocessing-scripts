# Experimentos: combinar el EEG de varios lectores

Registro de qué se probó, por qué y qué dio cada paso. Última actualización: 22/12/2026.

**Pregunta:** si varias personas leen el mismo texto, ¿combinar su EEG permite reconocer qué oración estaban leyendo? ¿Cuántos lectores hacen falta?

**Estado:** hay un resultado sólido. Con la lectura palabra por palabra, combinando 20 lectores por grupo se reconoce la oración en 89,8 % de las comparaciones (azar: 50 %). Se sostiene al sacar las oraciones que siguen a una pregunta (84,0 %) y al comparar un laboratorio contra otro (88,5 %; las dos cosas juntas: 83,6 %). Con un solo lector queda cerca del azar. Falta saber qué contenido lleva esa señal: si es el significado o la forma visual de las palabras.

| # | Experimento | Pregunta | Resultado |
|---|---|---|---|
| 0 | Revisión del modelo anterior | ¿Por qué daba mal? | No podía aprender, y había errores al evaluarlo |
| 1 | `prueba_lectores.py` | ¿Sumar lectores ayuda? | Sube con los lectores, pero el efecto quedó en zona dudosa |
| 2 | `prueba_desempate.py` | ¿Es solo la mirada? | Pasó la prueba (57,6 % contra 50,0 %), con dudas abiertas por el experimento 4 |
| 3 | `prueba_desempate.py --zona` | ¿Son los movimientos de los ojos? | Menos probable: también está en los electrodos de atrás |
| 4 | `modelo_lectores.py` | ¿Un modelo entrenado la mejora? | No de forma clara, y la base cayó a 52,1 % |
| 5 | `diagnostico_patrones.py` | ¿Por qué cayó la base? | Sobre todo porque se borraron patrones fuertes. Queda una sospecha sobre la mirada |
| 6 | `prueba_nieuwland.py` | ¿Se reconoce la oración cuando los ojos casi no se mueven? | **Sí: 89,8 % con 20 lectores. Pasa la regla** |
| 7 | `controles_nieuwland.py` | ¿Se sostiene sin preguntas y entre laboratorios? | **Sí: pasa los tres controles** |

---

## Cómo se llegó a esta pregunta

El proyecto buscaba pasar de EEG a palabras: un modelo de atención generaba un embedding por palabra y Faiss buscaba la palabra más parecida.

**Lo que daba.** La salida guardada en `3-AttentionModelTrainCosine.ipynb` muestra 19 aciertos sobre 940 (2,0 % en top-20). El azar era 1,7 %. En esos 19 aciertos aparecían siempre las mismas 13 palabras: el modelo contestaba casi lo mismo sin importar el EEG.

**Por qué.** Se probó el modelo con datos simulados que sí tenían la respuesta escondida (300 palabras, 3 repeticiones):

| Modelo | Acierto top-10 (azar 3,3 %) |
|---|---|
| Atención, pérdida coseno, datos crudos | 3,4 % |
| Atención, pérdida contrastiva, datos crudos | 8,6 % |
| Atención, pérdida contrastiva, datos normalizados | 10,1 % |
| Regresión lineal (ridge) | 38–39 % |

La señal simulada era lineal, lo que favorece a la regresión. Aun así, la primera fila es clara: con pérdida coseno el modelo aprende a contestar un promedio.

**Qué cambió a partir de ahí:**

- **De la palabra a la oración.** Una sola lectura de una palabra tiene demasiado ruido.
- **De una persona a un grupo.** Las notas de la propuesta ya sugerían "promediar los EEG o promediar los embeddings". En ZuCo muchas personas leyeron el mismo texto, así que se puede probar.
- **De perseguir embeddings de GPT a comparar personas.** No hace falta suponer que el EEG se parece a un modelo de lenguaje.
- **Primero medir si hay señal y después entrenar.** Si no hay nada en común entre lectores, ningún modelo lo va a encontrar.

---

## Datos

- **ZuCo 2.0**, tarea de lectura normal (NR), de [OSF](https://osf.io/2urht/): 18 lectores con EEG y seguimiento ocular.
- **EEG usado:** potencia en theta, alpha, beta y gamma durante la primera fijación de cada palabra, en 105 canales.
- **Mirada usada:** duración de la primera fijación (FFD), duración de la mirada (GD), tiempo total (TRT) y cantidad de fijaciones.
- Se usan las oraciones que leyó al menos el 70 % de los lectores: **348 oraciones y 6.795 palabras**.

`bajar_zuco.py` baja los 18 archivos de a uno (34 GB), guarda un resumen por palabra en `data/zuco_palabras` y borra el original. El `get_data.sh` anterior clonaba el proyecto entero y después borraba lo descargado, porque buscaba una carpeta que ya no existe.

---

## Cómo se mide

1. Se sortean dos grupos de lectores, A y B, **sin personas en común**.
2. Se combina el EEG de cada grupo para cada oración.
3. Con la oración del grupo A se busca la misma en el grupo B, entre 11 oraciones vecinas.
4. Se repite con 1, 2, 4, 6, 8 y 9 lectores por grupo y muchos sorteos.

- **Acierto por pares:** cuántas veces la oración correcta se parece más que una rival. Azar: 50 %.
- **Top-1:** cuántas veces la correcta es la más parecida de las 11. Azar: cerca de 9 %.

**Por qué oraciones vecinas.** En ZuCo todos leyeron en el mismo orden. El cansancio o el gel que se seca cambian el EEG a lo largo de la sesión, y eso podría delatar el momento en lugar de la oración. Competir con las vecinas y restar la tendencia lenta lo evita.

**Por qué se descuenta la mirada.** Una oración difícil o larga cambia cómo miran todos, y eso también mueve el EEG. Se quita de cada lector lo que explican sus tiempos de lectura, los del grupo y el largo del texto.

**Regla de trabajo.** Antes de ver cada resultado se escribe qué número cuenta como éxito, y después no se cambia.

---

## Experimento 1: ¿sumar lectores ayuda? (18/12/2026)

**Regla previa:** hay señal si el acierto supera 58 % y p < 0,05. El mínimo se puso porque, en simulaciones sin señal propia del texto, la dificultad que se filtraba llegaba a cerca de 54 %.

| Lectores por grupo | EEG sin limpiar | EEG limpio | Solo mirada y largo del texto |
|---|---|---|---|
| 1 | 50,5 % | 50,1 % | 71,1 % |
| 2 | 52,3 % | 51,7 % | 77,1 % |
| 4 | 55,0 % | 53,3 % | 83,9 % |
| 6 | 57,0 % | 54,9 % | 86,7 % |
| 8 | 58,1 % | 55,8 % | 88,7 % |
| 9 | 59,2 % | **56,6 %** | 89,3 % |

**Conclusión: dudoso.** Crece con cada lector y supera el azar (p = 0,005), pero no llega a 58 %. Con un solo lector es azar.

La última columna incluye el largo de la oración, que ya la delata bastante. No mide solo la mirada.

**Qué llevó al paso siguiente:** el umbral de 58 % era una estimación hecha con simulaciones. Hacía falta medir la filtración de la mirada en estos mismos datos.

---

## Experimento 2: ¿es solo la mirada? (19/12/2026)

**Qué agrega:**

- **Lectores artificiales.** Se construyen a partir de los datos reales: su EEG depende de la mirada igual que el de los lectores verdaderos, pero no comparten nada más. Lo que aciertan es la **filtración**, es decir, lo que daría la mirada sola.
- **Comparación palabra por palabra**, por si al promediar la oración se perdía detalle.

**Regla previa:** hay señal si p corregido < 0,01 (corrección de Holm por probar dos versiones).

| 9 lectores por grupo | Acierto por pares (IC 95 %) | Filtración | Top-1 | p corregido |
|---|---|---|---|---|
| Oración | **57,6 %** (55,2 a 59,9) | 50,0 %, hasta 52,3 % | 13,5 % (filtración 8,9 %) | 0,007 |
| Palabra por palabra | **57,2 %** (54,7 a 59,7) | 50,3 %, hasta 52,4 % | 12,6 % (filtración 8,7 %) | 0,007 |

"Hasta" es el percentil 95 de 300 repeticiones. Ninguna llegó al valor real, así que 0,007 es el p más chico que esta prueba puede dar.

**Conclusión: hay señal compartida que, según esta prueba, los tiempos de mirada no explican.** Los experimentos 4 y 5 dejaron dudas sobre qué tan independiente es. Ir palabra por palabra no mejoró, así que por ahora parece algo de la oración entera.

**Validación del método.** En 20 simulaciones sin señal propia del texto, la filtración estimada quedó a menos de un punto de la real. Con p < 0,05 hubo algunas falsas alarmas de más (3 de 20 en oración y 2 de 20 en palabra); por eso se exige 0,01. Se descartó una tercera variante que daba 7 de 20.

**Qué llevó al paso siguiente:** se controló cuánto tiempo miran, pero no hacia dónde saltan los ojos. Esos saltos ensucian el EEG, y todos vieron la oración igual en la pantalla.

---

## Experimento 3: ¿son los movimientos de los ojos? (19/12/2026)

**Idea:** los movimientos oculares ensucian sobre todo los electrodos de adelante. Se repite el experimento 2 con los 54 de atrás y con los otros 51.

**Regla previa:** si da "sí" atrás (p corregido < 0,01), es menos probable que sean los ojos y se pasa al modelo. Si diera solo adelante, sería sospechoso.

| 9 lectores por grupo | Oración (IC 95 %) | Palabra por palabra | Filtración (oración) | p corregido |
|---|---|---|---|---|
| Atrás | **56,9 %** (54,6 a 59,2) | 56,4 % | 50,0 %, hasta 52,2 % | 0,007 |
| Adelante | **57,1 %** (54,8 a 59,3) | 56,2 % | 50,0 %, hasta 52,3 % | 0,007 |

**Conclusión: es menos probable que sean los ojos, pero no está descartado.** Sus artefactos también pueden llegar atrás, más débiles. La señal es pareja en toda la cabeza.

---

## Experimento 4: ¿un modelo entrenado la mejora? (19/12/2026)

### Por qué este experimento

Hasta acá no se entrenó nada: se promedia el EEG y se comparan los promedios. Eso trata igual a todos los canales, a todas las bandas y a todos los lectores. Los experimentos 1 a 3 mostraron que hay algo en común. La pregunta ahora es si un modelo puede aprender **qué parte del EEG coincide entre personas** y darle más peso.

### Qué se compara

| Modelo | Qué hace |
|---|---|
| `base` | Promedio simple, sin entrenar. Es el piso a superar |
| `filtro` | Lineal. Agranda los patrones de EEG que coinciden entre lectores y achica los ruidosos |
| `pesos` | El filtro, y además cuentan más los lectores que más se parecen al resto |
| `red` | Red chica contrastiva: acerca a dos grupos que leyeron la misma oración y aleja a los que leyeron otra |

La red toma la pérdida contrastiva de los notebooks anteriores, pero compara personas en lugar de palabras con GPT. Hay un antecedente con esa idea, [CL-SSTER](https://arxiv.org/abs/2402.14213), hecho con audio y video.

### Entrenamiento y prueba con datos reales

1. Se limpia el EEG como en el experimento 2 y se reduce a 64 componentes.
2. Las 348 oraciones se parten en 6 bloques seguidos. Se entrena con 5 y se prueba en el que quedó afuera, hasta pasar por los 6.
3. No se usan para entrenar las 10 oraciones a cada lado del bloque de prueba.
4. Todos los modelos se prueban con los mismos grupos de lectores.
5. Se repite todo, entrenamiento incluido, con lectores artificiales, para saber cuánto acierta cada modelo con la mirada sola.

Las oraciones de prueba son nuevas para el modelo, pero **los lectores no**: ya aportaron otras oraciones al entrenamiento. Probar con personas nuevas queda para después.

### Dos trampas encontradas antes de usar datos reales

- **El modelo agrandaba la filtración de la mirada.** Como aprende lo que es común a todos, encontraba también el resto que deja la limpieza. Solución: borrar los 6 patrones de EEG que siguen a la mirada y al texto.
- **La red acertaba 76 % con puro ruido.** Las oraciones largas promedian más palabras y tienen menos ruido; la red usaba ese tamaño para adivinar el largo. Solución: llevar cada vector al mismo largo. Después dio 51,3 %.

Con las dos correcciones se repitieron 4 simulaciones sin señal (ninguna falsa mejora) y 4 con una señal débil (la detectó las 4 veces: de 56,9 % a 64–67 %). Son pocas, y esa señal estaba concentrada en pocos patrones: los datos reales pueden comportarse distinto.

### Regla previa

Un modelo sirve si su mejora sobre la base, descontada la filtración de cada uno, tiene **p corregido < 0,05**.

- **Si alguno mejora:** ese es el método, y se repite en otro dataset.
- **Si ninguno mejora:** el promedio simple queda como método, y se prueba con más lectores o con la señal en el tiempo.

La base puede no dar 57,6 %, porque esta limpieza es más estricta.

### Resultado

| 9 lectores por grupo | Acierto por pares | Filtración | Top-1 | Mejora sobre la base (IC 95 %) | p corregido |
|---|---|---|---|---|---|
| `base` | 52,1 % | 49,7 %, hasta 51,7 % | 11,1 % | | |
| `filtro` | 55,7 % | 51,9 %, hasta 54,9 % | 12,1 % | +1,3 (−2,8 a +5,2) | 0,336 |
| `pesos` | 56,4 % | 52,0 %, hasta 55,0 % | 12,1 % | +2,0 (−2,1 a +6,0) | 0,336 |
| `red` | 55,3 % | 50,7 %, hasta 52,8 % | 11,5 % | +2,2 (−1,2 a +6,0) | 0,332 |

La mejora se mide en puntos y ya descuenta la filtración de cada modelo.

**Conclusión: ningún modelo le gana claramente al promedio simple.** Los tres dan algo más, pero la diferencia entra en lo que puede salir por azar. No prueba que aprender no sirva: los márgenes son anchos y una mejora de hasta 6 puntos sigue siendo posible.

**Lo más importante es la caída de la base.** En el experimento 2 daba 57,6 % y acá 52,1 %. El cambio principal es que se borraron los 6 patrones de EEG que siguen a la mirada y al texto. También cambiaron otras cosas: acá el EEG se reduce a 64 componentes y se compara dentro de cada bloque. Lo que queda todavía supera a la filtración (p = 0,01), pero es poco.

---

## Experimento 5: ¿por qué cayó la base? (20/12/2026)

**Dos explicaciones posibles:**

- **a)** La señal estaba en los patrones de la mirada. O venía de ella más de lo que estimó el experimento 2, o el cerebro usa esos mismos patrones de EEG.
- **b)** Esos patrones son fuertes, y borrar 6 cualesquiera igual de fuertes habría bajado lo mismo.

**Cómo se separan:** se borran 200 veces 6 patrones de control, con la misma fuerza pero otra forma, y se compara la caída.

**Regla previa:** la caída esperable es la de un control más la filtración que se pierde al borrar. Si la real la supera con p < 0,01, es (a). Si no, no se distingue de (b).

**Validación.** La primera versión de la regla no sumaba la filtración y daba (a) hasta con puro ruido, así que se corrigió antes de usarla con datos reales. Con la regla final y 20 simulaciones de cada caso:

| Señal simulada | Dijo "ligada a la mirada" |
|---|---|
| Casi ninguna | 0 de 20 |
| Propia de la oración, en otros patrones | 0 de 20 |
| Propia de la oración, en los patrones de la mirada | 20 de 20 |

### Resultado

| Patrones usados, 9 lectores por grupo | Acierto por pares | Filtración |
|---|---|---|
| Todos | 57,9 % | 49,8 %, hasta 51,6 % |
| Sin los 6 de la mirada | 52,2 % | 49,5 %, hasta 51,3 % |
| Solo los 6 de la mirada | 57,6 % | 50,1 %, hasta 51,9 % |
| Sin 6 de control (promedio de 200) | 54,7 % (90 % entre 53,6 y 56,0) | |

- **Caída al borrar los de la mirada:** 5,7 puntos.
- **Caída esperable:** 3,5 puntos (3,2 por borrar patrones fuertes y 0,3 de filtración), hasta 5,5. p = 0,038.

**Conclusión: según la regla previa (p < 0,01), no se distingue de borrar 6 patrones cualesquiera igual de fuertes.** Más de la mitad de la caída se explica así. Pero el p quedó cerca, y el control no era ideal: se parecía bastante a los patrones de la mirada (0,48 de 1, contra 0,13 en las simulaciones). La sospecha no está descartada.

**Lo que enseña:**

- **La señal es de pocas dimensiones.** Seis patrones alcanzan para casi todo el acierto (57,6 % de 57,9 %). Son el 48 % de la variación del EEG.
- **Parece un estado general y no algo de cada palabra.** Encaja con lo anterior: es pareja en toda la cabeza e ir palabra por palabra no ayudó. Podría ser atención o esfuerzo, pero no se midió.
- **Explica por qué los modelos del experimento 4 no tenían de dónde aprender:** antes de entrenarlos se borraba la parte con más señal.

---

## Experimento 6: lectura con los ojos quietos (21/12/2026)

**Pregunta:** ¿cuántos lectores hacen falta para reconocer, a partir de su EEG, qué oración leyeron?

### Por qué se cambia de datos

En ZuCo la gente lee moviendo los ojos, y los experimentos 4 y 5 no pudieron separar el cerebro de la mirada. Se evaluó [ROAMM](https://openneuro.org/datasets/ds007629) (44 lectores, señal completa), pero tiene el mismo problema.

Se eligió [Nieuwland et al. (2018)](https://doi.org/10.7554/eLife.33468), publicado en [NEMAR](https://nemar.org/dataset/nm000228) con licencia CC-BY 4.0. Las palabras aparecen de a una, dos por segundo y en el mismo lugar de la pantalla.

| | ZuCo 2.0 | Nieuwland |
|---|---|---|
| Lectores del mismo texto | 18 | 334 |
| Movimientos de los ojos | Sí | Casi no |
| Señal en el tiempo | No está en el resumen | Sí, con una marca por palabra |
| Textos | 348 oraciones | 80 oraciones |

**En contra:** son pocas oraciones, la lectura es menos natural y el orden fue casi igual para todos (correlación media de 0,94), así que se sigue comparando entre vecinas.

### Qué se hace

1. **Prueba chica:** 40 personas, 20 de Bristol y 20 de York, elegidas antes de ver su EEG (6,4 GB de descarga).
2. Se usan solo las palabras anteriores al artículo crítico, que son idénticas para todos: 80 oraciones y 1.291 palabras.
3. De cada palabra se toma la señal en 9 tramos de 50 ms y 26 canales.
4. Se descuentan los parpadeos, el lugar en la oración y el largo de la palabra, de las cuatro anteriores y de las tres siguientes.
5. Se comparan grupos sin personas en común, con 1 a 20 lectores por grupo.

### Regla previa

Se sigue si el EEG limpio, con 20 lectores por grupo, llega a **65 % de acierto por pares y p < 0,01**. **Si no, se deja de buscar señal** y la tesis se cierra con lo que hay. Es el último cambio de datos.

### Validación con EEG simulado

| Caso simulado, 20 lectores por grupo | Acierto del EEG limpio | Veredicto |
|---|---|---|
| Cada palabra tiene su propia respuesta | 91,0 % | Pasa |
| Solo importa el largo, con un efecto muy fuerte | 55,2 % | No pasa |

**Trampa encontrada:** la primera versión descontaba solo el largo de la palabra y el de la anterior. En el segundo caso daba 69,9 % y decía "pasa", porque el filtrado mezcla la respuesta de las palabras vecinas. Por eso se descuentan también las demás. Queda un resto de unos 5 puntos con un efecto exagerado, lejos del mínimo de 65 %.

**Qué no separa:** si pasa, la señal puede ser la forma visual de las palabras y no su significado. Eso sería una pregunta posterior.

### Resultado

40 personas; 80 oraciones y 1.291 palabras en casi todas. Solo una persona tuvo canales rotos (2).

| Lectores por grupo | EEG sin descontar el largo | EEG limpio | Top-1 limpio (azar cerca de 9 %) |
|---|---|---|---|
| 1 | 52,9 % | 52,3 % | 8,8 % |
| 2 | 57,9 % | 56,7 % | 11,0 % |
| 4 | 64,3 % | 61,6 % | 15,4 % |
| 8 | 75,9 % | 72,1 % | 25,3 % |
| 12 | 83,8 % | 79,9 % | 36,6 % |
| 16 | 89,0 % | 85,3 % | 46,4 % |
| 20 | 93,0 % | **89,8 %** (IC 95 % 87,4 a 91,8) | 56,8 % |

| Azar, 20 lectores, EEG limpio | Promedio | Percentil 95 |
|---|---|---|
| Oraciones corridas | 50,4 % | 54,3 % |
| Palabras del mismo largo | 53,1 % | 56,7 % |

p = 0,003 en los dos (el mínimo posible con 300 repeticiones).

**Conclusión: pasa la regla con mucho margen.** La curva sube con cada lector y no se aplana a los 20. Lo que da el largo de las palabras (53,1 %) queda muy lejos del 89,8 %.

**Comparado con ZuCo:** 57,6 % con 9 lectores allá; acá, con 8, 72,1 %. Mostrar las palabras de a una y usar la señal en el tiempo cambia mucho el resultado.

### Antes de construir sobre esto

Dos cosas que comparten todos los lectores y que el experimento no controló:

- **Las preguntas de comprensión.** Las mismas 21 oraciones tienen pregunta en las dos listas. Responder (apretar un botón, parpadear) puede dejar una huella en el EEG de la oración siguiente, igual para todos.
- **El laboratorio.** Los grupos mezclan Bristol y York. Una prueba más dura es comparar un laboratorio contra el otro: distinto equipo y distintas personas.

Si la señal sigue en las dos pruebas, se puede afirmar con bastante seguridad que es del texto. Separar significado de forma visual queda para después.

---

## Experimento 7: controles del experimento 6 (22/12/2026)

Usa los mismos 40 resúmenes; no descarga nada.

| Versión | Qué controla |
|---|---|
| `sin_pregunta` | Saca, persona por persona, las oraciones leídas justo después de una pregunta de comprensión |
| `entre_labs` | Un grupo sale siempre de Bristol y el otro de York |
| `entre_labs_sin_preg` | Las dos cosas juntas |

**Regla previa:** el resultado se sostiene si las tres versiones llegan, cada una, a 65 % y p < 0,01 con 20 lectores por grupo. Si alguna no pasa, el experimento 6 queda en duda.

**Validación con EEG simulado** (20 lectores por grupo):

| Caso simulado | `sin_pregunta` | `entre_labs` | `entre_labs_sin_preg` | Veredicto |
|---|---|---|---|---|
| Huella compartida solo después de las preguntas | 53,2 % | 99,4 % | 54,4 % | En duda |
| Patrón distinto en cada laboratorio | 100 % | 50,3 % | 49,5 % | En duda |
| Respuesta propia de cada palabra | 83,7 % | 91,8 % | 84,2 % | Se sostiene |

Sacar oraciones baja un poco el acierto aunque la señal sea real (de 91,0 % a 83,7 % en la simulación), porque quedan menos lectores por oración.

### Resultado

| Lectores por grupo | Todo | Sin pregunta | Entre labs | Las dos cosas |
|---|---|---|---|---|
| 1 | 52,3 % | 51,9 % | 53,1 % | 53,1 % |
| 4 | 61,6 % | 58,6 % | 60,4 % | 57,9 % |
| 8 | 72,1 % | 66,5 % | 71,2 % | 65,9 % |
| 12 | 79,9 % | 73,0 % | 78,7 % | 72,6 % |
| 16 | 85,3 % | 78,7 % | 83,8 % | 77,6 % |
| 20 | 89,8 % | **84,0 %** | **88,5 %** | **83,6 %** |

| 20 lectores por grupo | Top-1 | Azar con palabras del mismo largo | p |
|---|---|---|---|
| Todo | 56,8 % | 53,3 %, hasta 57,6 % | 0,003 |
| Sin pregunta | 42,9 % | 52,3 %, hasta 56,1 % | 0,003 |
| Entre labs | 52,5 % | 52,5 %, hasta 58,1 % | 0,003 |
| Las dos cosas | 37,5 % | 52,7 %, hasta 58,4 % | 0,003 |

**Conclusión: el resultado se sostiene.** Pasa los tres controles con margen.

- **Preguntas:** sacar esas oraciones baja 5,8 puntos. En la simulación con señal real y sin huella de preguntas bajaba 7,3, solo por quedar menos lectores por oración. La caída real no es mayor que esa.
- **Laboratorio:** Bristol contra York da casi lo mismo que mezclarlos (88,5 % contra 89,8 %). La señal se repite con distinto equipo y distintas personas.

---

## Qué falta descartar

- **Qué es la señal.** Puede ser comprensión, algo visual u otra propiedad del texto, como la frecuencia de las palabras. Ningún experimento lo separa todavía.
- **Los movimientos de los ojos.** Falta controlar el tamaño y la dirección de los saltos. Están en los `.mat` originales, no en el resumen.
- **Cuánto depende de la mirada.** El experimento 5 no alcanzó para separarlo.
- **Si se repite.** Los experimentos 1 a 5 usan los mismos datos. Es lo que prueba el experimento 6.
- **Personas nuevas.** Ver si lo aprendido sirve para alguien que no estuvo en el entrenamiento.

Nada de esto permite leerle la mente a una persona: con un solo lector el acierto es casi el del azar.

---

## Cómo reproducirlo

```bash
git checkout prueba-lectores
source venv/bin/activate
pip install requests h5py numpy scipy pandas matplotlib torch

python src/experiments/bajar_zuco.py                                    # datos (34 GB de descarga)
python src/experiments/prueba_lectores.py --resumen data/zuco_palabras  # experimento 1
python src/experiments/prueba_desempate.py                              # experimento 2
python src/experiments/prueba_desempate.py --zona atras                 # experimento 3
python src/experiments/prueba_desempate.py --zona adelante
python src/experiments/modelo_lectores.py                               # experimento 4
python src/experiments/diagnostico_patrones.py                          # experimento 5
python src/experiments/prueba_nieuwland.py                              # experimento 6 (baja sus datos)
python src/experiments/controles_nieuwland.py                           # experimento 7
```

Los resultados quedan en `resultados/`. Todos los scripts usan semilla 42.

| Experimento | Versión del código | Tiempo aproximado | Memoria |
|---|---|---|---|
| 1 | `1ef7b2b` | 2 a 3 min | 0,4 GB |
| 2 | `df8317d` | 8 a 10 min | 0,5 GB |
| 3 | `d468a6e` | 8 a 10 min por zona | 0,5 GB |
| 4 | `8dc5a56` | 3 min | 1,2 GB |
| 5 | `c796bd7` | 1 a 2 min | 0,5 GB |

Tiempos y memoria medidos en una máquina de 2 núcleos, con datos simulados del mismo tamaño.

---

## Términos

- **Fijación:** el momento en que el ojo se detiene sobre una palabra.
- **Filtración:** acierto que no viene de lo que se quiere medir, sino de otra cosa que también comparten los lectores.
- **p corregido:** probabilidad de ver un resultado así sin señal, ajustada por haber hecho más de una prueba.
- **IC 95 %:** rango de valores compatibles con los datos. Acá refleja la variación entre oraciones, no entre personas.
- **Contrastivo:** forma de entrenar que acerca los pares que van juntos y aleja los que no.
