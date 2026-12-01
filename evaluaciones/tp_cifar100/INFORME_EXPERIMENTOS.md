# Informe de experimentos — TP CIFAR-100 para ESP32-S3

Este documento registra el proceso de compresión de forma reproducible. Las
métricas oficiales proceden de `evaluar.py`; el detalle tabular actualizado se
guarda además en `salidas/campania/metricas.csv` y `metricas.md`.

## Objetivo

Construir modelos que clasifiquen las 100 clases de CIFAR-100 y puedan
desplegarse en un ESP32-S3 sin PSRAM. Cada candidato debe respetar operaciones
compatibles con ESP-DL, entrada `[1, 3, 32, 32]` y cuantización int8.

| Nivel | Pesos `.espdl` | Activaciones | MACs | Accuracy int8 |
|---|---:|---:|---:|---:|
| Bronce | ≤160 KB | ≤32 KB | ≤30 M | ≥63 % |
| Plata | ≤128 KB | ≤24 KB | ≤8 M | ≥62 % |
| Oro | ≤64 KB | ≤16 KB | ≤2 M | ≥52 % |

## Método de trabajo

1. Se define una arquitectura candidata en `modelos.py`.
2. Se entrena únicamente con las 45.000 imágenes del split de entrenamiento.
   Las 5.000 de validación se usan para seguir el entrenamiento; el test no se
   usa para tomar decisiones de arquitectura.
3. Se exporta el mejor modelo a ONNX.
4. `evaluar.py --rapido` comprueba operaciones, MACs y pico de activaciones.
5. La evaluación completa cuantiza con esp-ppq, produce el `.espdl` y mide
   accuracy float e int8 sobre las 10.000 imágenes de test.

## Técnicas usadas

### Arquitectura compacta

Los candidatos usan convoluciones depthwise separables (`dws`): una convolución
3×3 por canal seguida de una convolución 1×1 para mezclar canales. Esto reduce
fuertemente los MACs y los parámetros frente a una convolución 3×3 convencional.
Se mantienen pocos canales en las capas iniciales de 32×32, porque allí se
concentran el cómputo y el pico de activaciones.

### Knowledge distillation (KD)

Durante el entrenamiento, el baseline ResNet-56 actúa como *teacher*. El alumno
aprende tanto de las etiquetas reales (cross-entropy) como de los logits suaves
del teacher, con temperatura `T=4` y peso KD `alpha=0.9`. El teacher no cambia;
se calcula su salida en cada batch. KD busca recuperar accuracy en un alumno muy
pequeño, a costa de más tiempo de entrenamiento.

### Cuantización post-entrenamiento

No se cuantiza al entrenar. `evaluar.py` aplica la configuración int8 fija de
esp-ppq, calibra con 512 imágenes de validación y mide la accuracy simulada.
La diferencia float→int8 muestra la sensibilidad del modelo a cuantización.

## Experimento 0 — Baseline provisto

| Métrica | Resultado |
|---|---:|
| Parámetros | 859.492 |
| Pesos int8 (`.espdl`) | 949 KB |
| MACs | 125,75 M |
| Pico de activaciones | 48 KB |
| Accuracy int8 | 71,83 % |

**Conclusión:** tiene buena accuracy, pero excede ampliamente los presupuestos
de memoria y cómputo. Se conserva como teacher para KD.

## Experimento 1 — `candidato_bronce`

> El nombre expresa la intención inicial. Las métricas muestran que, por
> presupuesto, es más cercano a Oro que a Bronce.

### Arquitectura y entrenamiento

- Stem de 16 canales; seis bloques depthwise separables; canales 16→32→64;
  cabeza 1×1 de 96 canales.
- 27.076 parámetros PyTorch; SGD con momentum, OneCycleLR, crop aleatorio y
  flip horizontal.
- 200 épocas, batch 128, semilla 0.
- KD desde `baseline_resnet56.pth` (`alpha=0,9`, `T=4`).
- Ejecutado inicialmente en CPU; duración aproximada: 26 horas. El código fue
  actualizado después para usar MPS automáticamente en Apple Silicon.

### Resultados oficiales

| Métrica | Resultado | Meta relevante |
|---|---:|---:|
| Pesos `.espdl` | 45,5 KB | Oro ≤64 KB |
| MACs | 2,62 M | Oro ≤2 M |
| Pico de activaciones | 32 KB | Oro ≤16 KB |
| Accuracy float | 55,52 % | — |
| Accuracy int8 | 53,39 % | Oro ≥52 % |
| Score | 0,0344 | menor es mejor |

### Interpretación

El candidato entra físicamente en el ESP32-S3: pesos + pico de activaciones
suman aproximadamente 78 KB, por debajo de los ~300 KB de SRAM disponibles
para la aplicación. Sin embargo, no acredita ningún nivel: supera el límite de
MACs y activaciones de Oro; para Plata/Bronce su accuracy es insuficiente.

La pérdida de cuantización fue de 2,13 puntos (55,52 % float a 53,39 % int8).
Por ahora se prioriza reducir la arquitectura para Oro; si un candidato queda
cerca del umbral de accuracy, se considerará QAT o activaciones acotadas.

### Incidencias resueltas

- La descarga de CIFAR-100 fallaba por certificados SSL de Python en macOS:
  `datos.py` utiliza el bundle de `certifi`.
- `onnxsim` producía SIGSEGV en macOS ARM, tanto en el evaluador como dentro de
  esp-ppq. En macOS se omite esa simplificación no esencial y se cuantiza el
  ONNX exportado directamente.

## Experimento 2 — `candidato_oro`

### Arquitectura y entrenamiento

- Stem de 8 canales; tres bloques depthwise separables; canales 8→16→24;
  cabeza 1×1 de 32 canales.
- 5.388 parámetros PyTorch; misma receta de SGD, augmentation y KD que el
  experimento 1.
- 200 épocas, batch 128 y semilla 0, entrenado en MPS (Apple M2).
- Duración: 3.247 s (aprox. 54 min), frente a ~26 h del primer entrenamiento
  en CPU.

### Resultados oficiales

| Métrica | Resultado | Meta Oro |
|---|---:|---:|
| Pesos `.espdl` | 17,1 KB | ≤64 KB |
| MACs | 0,50 M | ≤2 M |
| Pico de activaciones | 16 KB | ≤16 KB |
| Accuracy float | 31,87 % | — |
| Accuracy int8 | 30,72 % | ≥52 % |
| Score | 0,0110 | menor es mejor |

### Interpretación

El presupuesto estructural se cumple completamente: el archivo es muy pequeño,
el pico llega exactamente al límite de Oro y los MACs son sólo una cuarta parte
del máximo. Sin embargo, reducir la capacidad de 27.076 a 5.388 parámetros
costó ~22,7 puntos de accuracy int8 respecto del experimento 1. La pérdida por
cuantización es moderada (1,15 puntos), por lo que el problema principal no es
int8 sino capacidad insuficiente de la arquitectura.

**Conclusión:** no conviene comprimir más este modelo ni aplicar QAT todavía.
El próximo candidato debe mantener el pico temprano de 16 KB, pero añadir
capacidad después del primer downsampling (donde los mapas espaciales son más
pequeños) para recuperar accuracy con poco impacto sobre RAM y MACs.

## Experimento 3 — `candidato_oro_capaz`

### Arquitectura y entrenamiento

- Stem de 7 canales; bloques depthwise separables con canales 7→16→32→64;
  cabeza 1×1 de 128 canales.
- 33.604 parámetros PyTorch; misma receta de KD, SGD y augmentation de los
  experimentos anteriores.
- 200 épocas, batch 128, semilla 0 y MPS. Duración: 4.040 s (67 min).

### Resultados oficiales

| Métrica | Resultado | Meta Oro |
|---|---:|---:|
| Pesos `.espdl` | 58,8 KB | ≤64 KB |
| MACs | 1,04 M | ≤2 M |
| Pico de activaciones | 14 KB | ≤16 KB |
| Accuracy float | 52,56 % | — |
| Accuracy int8 | 46,27 % | ≥52 % |
| Score | 0,0351 | menor es mejor |

### Interpretación

Este es el primer modelo que cumple los tres presupuestos estructurales de
Oro, incluido el tamaño real de `.espdl`. Su accuracy float también supera por
poco la meta. Sin embargo, la cuantización le cuesta **6,29 puntos**, por lo
que no acredita Oro: el problema dominante es ahora robustez a int8, no RAM,
flash, MACs ni capacidad float.

**Conclusión:** mantener esta arquitectura como base para cuantización
consciente del entrenamiento (QAT). Hay 5,2 KB de margen hasta el límite de
pesos, 0,96 M MACs y 2 KB de activaciones, pero no conviene ampliar el modelo
antes de reducir la brecha float→int8.

## Próximo experimento — QAT sobre `candidato_oro_capaz`

Se añadirá una fase de entrenamiento consciente de cuantización sobre esta
arquitectura. El objetivo es recuperar al menos 5,73 puntos de accuracy int8
sin modificar su estructura, manteniendo las métricas físicas ya conseguidas.

## Comandos reproducibles

```bash
# Entrenar y obtener sólo MACs/RAM de Oro.
uv run python campania.py --modo rapido --epocas 200 --niveles oro

# Evaluación oficial del ONNX ya entrenado, sin repetir entrenamiento.
uv run python campania.py --modo completo --solo-evaluar --niveles oro
```
