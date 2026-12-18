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

## Experimento 4 — QAT sobre `candidato_oro_capaz` (`oro_capaz_qat`, 30 épocas)

### Estrategia de cuantización consciente del entrenamiento

Al inspeccionar la configuración `ESPDL_S3_INT8` de `esp-ppq`, se verificó que el
cuantizador objetivo aplica **cuantización simétrica int8 (`[-128, 127]`) por
tensor con escala potencia de 2 (`2^k`)** tanto en pesos como en activaciones
(calibradas con KL), además de fusionar `Conv + BatchNorm`.

Se implementó en [`qat.py`](qat.py) un esquema de QAT alineado con ese hardware:

1. Fusión previa de `Conv2d + BatchNorm2d` en `Conv2d` con `bias=True` a partir
   del checkpoint entrenado `oro_capaz.pth`.
2. *Fake-quantization* simétrica int8 con escala potencia de 2 y estimador
   *Straight-Through* (STE) en pesos de `Conv2d` y `Linear`.
3. Observadores EMA (`momentum=0,05`) de rango máximo absoluto + *fake-quant*
   PoT int8 en las activaciones de entrada de cada capa cuantizable.
4. Recorte de norma de gradientes (`max_norm=1,0`) y guardado del mejor
   checkpoint de validación simulada.

### Entrenamiento

- Inicializado desde `salidas/campania/oro_capaz.pth` (52,56 % float,
  46,27 % int8).
- 30 épocas con KD (`baseline_resnet56.pth`, `alpha=0,9`, `T=4`), `lr=0,002`,
  `wd=1e-4`, `batch=128`, `OneCycleLR`, en MPS (758 s, ~12,6 min).
- La validación simulada PoT int8 subió de **44,52 %** (inicial) a **51,36 %**
  (época 30).

### Resultados oficiales

| Métrica | Resultado | Meta Oro |
|---|---:|---:|
| Pesos `.espdl` | 59,2 KB | ≤64 KB |
| MACs | 1,04 M | ≤2 M |
| Pico de activaciones | 14,0 KB | ≤16 KB |
| Accuracy float | 50,80 % | — |
| Accuracy int8 | **51,98 %** | ≥52,00 % |
| Score | 0,0353 | menor es mejor |

### Interpretación

QAT recuperó **+5,71 puntos** de accuracy int8 respecto de PTQ (46,27 % →
51,98 %), quedando a sólo **0,02 %** (2 imágenes de test) del umbral oficial de
Oro, sin modificar la arquitectura ni superar los límites de memoria o MACs.
Como la validación seguía en ascenso en la época 30, se lanza una corrida más
larga (50 épocas, `lr=0,003`) para superar holgadamente el 52,00 %.

## Experimento 5 — QAT extendido (`oro_capaz_qat50`, 50 épocas)

### Entrenamiento

- Misma inicialización (`oro_capaz.pth`) y receta QAT + KD que el experimento 4,
  ampliada a 50 épocas con `lr=0,003` y `wd=1e-4` en MPS (1.234 s, ~20,5 min).
- La validación simulada PoT int8 alcanzó **51,64 %** en la época 50.

### Resultados oficiales

| Métrica | Resultado | Meta Oro |
|---|---:|---:|
| Pesos `.espdl` | 59,2 KB | ≤64 KB |
| MACs | 1,04 M | ≤2 M |
| Pico de activaciones | 14,0 KB | ≤16 KB |
| Accuracy float | 50,92 % | — |
| Accuracy int8 | **51,60 %** | ≥52,00 % |
| Score | 0,0353 | menor es mejor |

### Interpretación

Aunque la validación y el accuracy float mejoraron ligeramente respecto del
experimento 4, el accuracy int8 oficial en test quedó en **51,60 %** (0,38
puntos por debajo del 51,98 % de 30 épocas). Esto indica que `candidato_oro_capaz`
con 32.986 parámetros está muy cerca de su techo bajo cuantización PoT int8 por
tensor (~51,6–52,0 %). Para certificar Oro con margen sin depender de variación
entre semillas, conviene aprovechar el presupuesto libre restante (4,8 KB de
`.espdl`, 0,96 M MACs y 2 KB de activaciones) o entrenar desde cero con QAT en las
últimas épocas.

## Experimento 6 — `candidato_plata`

### Arquitectura y entrenamiento

- Stem de 12 canales; tres bloques depthwise separables (`dws`) con canales
  12→24→40; cabeza 1×1 de 64 canales.
- 14.616 parámetros PyTorch (14.288 en el grafo ONNX); misma receta de SGD,
  augmentation y KD (`baseline_resnet56.pth`, `alpha=0,9`, `T=4`) que los
  experimentos anteriores.
- 200 épocas, batch 128, semilla 0 y MPS. Duración: 6.201 s (~103 min);
  validación final: 48,58 %.

### Resultados oficiales

| Métrica | Resultado | Meta Plata |
|---|---:|---:|
| Pesos `.espdl` | 31,0 KB | ≤128 KB |
| MACs | 1,26 M | ≤8 M |
| Pico de activaciones | 24,0 KB | ≤24 KB |
| Accuracy float | 48,61 % | — |
| Accuracy int8 | **44,56 %** | ≥62,00 % |
| Score | 0,0213 | menor es mejor |

### Interpretación

`candidato_plata` cumple con holgura el presupuesto de pesos (31,0 KB vs.
128 KB) y de cómputo (1,26 M vs. 8 M MACs), y ajusta exactamente al límite de
activaciones de Plata (24,0 KB). Sin embargo, con sólo 14,6 K parámetros su
capacidad es insuficiente para alcanzar el 62 % exigido en Plata, y además
sufre una caída de **4,05 puntos** al cuantizar a int8 (48,61 % → 44,56 %).

## Experimento 7 — `candidato_oro_v2` (PTQ y QAT — **Cumple Oro**)

### Arquitectura y entrenamiento

- Stem de 7 canales; bloques depthwise separables (`dws`) con canales
  7→20→40→68; cabeza 1×1 de 128 canales.
- Diseñada para aprovechar el margen restante de Oro respecto de
  `candidato_oro_capaz` (37.404 parámetros PyTorch; 36.710 en ONNX).
- **Fase 1 (FP32 + KD):** 200 épocas, `batch=128`, `seed=0`, KD desde
  `baseline_resnet56.pth` (`alpha=0,9`, `T=4`), en MPS (4.312 s, ~72 min;
  validación final: 56,20 %).
- **Fase 2 (QAT + KD):** 30 épocas desde `oro_v2.pth`, `lr=0,002`, `wd=1e-4`,
  en MPS (795 s, ~13,3 min; validación simulada PoT int8 final: 55,72 %).

### Resultados oficiales

| Métrica | `oro_v2` (PTQ) | `oro_v2_qat` (QAT) | Meta Oro |
|---|---:|---:|---:|
| Pesos `.espdl` | 62,9 KB | **63,3 KB** | ≤64,0 KB |
| MACs | 1,22 M | **1,22 M** | ≤2,00 M |
| Pico de activaciones | 14,0 KB | **14,0 KB** | ≤16,0 KB |
| Accuracy float | 56,67 % | 55,37 % | — |
| Accuracy int8 (sim) | 51,80 % | **55,87 %** | ≥52,00 % |
| Nivel cumplido | ninguno | **Oro** | Oro |
| Score | 0,0380 | 0,0382 | menor es mejor |

### Interpretación

Con sólo +3.724 parámetros adicionales en las etapas intermedias (16×16, 8×8 y
4×4), `candidato_oro_v2` elevó su accuracy float a 56,67 % manteniendo el pico de
activaciones en 14,0 KB. Bajo PTQ perdió 4,87 puntos (51,80 % int8), quedando a
0,20 % de Oro; tras 30 épocas de QAT recuperó **+4,07 puntos** en int8
(**55,87 %**), certificando el nivel **Oro** con **+3,87 puntos** de margen y
respetando todos los límites de memoria y cómputo.

## Experimento 8 — `plata_c36` (ResNet compacto para Plata)

### Arquitectura y entrenamiento

- Stem de 16 canales con `stride=2` (baja de 32×32 a 16×16 desde la primera
  capa); tres etapas `basic` residuales con canales 16→32→36 (2 bloques por
  etapa); sin cabeza 1×1.
- 93.468 parámetros PyTorch (93.048 en ONNX).
- 200 épocas, `batch=128`, `seed=0`, KD desde `baseline_resnet56.pth`
  (`alpha=0,9`, `T=4`), en MPS (3.045 s, ~50,8 min; validación final: 59,50 %).

### Resultados oficiales

| Métrica | Resultado | Meta Plata |
|---|---:|---:|
| Pesos `.espdl` | 119,6 KB | ≤128,0 KB |
| MACs | 5,31 M | ≤8,00 M |
| Pico de activaciones | 12,0 KB | ≤24,0 KB |
| Accuracy float | 59,08 % | — |
| Accuracy int8 (sim) | **57,99 %** | ≥62,00 % |
| Nivel cumplido | ninguno | Plata |
| Score | 0,0842 | menor es mejor |

### Interpretación

`plata_c36` cumple con holgura todos los límites físicos de **Plata**: deja
8,4 KB libres en `.espdl`, 2,69 M MACs libres y 12,0 KB libres en pico de
activaciones gracias al `stride=2` en el stem. Además, los bloques `basic`
muestran buena robustez a cuantización (sólo 1,09 puntos de caída float→int8).
Sin embargo, el downsampling temprano de 32×32 a 16×16 en la primera capa
limita la accuracy float a 59,08 %, por lo que queda a 4,01 puntos de la meta
de Plata (62,00 %). Para alcanzar Plata conviene aprovechar los 12 KB de RAM y
2,69 M MACs libres evitando el `stride=2` en el stem (p. ej. `stem=(12, 1)` con
`12→24→36/40`) o aumentando ligeramente los canales en las etapas finales.

## Experimento 9 — `plata_v2` (stem sin downsampling)

### Arquitectura y entrenamiento

- Mantiene la familia residual `basic` de `plata_c36`, pero cambia a
  `stem=(12,1)` para conservar 32×32 al inicio; etapas 18→32→36, con dos bloques
  por etapa y downsampling posterior.
- 95.736 parámetros PyTorch (95.294 en ONNX); 200 épocas con KD del baseline,
  batch 128, semilla 0, MPS.
- Validación máxima: 61,28 % (época 195); última época: 61,02 %.

### Resultados oficiales

| Métrica | Resultado | Meta Plata |
|---|---:|---:|
| Pesos `.espdl` | 123,8 KB | ≤128 KB |
| MACs | 6,01 M | ≤8 M |
| Pico de activaciones | 21 KB | ≤24 KB |
| Accuracy float | 61,60 % | — |
| Accuracy int8 | 60,93 % | ≥62 % |
| Score | 0,0891 | menor es mejor |

Conservar resolución completa en el stem mejoró el accuracy respecto de
`plata_c36` (57,99 %→60,93 % int8), a costa de usar 9,6 KB más de pesos y 9 KB
más de activaciones. El modelo queda 1,07 puntos debajo de Plata.

## Experimentos 10–12 — QAT y fine-tuning de `plata_v2`

Se probaron tres variantes de entrenamiento sobre el mismo grafo para separar
el efecto de la cuantización y de la receta:

| Variante | Receta | Pesos | Float | Int8 | Validación simulada máxima |
|---|---|---:|---:|---:|---:|
| `plata_v2_qat` | QAT 30 ép., `lr=0,002`, KD `alpha=0,9` | 124,9 KB | 60,99 % | **61,60 %** | 61,26 % |
| `plata_v2_qat_a05` | QAT 30 ép., `lr=0,001`, KD `alpha=0,5` | 124,2 KB | 61,17 % | 61,20 % | 61,14 % |
| `plata_v2_ft` | fine-tuning FP32 50 ép., `lr=0,005`, KD `alpha=0,9`, semilla 1 | 123,2 KB | **61,94 %** | 61,35 % | 61,90 % |

El QAT directo con `alpha=0,9` fue el mejor de estas pruebas: subió 0,67 puntos
int8 sobre PTQ (60,93 %→61,60 %). Reducir `alpha` a 0,5 no ayudó. El
fine-tuning FP32 elevó validación y accuracy float, pero por sí solo produjo
61,35 % int8; por eso se combinó luego con QAT.

## Experimento 13 — `plata_v2_ft_qat`

- Inicializado desde `plata_v2_ft`; QAT 30 épocas, `lr=0,002`, `wd=1e-4`, KD
  `alpha=0,9`, MPS.
- Validación simulada máxima: 61,54 % en época 15.
- Resultado oficial: **124,2 KB**, 6,01 M MACs, 21 KB activaciones,
  61,64 % float y **61,40 % int8** (score 0,0894).

Esta secuencia mejoró sobre el fine-tuning PTQ (61,35→61,40 % int8), pero no
superó el QAT directo del experimento 10.

## Experimento 14 — `plata_v2_qat50`

- QAT desde `plata_v2`, 50 épocas, `lr=0,003`, `wd=1e-4`, KD `alpha=0,9`, MPS.
- Validación simulada máxima: 61,10 %.
- Resultado oficial: **123,6 KB**, 6,01 M MACs, 21 KB activaciones,
  61,34 % float y **61,32 % int8** (score 0,0890).

Extender el QAT de 30 a 50 épocas no mejoró la precisión; el mejor resultado
sigue siendo `plata_v2_qat` con 61,60 % int8.

## Búsqueda estática de capacidad adicional

Se cuantizaron variantes aleatorias sólo para medir tamaño, MACs y RAM, usando
el mismo set de calibración de validación. No se midió test ni se entrenaron;
son pruebas de factibilidad, no resultados de modelos:

| Canales de etapas | `.espdl` inicial | MACs | Pico de activaciones | Resultado |
|---|---:|---:|---:|---|
| 18→32→38 | 128,02 KB | 6,08 M | 21,34 KB | excede por 16 bytes |
| 18→30→38 | 123,17 KB | 5,84 M | 21,34 KB | entra, no entrenado |
| 18→30→40 | 128,00 KB | 5,91 M | 21,34 KB | justo en el límite, no entrenado |
| 17→30→40 | 126,66 KB estimados al calibrar | 5,62 M | 20,84 KB | entrenado como `plata_v3`; tamaño oficial 127,9 KB |

Las recetas probadas sobre `plata_v2` no han cruzado el 62 % int8; la mejor
entrega Plata sigue pendiente.

## Experimento 15 — `plata_v3`

- Arquitectura residual `basic`, `stem=(12,1)`, canales 17→30→40 y dos bloques
  por etapa. El análisis estático con esp-ppq estimó 126,66 KB `.espdl`,
  5,62 M MACs y 20,84 KB de pico.
- Entrenado desde cero por 200 épocas en MPS, con KD (`alpha=0,9`, `T=4`),
  `batch=128`, semilla 0. Duración: 3.626 s (60,4 min).
- La primera ejecución se interrumpió alrededor de la época 30. La corrida se
  reinició y completó; ahora conserva checkpoint y progreso cada 5 épocas.

### Resultados oficiales

| Métrica | Resultado | Meta Plata |
|---|---:|---:|
| Pesos `.espdl` | 127,9 KB | ≤128 KB |
| MACs | 5,62 M | ≤8 M |
| Pico de activaciones | 20,5 KB | ≤24 KB |
| Accuracy float | 60,50 % | — |
| Accuracy int8 | 59,94 % | ≥62 % |
| Score | 0,0898 | menor es mejor |

La arquitectura cabe, pero el reparto 17→30→40 no superó `plata_v2`: perdió
0,99 puntos de accuracy int8 y dejó apenas 0,1 KB de margen en flash. No es
mejor candidata para Plata.

## Experimento 16 — `plata_v2_qat_s1` (selección por validación)

- Mismo checkpoint FP32 de `plata_v2`; QAT 30 épocas, `lr=0,002`, `wd=1e-4`,
  KD `alpha=0,9`, semilla 1, MPS.
- Validación fake-int8 máxima: **60,96 %**, menor que el 61,26 % de
  `plata_v2_qat` con semilla 0.
- No se evaluó en test porque no superó al checkpoint ya seleccionado en
  validación; no cuenta como resultado oficial.

## Experimento 17 — `resnet20_10_24_40` (ResNet-20 angosta + KD — **Cumple Bronce**)

> No confundir con el experimento 1 (`candidato_bronce`, red `dws`), que no
> acreditó ningún nivel. Este es el modelo con el que se acreditó Bronce.

### Arquitectura

- ResNet-20 de He et al. para CIFAR (`resnet_cifar(3, anchos=(10, 24, 40))`):
  stem 3×3 de 10 canales con `stride=1`, tres etapas `basic` de 3 bloques cada
  una con 10→24→40 canales y downsampling en las etapas 2 y 3; sin cabeza 1×1.
- 120.726 parámetros PyTorch (120.208 en ONNX).
- Los 10 canales a 32×32 salen del presupuesto de activaciones: dentro de un
  bloque residual conviven tres tensores int8 de 32×32×10 = 30.720 B, por
  debajo de 32.768 B. Con 11 canales serían 33.792 B y no entraría. El pico
  medido (30,0 KB, en `features.1/c2`) coincide con esa cuenta.
- Antes de entrenar se exportó y midió el `.espdl` de variantes de ancho:
  (10, 24, 40) entra en 160 KB; (10, 20, 48) y (10, 32, 40) rondan 186 KB.

### Entrenamiento

- 300 épocas, batch 128, semilla 0, KD desde `baseline_resnet56.pth`
  (`alpha=0,9`, `T=4`), SGD nesterov con OneCycleLR, crop + flip.
- Entrenado en CPU (Linux), ~145 s por época.
- Se usó la versión original de `entrenar.py` del curso, que guarda el modelo
  de la **última** época. La versión actual de este repositorio guarda el
  checkpoint de mejor validación, por lo que reentrenar con ella puede dar un
  resultado algo distinto.
- Se entrenaron dos semillas y se eligió por validación, sin mirar test:
  semilla 0 con 65,62 % int8 en validación (512 imágenes para calibrar y 4.488
  para medir) contra 65,31 % de la semilla 1. El test se corrió una sola vez,
  sobre el modelo elegido.

### Resultados oficiales

| Métrica | Resultado | Meta Bronce |
|---|---:|---:|
| Pesos `.espdl` | 159,1 KB (162.960 B) | ≤160 KB |
| MACs | 18,28 M | ≤30 M |
| Pico de activaciones | 30,0 KB | ≤32 KB |
| Accuracy float | 65,33 % | — |
| Accuracy int8 | **64,46 %** | ≥63 % |
| Nivel cumplido | **Bronce** | Bronce |
| Score | 0,1565 | menor es mejor |

Los archivos de esta corrida están en `resultados/bronce/`
(`bronce_300ep.onnx`, `.pth`, `.log.json` y `bronce_300ep_test.json`, que es la
salida de `evaluar.py`).

### Interpretación

Una ResNet clásica angosta, sin downsampling temprano y con KD, acredita
Bronce con 1,46 puntos de margen en accuracy. Los bloques `basic` son robustos
a la cuantización PoT int8 sin QAT: pierden sólo 0,87 puntos (65,33 % →
64,46 %), contra las caídas de 4 a 6 puntos de las redes `dws`. El límite que
manda es la memoria: el `.espdl` queda a 0,9 KB del máximo y el pico a 2 KB.
Cerca del 68 % de los parámetros están en la tercera etapa (40 canales a 8×8).

## Resumen comparativo global

| Experimento | Modelo | Parámetros | Pesos `.espdl` | MACs | Pico RAM | Float | Int8 (sim) | Nivel | Score |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | `baseline_resnet56` | 859.492 | 949,0 KB | 125,75 M | 48,0 KB | — | 71,83 % | — | — |
| 1 | `bronce` | 27.076 | 45,5 KB | 2,62 M | 32,0 KB | 55,52 % | 53,39 % | — | 0,0344 |
| 2 | `oro` | 5.388 | 17,1 KB | 0,50 M | 16,0 KB | 31,87 % | 30,72 % | — | 0,0110 |
| 3 | `oro_capaz` | 32.986 | 58,8 KB | 1,04 M | 14,0 KB | 52,56 % | 46,27 % | — | 0,0351 |
| 4 | `oro_capaz_qat` (30 ép.) | 32.986 | 59,2 KB | 1,04 M | 14,0 KB | 50,80 % | 51,98 % | — | 0,0353 |
| 5 | `oro_capaz_qat50` (50 ép.) | 32.986 | 59,2 KB | 1,04 M | 14,0 KB | 50,92 % | 51,60 % | — | 0,0353 |
| 6 | `plata` | 14.288 | 31,0 KB | 1,26 M | 24,0 KB | 48,61 % | 44,56 % | — | 0,0213 |
| 7a | `oro_v2` (PTQ) | 36.710 | 62,9 KB | 1,22 M | 14,0 KB | 56,67 % | 51,80 % | — | 0,0380 |
| 7b | `oro_v2_qat` (QAT 30 ép.) | 36.710 | 63,3 KB | 1,22 M | 14,0 KB | 55,37 % | **55,87 %** | **Oro** | 0,0382 |
| 8 | `plata_c36` (PTQ) | 93.048 | 119,6 KB | 5,31 M | 12,0 KB | 59,08 % | **57,99 %** | — | 0,0842 |
| 9 | `plata_v2` (PTQ) | 95.294 | 123,8 KB | 6,01 M | 21,0 KB | 61,60 % | 60,93 % | — | 0,0891 |
| 10 | `plata_v2_qat` | 95.294 | 124,9 KB | 6,01 M | 21,0 KB | 60,99 % | **61,60 %** | — | 0,0897 |
| 11 | `plata_v2_qat_a05` | 95.294 | 124,2 KB | 6,01 M | 21,0 KB | 61,17 % | 61,20 % | — | 0,0894 |
| 12 | `plata_v2_ft` | 95.294 | 123,2 KB | 6,01 M | 21,0 KB | 61,94 % | 61,35 % | — | 0,0888 |
| 13 | `plata_v2_ft_qat` | 95.294 | 124,2 KB | 6,01 M | 21,0 KB | 61,64 % | 61,40 % | — | 0,0894 |
| 14 | `plata_v2_qat50` | 95.294 | 123,6 KB | 6,01 M | 21,0 KB | 61,34 % | 61,32 % | — | 0,0890 |
| 15 | `plata_v3` | 99.314 | 127,9 KB | 5,62 M | 20,5 KB | 60,50 % | 59,94 % | — | 0,0898 |
| 17 | `resnet20_10_24_40` (`bronce_300ep`) | 120.208 | 159,1 KB | 18,28 M | 30,0 KB | 65,33 % | **64,46 %** | **Bronce** | 0,1565 |

## Conclusiones generales

1. **Presupuesto de memoria vs. capacidad:** reducir canales tempranos a 32×32
   (`stem=7`) controla el pico de activaciones en 14,0 KB, mientras que
   concentrar canales tras los *downsamplings* (`7→20→40→68`, `head=128`)
   permite alcanzar 56,67 % float dentro de 64 KB y 2 M MACs.
2. **Cuantización en ESP32-S3 (`esp-ppq`):** al usar cuantización simétrica int8
   por tensor con escala potencia de 2 (`2^k`), las capas *depthwise
   separable* sufren caídas de 4–6 puntos bajo PTQ.
3. **Impacto de QAT:** el entrenamiento consciente de cuantización
   alineado con `ESPDL_S3_INT8` (`qat.py`) recuperó +5,71 puntos en
   `oro_capaz_qat` (51,98 %) y +4,07 puntos en `oro_v2_qat` (**55,87 %**),
   permitiendo certificar el nivel **Oro** con amplio margen. En `plata_v2`, QAT
   recuperó 0,67 puntos, pero dejó la accuracy 0,40 puntos bajo el mínimo Plata.
4. **Plata sigue sin acreditarse:** la mejor métrica int8 de los candidatos
   Plata evaluados oficialmente es 61,60 % (`plata_v2_qat`), 0,40 puntos bajo
   el umbral. `plata_v3` no mejoró la accuracy y agotó casi todo el presupuesto
   de flash.
5. **Bronce acreditado:** la ResNet-20 angosta `resnet20_10_24_40` con KD
   (300 épocas) logró 64,46 % int8 con 159,1 KB, 18,28 M MACs y 30 KB de pico.
   Las redes residuales `basic` toleran bien la cuantización sin QAT.

## Comandos reproducibles

```bash
# Entrenar candidato_oro_v2 (FP32 + KD) y evaluar PTQ.
uv run python entrenar.py candidato_oro_v2 --epocas 200 --bs 128 --seed 0 \
  --teacher baseline_resnet56.pth --nombre oro_v2 --salidas salidas/campania
PYTHONHASHSEED=0 uv run python evaluar.py salidas/campania/oro_v2.onnx \
  --json salidas/campania/oro_v2.metricas.json --device cpu

# Fine-tuning QAT desde oro_v2.pth y evaluación oficial (certifica Oro).
uv run python entrenar.py candidato_oro_v2 --resume salidas/campania/oro_v2.pth \
  --qat --epocas 30 --lr 0.002 --wd 1e-4 --teacher baseline_resnet56.pth \
  --nombre oro_v2_qat --salidas salidas/campania
PYTHONHASHSEED=0 uv run python evaluar.py salidas/campania/oro_v2_qat.onnx \
  --json salidas/campania/oro_v2_qat.metricas.json --device cpu
```

```bash
# Bronce: ResNet-20 (10, 24, 40) + KD, 300 épocas (experimento 17).
uv run python entrenar.py resnet20_10_24_40 --epocas 300 --bs 128 --seed 0 \
  --teacher baseline_resnet56.pth --nombre bronce_300ep
# Volver a medir el modelo entregado (usa el test; resultado en salidas/).
PYTHONHASHSEED=0 uv run python evaluar.py resultados/bronce/bronce_300ep.onnx \
  --json salidas/bronce_300ep_recheck.json --device cpu
```
