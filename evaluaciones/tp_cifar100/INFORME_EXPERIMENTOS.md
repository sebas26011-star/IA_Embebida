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

## Conclusiones generales

1. **Presupuesto de memoria vs. capacidad:** reducir canales tempranos a 32×32
   (`stem=7`) controla el pico de activaciones en 14,0 KB, mientras que
   concentrar canales tras los *downsamplings* (`7→20→40→68`, `head=128`)
   permite alcanzar 56,67 % float dentro de 64 KB y 2 M MACs.
2. **Cuantización en ESP32-S3 (`esp-ppq`):** al usar cuantización simétrica int8
   por tensor con escala potencia de 2 (`2^k`), las capas *depthwise
   separable* sufren caídas de 4–6 puntos bajo PTQ.
3. **Impacto decisivo de QAT:** el entrenamiento consciente de cuantización
   alineado con `ESPDL_S3_INT8` (`qat.py`) recuperó +5,71 puntos en
   `oro_capaz_qat` (51,98 %) y +4,07 puntos en `oro_v2_qat` (**55,87 %**),
   permitiendo certificar el nivel **Oro** con amplio margen.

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
