# Resumen del análisis de rendimiento de MapNet

## 1. Objetivo

Se realizaron pruebas de rendimiento del modelo **MapNet entrenado con el dataset Parrot Bebop 2 v2_3**, con el propósito de determinar si puede ejecutarse en tiempo real durante una futura integración con ROS.

Se evaluaron dos configuraciones:

- **T=1:** el modelo recibe una sola imagen por entrada.
- **T=3:** el modelo recibe tres imágenes por entrada, utilizando `skip=10`.

También se compararon dos dispositivos de procesamiento:

- GPU NVIDIA RTX 3500 Ada Laptop GPU (12 GB VRAM).
- CPU, sin utilizar aceleración GPU.

Todas las pruebas utilizaron el mismo checkpoint:

`experiments/Bebop/v2_3/bebop_mapnet_wd1e-4_2000/best_model.pth.tar`

La evaluación se realizó con batch size 1, 30 iteraciones de calentamiento (*warmup*) y 300 iteraciones medidas.

---

## 2. Configuración del experimento

| Parámetro | Valor |
|---|---|
| Modelo | MapNet |
| Backbone | ResNet34 |
| Dataset | Bebop v2_3 |
| Imágenes de evaluación | 588 |
| Secuencias | 4 |
| Resolución de entrada | 456 × 256 |
| Batch size | 1 |
| T=1 | 1 imagen por clip |
| T=3 | 3 imágenes por clip |
| Skip | 10 frames |
| Warmup | 30 iteraciones |
| Iteraciones medidas | 300 |
| FPS de referencia del Bebop | 30 FPS |
| Presupuesto por imagen | 33.33 ms |

En T=3, las tres imágenes corresponden a posiciones temporales separadas por diez frames. Por tanto, el intervalo entre la primera y la última imagen es de 20 frames.

---

## 3. Resultados obtenidos

Se midieron dos etapas:

1. **Inferencia pura:** tiempo necesario para ejecutar el modelo sobre un tensor previamente preparado y almacenado en GPU o CPU.
2. **Dataset → predicción:** tiempo que incluye la lectura de datos, transformaciones, transferencia de datos al dispositivo y ejecución del modelo.

### 3.1. Resultados de inferencia pura

| Métrica | GPU T=1 | GPU T=3 | CPU T=1 | CPU T=3 |
|---|---:|---:|---:|---:|
| Latencia media (ms) | 2.30 | 4.86 | 365.86 | 592.91 |
| Latencia mediana (ms) | 2.26 | 4.79 | 366.43 | 592.85 |
| P95 (ms) | 2.62 | 5.19 | 417.76 | 680.65 |
| P99 (ms) | 2.65 | 5.22 | 436.14 | 714.65 |
| Latencia máxima (ms) | 3.00 | 5.28 | 445.39 | 896.23 |
| Clips/s | 434.73 | 205.87 | 2.73 | 1.69 |

### 3.2. Resultados de Dataset → predicción

| Métrica | GPU T=1 | GPU T=3 | CPU T=1 | CPU T=3 |
|---|---:|---:|---:|---:|
| Latencia media (ms) | 2.53 | 5.37 | 365.63 | 628.96 |
| Latencia mediana (ms) | 2.43 | 5.22 | 372.02 | 634.16 |
| P95 (ms) | 2.84 | 5.74 | 424.58 | 691.21 |
| P99 (ms) | 3.75 | 6.08 | 442.68 | 717.72 |
| Latencia máxima (ms) | 15.71 | 28.02 | 455.85 | 734.36 |
| Clips/s | 394.69 | 186.18 | 2.73 | 1.59 |

**Nota:** En T=3, los valores de clips/s representan clips procesados por segundo, no predicciones individuales por segundo. El modelo produce tres salidas por clip, pero la evaluación utiliza la predicción central.

---

## 4. Análisis de los resultados

### 4.1. Impacto del uso de GPU

La diferencia entre utilizar GPU y CPU es considerable.

Para T=1, la inferencia pura presenta:

- GPU: 2.30 ms.
- CPU: 365.86 ms.

Esto significa que la GPU es aproximadamente **159 veces más rápida** que la CPU en términos de latencia media.

Para T=3:

- GPU: 4.86 ms.
- CPU: 592.91 ms.

La GPU es aproximadamente **122 veces más rápida**.

Estos resultados muestran que, para el hardware evaluado, utilizar aceleración GPU representa una ventaja fundamental para ejecutar MapNet con baja latencia.

### 4.2. Impacto de utilizar T=1 o T=3

La configuración T=1 presenta menor latencia porque procesa una sola imagen por entrada.

En GPU:

- T=1: 2.30 ms de inferencia pura.
- T=3: 4.86 ms de inferencia pura.

Por tanto, T=1 requiere aproximadamente la mitad del tiempo de inferencia que T=3.

Además, T=1 tiene una ventaja importante para aplicaciones en tiempo real: no necesita esperar a reunir imágenes temporalmente separadas para construir el clip.

En T=3, con `skip=10`, se utilizan imágenes separadas por diez frames. Esto introduce una dependencia temporal en la construcción del clip, aunque el `forward()` de MapNet procesa individualmente las imágenes mediante ResNet34 y no realiza fusión temporal explícita.

Es importante recordar que la configuración utilizada durante el entrenamiento incluye restricciones temporales en la función de pérdida. Por ello, no debe suponerse que T=1 y T=3 tendrán necesariamente la misma precisión.

### 4.3. Viabilidad para procesamiento en tiempo real

El Parrot Bebop 2 transmite video a 30 FPS.

Esto establece un presupuesto aproximado de:

\[
t_{\text{frame}}=\frac{1000}{30}=33.33\text{ ms}
\]

Comparando este presupuesto con los resultados:

| Configuración | Latencia media Dataset → predicción | ¿Está por debajo de 33.33 ms? |
|---|---:|---|
| GPU T=1 | 2.53 ms | Sí |
| GPU T=3 | 5.37 ms | Sí |
| CPU T=1 | 365.63 ms | No |
| CPU T=3 | 628.96 ms | No |

Las dos configuraciones GPU presentan latencias inferiores al presupuesto de 33.33 ms.

En cambio, las configuraciones CPU superan considerablemente ese límite.

**Interpretación:** los resultados indican que MapNet tiene potencial para procesar imágenes a la frecuencia de 30 FPS utilizando la GPU evaluada. Sin embargo, todavía es necesario validar el rendimiento del sistema completo mediante ROS y el stream real del dron.

---

## 5. Consideraciones sobre el hardware

Las pruebas también permiten establecer que el modelo no depende exclusivamente de una GPU para funcionar.

MapNet puede ejecutarse en CPU, siempre que se disponga de un entorno compatible con las dependencias del proyecto y suficiente memoria.

Sin embargo, existe una diferencia importante entre:

- **Portabilidad:** posibilidad de ejecutar el modelo en diferentes computadoras.
- **Rendimiento:** velocidad con la que cada computadora puede generar estimaciones de pose.

Por lo tanto:

- Una computadora sin GPU dedicada puede ejecutar MapNet mediante CPU.
- Una computadora con GPU NVIDIA compatible puede aprovechar CUDA.
- Las GPU integradas Intel o AMD no utilizan automáticamente CUDA; su aceleración depende de la compatibilidad con otros backends de PyTorch.

Los resultados obtenidos con la RTX 3500 Ada son específicos de ese hardware y no deben generalizarse directamente a otras computadoras.

---

## 6. Recomendaciones

A partir de los resultados, recomiendo continuar con las siguientes actividades:

| Prioridad | Actividad | Objetivo |
|---|---|---|
| Alta | Comparar precisión T=1 vs. T=3 | Determinar si la reducción de latencia afecta la precisión de posición y orientación. |
| Alta | Integrar MapNet con ROS | Evaluar el funcionamiento del modelo con imágenes reales del Bebop. |
| Alta | Medir latencia de extremo a extremo | Incluir recepción, decodificación, preprocesamiento, inferencia y publicación de poses. |
| Media | Evaluar estabilidad térmica | Verificar que la GPU mantenga un rendimiento estable durante ejecuciones prolongadas. |
| Media | Evaluar diferentes computadoras | Determinar los requisitos mínimos de hardware para ejecutar MapNet. |
| Media | Analizar pérdida de frames | Comprobar si el sistema puede mantener el procesamiento sin acumular retrasos. |

### Recomendación sobre la configuración final

Como punto de partida para la integración con ROS, recomiendo:

| Parámetro | Configuración |
|---|---|
| Modelo | MapNet |
| Backbone | ResNet34 |
| Dispositivo | NVIDIA GPU (CUDA) |
| Batch size | 1 |
| Número de imágenes (T) | 1 |
| Checkpoint | `best_model.pth.tar` |
| Entrada | Una imagen del stream del Bebop |

Esta configuración es una candidata adecuada por su baja latencia. La selección definitiva de T=1 dependerá de los resultados de precisión.

---

## 7. Conclusión general

Los experimentos realizados demuestran que MapNet puede ejecutarse en diferentes configuraciones de hardware, tanto CPU como GPU, aunque el rendimiento depende considerablemente del dispositivo utilizado.

La NVIDIA RTX 3500 Ada obtuvo los mejores resultados, alcanzando una latencia media de inferencia pura de **2.30 ms para T=1** y **4.86 ms para T=3**. Ambos resultados están considerablemente por debajo de los 33.33 ms disponibles por frame para un stream de 30 FPS.

Por otro lado, la ejecución mediante CPU presentó latencias medias de 365.86 ms para T=1 y 592.91 ms para T=3, lo que impide alcanzar la frecuencia de procesamiento requerida.

En consecuencia, **se recomienda utilizar aceleración GPU para la implementación de MapNet en el sistema de estimación de pose del Parrot Bebop 2**. La configuración T=1 representa una alternativa especialmente prometedora debido a su baja latencia y a que permite procesar imágenes individualmente.

No obstante, antes de considerar que el sistema cumple con los requisitos de tiempo real, será necesario realizar pruebas de integración con ROS, evaluar la precisión de ambas configuraciones y medir el rendimiento completo utilizando el stream real del dron.

---

### 8. Archivos de resultados

Los resultados individuales de las pruebas quedaron almacenados en:

`/data/research/mapnet/geomapnet/benchmark_results/`

| Configuración | Archivo |
|---|---|
| GPU T=1 (1000 iteraciones) | `mapnet_v2_3_T1_20261126_184602.json` |
| GPU T=3 (1000 iteraciones) | `mapnet_v2_3_T3_20261126_184514.json` |
| GPU T=1 (5000 iteraciones) | `mapnet_v2_3_T1_20261126_184442.json` |
| CPU T=1 (300 iteraciones) | `mapnet_v2_3_T1_20261126_190517.json` |
| CPU T=3 (300 iteraciones) | `mapnet_v2_3_T3_20261126_191642.json` |

**Nota para el informe:** para la comparación principal se utilizaron las pruebas GPU de 5000 iteraciones para T=1 y 1000 iteraciones para T=3, mientras que las pruebas CPU utilizaron 300 iteraciones. Las diferencias de duración deben mencionarse como una limitación metodológica; sería conveniente repetir las cuatro configuraciones con el mismo número de iteraciones para obtener una comparación experimental más uniforme.