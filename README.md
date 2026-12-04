# Predicción de Cáncer de Pulmón mediante Perceptrón Multicapa (MLP)

Proyecto Final de Aprendizaje Automático (Grado en Ingeniería Matemática, Universidad Francisco de Vitoria - Curso 2026-2027).

Autoras: Ana Yiwen Cornejo y Paula Sanz

## Resumen

El cáncer de pulmón es una de las enfermedades oncológicas con mayor tasa de mortalidad, por lo que contar con herramientas que ayuden a detectar casos de riesgo de forma temprana resulta de gran utilidad. En este trabajo se desarrolla un modelo de clasificación binaria basado en un Perceptrón Multicapa (MLP) programado en Python utilizando la librería NumPy. A partir de un conjunto de datos de 309 pacientes con 15 variables clínicas y de hábitos de vida, se analiza el fuerte desbalanceo entre pacientes diagnosticados con cáncer y pacientes sanos, y se soluciona incorporando pesos por clase (class weights) en el algoritmo de retropropagación. Se evalúa una arquitectura de una capa oculta (15-8-1) con función de activación sigmoide, comparando su rendimiento con y sin ponderación de clases, frente a distintas configuraciones de hiperparámetros y un modelo de Regresión Logística. Los resultados muestran que el ajuste de pesos evita que la red prediga únicamente la clase mayoritaria y permite obtener un equilibrio razonable entre sensibilidad y especificidad. Finalmente, se analizan las limitaciones del tamaño muestral y se proponen mejoras futuras.

## Dataset y Preprocesamiento

El conjunto de datos cuenta con 309 pacientes y 15 variables predictoras (edad, género, tabaquismo, fatiga, tos, alergias, etc.).

- Fuente original: [Dataset "Lung Cancer" de Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer)
- Limpieza y codificación: Eliminación de espacios en los encabezados y mapeo de variables binarias `{1, 2}` a `{0, 1}` (`dataset_limpio_pulmon.csv`).
- Tratamiento del desbalanceo: El dataset contiene un 87,38% de casos positivos frente a un 12,62% de sanos, lo que se resuelve aplicando pesos por clase (*class weights*) inversamente proporcionales a su frecuencia durante el entrenamiento.
- Estandarización sin fuga de datos: Normalización ajustada exclusivamente sobre el conjunto de entrenamiento (80%) y aplicada al conjunto de prueba (20%).

## Arquitectura y Resultados

Se empleó una arquitectura 15 - 8 - 1 (15 entradas, 1 capa oculta de 8 neuronas y 1 salida) con función de activación sigmoide y Error Cuadrático Medio (ECM).

### Comparativa en el conjunto de prueba (N_test = 62)

| Modelo / Configuración | Accuracy | Precision | Recall (+) | Especificidad (-) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MLP (15-8-1, η=0,05) sin pesos | 87,10% | 88,33% | 98,15% | 12,50% | 0,9298 |
| MLP (15-8-1, η=0,05) con pesos | 87,10% | 96,00% | 88,89% | 75,00% | 0,9231 |
| MLP (15-4-1, η=0,05) con pesos | 83,87% | 95,83% | 85,19% | 75,00% | 0,9020 |
| MLP (15-16-1, η=0,05) con pesos | 85,48% | 95,92% | 87,04% | 75,00% | 0,9126 |
| MLP (15-8-1, η=0,01, 400 ép.) con pesos | 87,10% | 96,00% | 88,89% | 75,00% | 0,9231 |
| Regresión Logística (balanceada) | 85,48% | 95,92% | 87,04% | 75,00% | 0,9126 |

La incorporación de *class weights* evita que la red prediga únicamente la clase mayoritaria, elevando la especificidad del 12,50% al 75,00%.

### Matriz de confusión (MLP 15-8-1 con pesos)

|  | Predicción: Sano (0) | Predicción: Cáncer (1) |
| :--- | :---: | :---: |
| Real: Sano (0) [n = 8] | 6 (VN) | 2 (FP) |
| Real: Cáncer (1) [n = 54] | 6 (FN) | 48 (VP) |

## Estructura del Repositorio

```text
Proyecto-final-AA/
├── data/
│   └── dataset_limpio_pulmon.csv    # Dataset preprocesado (codificación 0/1)
├── notebooks/                       # Cuadernos con EDA, entrenamiento y evaluación
├── src/                             # Código fuente del MLP en NumPy
├── figures/                         # Figuras del EDA y resultados
├── Entrega_3.pdf                    # Memoria del proyecto
└── README.md
