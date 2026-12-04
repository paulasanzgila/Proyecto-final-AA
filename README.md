# Predicción de Cáncer de Pulmón mediante Perceptrón Multicapa (MLP)

Proyecto Final de Aprendizaje Automático

Ana Yiwen Cornejo y Paula Sanz

## Resumen

El cáncer de pulmón es una de las enfermedades oncológicas con mayor tasa de mortalidad, por lo que contar con herramientas que ayuden a detectar casos de riesgo de forma temprana resulta de gran utilidad. En este trabajo se desarrolla un modelo de clasificación binaria basado en un Perceptrón Multicapa (MLP) programado en Python utilizando la librería NumPy. A partir de un conjunto de datos de 309 pacientes con 15 variables clínicas y de hábitos de vida, se analiza el fuerte desbalanceo entre pacientes diagnosticados con cáncer y pacientes sanos, y se soluciona incorporando pesos por clase (class weights) en el algoritmo de retropropagación. Se evalúa una arquitectura de una capa oculta (15-8-1) con función de activación sigmoide, comparando su rendimiento con y sin ponderación de clases, frente a distintas configuraciones de hiperparámetros y un modelo de Regresión Logística. Los resultados muestran que el ajuste de pesos evita que la red prediga únicamente la clase mayoritaria y permite obtener un equilibrio razonable entre sensibilidad y especificidad. Finalmente, se analizan las limitaciones del tamaño muestral y se proponen mejoras futuras.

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
