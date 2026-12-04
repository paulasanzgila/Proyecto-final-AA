# Predicción de Cáncer de Pulmón mediante Perceptrón Multicapa (MLP)

Proyecto Final de la asignatura **Aprendizaje Automático** (Grado en Ingeniería Matemática, Universidad Francisco de Vitoria - Curso 2026-2027).

**Autoras:** Ana Yiwen Cornejo y Paula Sanz[cite: 1]

---

## Descripción del Proyecto

Modelo de clasificación binaria para la detección precoz de cáncer de pulmón a partir de datos clínicos y hábitos de vida. Para comprender el funcionamiento interno de las redes neuronales, se ha implementado un **Perceptrón Multicapa (MLP)** y el algoritmo de **retropropagación (*backpropagation*) desde cero utilizando únicamente NumPy**[cite: 3].

### Dataset y Preprocesamiento
El conjunto de datos cuenta con **309 pacientes** y **15 variables predictoras** (edad, género, tabaquismo, fatiga, tos, alergias, etc.)[cite: 3, 4]:
* **Limpieza y codificación:** Eliminación de espacios en los encabezados y mapeo de variables binarias `{1, 2}` a `{0, 1}` (`dataset_limpio_pulmon.csv`).
* **Tratamiento del desbalanceo:** El dataset contiene un 87,38% de casos positivos frente a un 12,62% de sanos, lo que se resuelve aplicando **pesos por clase (*class weights*)** inversamente proporcionales a su frecuencia durante el entrenamiento.
* **Estandarización sin fuga de datos:** Normalización ajustada exclusivamente sobre el conjunto de entrenamiento (`80%`) y aplicada al conjunto de prueba (`20%`)[cite: 4, 6, 8].

---

## Arquitectura y Resultados

Se empleó una arquitectura **15 - 8 - 1** (15 entradas, 1 capa oculta de 8 neuronas y 1 salida) con función de activación **sigmoide** y Error Cuadrático Medio (ECM)[cite: 7, 8].

### Comparativa en el conjunto de prueba ($N_{test} = 62$)

| Modelo / Configuración | Accuracy | Precision | Recall (+) | Especificidad (-) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MLP (15-8-1, $\eta=0.05$) **sin pesos** | 87,10% | 88,33% | 98,15% | 12,50% | 0,9298 |
| **MLP (15-8-1, $\eta=0.05$) con pesos** | **87,10%** | **96,00%** | **88,89%** | **75,00%** | **0,9231** |
| MLP (15-4-1, $\eta=0.05$) con pesos | 83,87% | 95,83% | 85,19% | 75,00% | 0,9020 |
| MLP (15-16-1, $\eta=0.05$) con pesos | 85,48% | 95,92% | 87,04% | 75,00% | 0,9126 |
| Regresión Logística (balanceada) | 85,48% | 95,92% | 87,04% | 75,00% | 0,9126 |[cite: 9]

La incorporación de *class weights* evita que la red prediga únicamente la clase mayoritaria, elevando la **especificidad del 12,50% al 75,00%**[cite: 3, 9].

---

## Estructura del Repositorio

```text
Proyecto-final-AA/
├── data/
│   └── dataset_limpio_pulmon.csv    # Dataset preprocesado (codificación 0/1)
├── notebooks/                       # Cuadernos con EDA, entrenamiento y evaluación
├── src/                             # Código fuente del MLP en NumPy
├── Entrega_3.pdf                    # Memoria del proyecto
└── README.md
```[cite: 3, 6]

---

## Requisitos y Ejecución

1. Clonar el repositorio:
   ```bash
   git clone [https://github.com/paulasanzgila/Proyecto-final-AA.git](https://github.com/paulasanzgila/Proyecto-final-AA.git)
   cd Proyecto-final-AA
