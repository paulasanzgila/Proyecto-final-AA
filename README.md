# Predicción de Cáncer de Pulmón mediante Perceptrón Multicapa (MLP)

Proyecto Final de Aprendizaje Automático

Ana Yiwen Cornejo y Paula Sanz

## Resumen

El cáncer de pulmón es una de las enfermedades oncológicas con mayor tasa de mortalidad, por lo que contar con herramientas que ayuden a detectar casos de riesgo de forma temprana resulta de gran utilidad. En este trabajo se desarrolla un modelo de clasificación binaria basado en un Perceptrón Multicapa (MLP) programado en Python utilizando la librería NumPy. A partir de un conjunto de datos de 309 pacientes con 15 variables clínicas y de hábitos de vida, se analiza el fuerte desbalanceo entre pacientes diagnosticados con cáncer y pacientes sanos, y se soluciona incorporando pesos por clase (class weights) en el algoritmo de retropropagación. Se evalúa una arquitectura de una capa oculta (15-8-1) con función de activación sigmoide, comparando su rendimiento con y sin ponderación de clases, frente a distintas configuraciones de hiperparámetros y un modelo de Regresión Logística. Los resultados muestran que el ajuste de pesos evita que la red prediga únicamente la clase mayoritaria y permite obtener un equilibrio razonable entre sensibilidad y especificidad. Finalmente, se analizan las limitaciones del tamaño muestral y se proponen mejoras futuras.

## Requisitos y Ejecución

**Entorno recomendado:** Python 3.10+

* `numpy >= 1.24`
* `pandas >= 2.0`
* `scikit-learn >= 1.3`
* `matplotlib >= 3.7`
* `seaborn >= 0.12`

**Instalación y ejecución rápida:**

```bash
git clone [https://github.com/paulasanzgila/Proyecto-final-AA.git](https://github.com/paulasanzgila/Proyecto-final-AA.git)
cd Proyecto-final-AA
pip install numpy pandas scikit-learn matplotlib seaborn
