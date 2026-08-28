# Determinación de edad a partir de fotografías — Computer Vision con ResNet50

## 📌  Descripción del proyecto

Good Seed, una cadena de supermercados, busca aplicar visión artificial en sus cajas de autoservicio para:

- **Verificar que no se venda alcohol a menores de edad**, sin depender de que un cajero revise una identificación.
- **Ofrecer publicidad y análisis de compras segmentados por grupo etario**.

Este proyecto construye un modelo de **regresión de edad** que estima, a partir de una fotografía de rostro, la edad aproximada de una persona. El pipeline se basa en **transfer learning con ResNet50** (preentrenada en ImageNet) sobre un conjunto de ~7,600 fotografías etiquetadas con la edad real de cada persona.

## 🎯 Objetivos

**General**
- Construir un modelo que determine la edad aproximada de una persona a partir de una fotografía.

**Específicos**
- Analizar el conjunto de fotografías faciales para identificar posibles sesgos o desbalances que puedan afectar el entrenamiento.
- Preparar los datos para el entrenamiento mediante generadores de imágenes, normalización de píxeles y partición en entrenamiento/validación.
- Entrenar una red neuronal convolucional basada en ResNet50 y evaluar su desempeño con el Error Absoluto Medio (EAM / MAE).

## 🗂️ Conjunto de datos

- `/datasets/faces/labels.csv` — nombre de archivo (`file_name`) y edad real (`real_age`) de cada foto.
- `/datasets/faces/final_files/` — carpeta con ~7,600 fotografías de rostros.

> El dataset pertenece a la plataforma de entrenamiento del bootcamp y no se incluye en este repositorio.

## � Estructura del notebook

1. **Inicialización** — importación de librerías.
2. **Cargar datos** — lectura de `labels.csv`.
3. **EDA (Análisis Exploratorio de Datos)**
   - Tamaño del conjunto de datos.
   - Estadísticas descriptivas y distribución de la edad (histograma, boxplot).
   - Detección de outliers por rango intercuartílico (IQR).
   - Muestra visual de 15 fotografías con su edad correspondiente.
4. **Conclusiones del EDA** — hallazgos sobre el sesgo hacia edades jóvenes-adultas, escasez de muestras en edades avanzadas y variabilidad visual del dataset.
5. **Modelado** — definición de las funciones necesarias para entrenar en la plataforma GPU:
   - `load_train(path)` / `load_test(path)`: generadores de imágenes con `ImageDataGenerator` (`validation_split=0.25`, `target_size=(224, 224)`).
   - `create_model(input_shape)`: ResNet50 (`include_top=False`) + `GlobalAveragePooling2D` + capa densa de salida (1 neurona, activación `relu`), compilado con `loss='mse'` y `metrics=['mae']`.
   - `train_model(...)`: entrenamiento con `model.fit()`, calculando automáticamente `steps_per_epoch` y `validation_steps`.
6. **Preparación del script para la plataforma GPU** — generación automática de `run_model_on_gpu.py` mediante `inspect.getsource`.
7. **Conclusiones finales** — evaluación del diseño de la solución frente a los hallazgos del EDA y consideraciones para una futura ejecución.

## � Tecnologías utilizadas

- Python
- Pandas / NumPy
- Matplotlib / Seaborn
- TensorFlow / Keras (`ResNet50`, `ImageDataGenerator`)

## 🚀 Estado del proyecto

El **análisis exploratorio de datos** y el **script de entrenamiento** están completos y documentados. La **ejecución del entrenamiento en la plataforma GPU es una etapa opcional** de esta entrega, por lo que el notebook no incluye valores numéricos de EAM (MAE) obtenidos en validación.

## ✍️ Autor

Juan Buri Loarte — Jr. Geology and Mining Engineer con especialización en Data Science.
