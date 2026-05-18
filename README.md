# Hand Gesture ML

Reconocimiento de gestos de mano en tiempo real usando **MediaPipe**, **scikit-learn** y **FastAPI**. El sistema detecta los 21 landmarks de la mano, normaliza las coordenadas y clasifica el gesto con un modelo Random Forest.

## Demo

### Recolección y entrenamiento

<!-- Agrega aquí un GIF mostrando la recolección de datos y el entrenamiento del modelo -->
![Training demo](assets/training.gif)

### Predicción en tiempo real

<!-- Agrega aquí un GIF mostrando la predicción en tiempo real desde el navegador o la cámara -->
![Prediction demo](assets/prediction.gif)

## Gestos soportados

`cero` · `uno` · `dos` · `tres` · `cuatro` · `cinco`

## Arquitectura

```
hand-gesture-ml/
├── data/
│   ├── data.csv          # Dataset de landmarks recolectados
│   └── model.pkl         # Modelo entrenado
├── models/
│   └── hand_landmarker.task  # Modelo MediaPipe
├── src/
│   ├── collect_data.py   # Recolección de datos con cámara
│   ├── train_model.py    # Entrenamiento con GridSearchCV
│   ├── predict.py        # Predicción local con cámara
│   └── api.py            # API FastAPI + WebSocket
└── requirements.txt
```

## Pipeline

1. **Recolección** — `collect_data.py` captura frames con la cámara, extrae los 21 landmarks 3D de la mano con MediaPipe y los guarda en `data.csv` (600 muestras por gesto).
2. **Entrenamiento** — `train_model.py` normaliza los landmarks (invariante a posición y escala), entrena un `RandomForestClassifier` con `GridSearchCV` + `StratifiedKFold` y exporta el modelo a `model.pkl`.
3. **Predicción** — `api.py` expone un endpoint REST `/predict` y un WebSocket `/ws` que reciben frames en base64 desde el navegador y devuelven el gesto detectado.

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

### 1. Recolectar datos
```bash
python src/collect_data.py
```
Presiona `SPACE` para saltar un gesto, `ESC` para salir.

### 2. Entrenar el modelo
```bash
python src/train_model.py
```

### 3. Levantar la API
```bash
uvicorn src.api:app --reload
```
Abre `http://localhost:8000` para ver la demo en el navegador.

### 4. Predicción local (opcional)
```bash
python src/predict.py
```

## Stack

| Herramienta | Uso |
|---|---|
| MediaPipe | Detección de landmarks de mano |
| scikit-learn | Clasificación (Random Forest) |
| FastAPI | API REST + WebSocket |
| OpenCV | Captura y procesamiento de video |
| Pandas / NumPy | Manejo de datos |
