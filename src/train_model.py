import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def normalize_landmarks(row):
    """
    Normaliza los landmarks relativo a la muñeca (landmark 0)
    y escala por la distancia máxima para ser invariante a posición y tamaño.
    """
    coords = np.array(row).reshape(21, 3)

    # Restar la muñeca (landmark 0) como origen
    origin = coords[0].copy()
    coords -= origin

    # Escalar por la distancia máxima para invarianza de escala
    scale = np.max(np.linalg.norm(coords, axis=1))
    if scale > 0:
        coords /= scale

    return coords.flatten()

DATA_PATH = os.path.join(BASE_DIR, "..", "data", "data.csv")
df = pd.read_csv(DATA_PATH, header=None)

X_raw = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X = np.array([normalize_landmarks(row) for row in X_raw])

print("Shape normalizado:", X.shape)
print("Clases:", pd.Series(y).value_counts().to_dict())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
])

param_grid = {
    "clf__n_estimators": [200, 300],
    "clf__max_depth": [None, 15, 20],
    "clf__min_samples_split": [2, 5],
    "clf__min_samples_leaf": [1, 2],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = GridSearchCV(pipeline, param_grid, cv=cv, scoring="accuracy", n_jobs=-1, verbose=1)
search.fit(X_train, y_train)

print("\nMejores parámetros:", search.best_params_)
print("CV Accuracy:", round(search.best_score_, 4))

best_model = search.best_estimator_
y_pred = best_model.predict(X_test)

print("\nTest Accuracy:", round((y_pred == y_test).mean(), 4))
print("\nReporte:\n", classification_report(y_test, y_pred))

MODEL_PATH = os.path.join(BASE_DIR, "..", "data", "model.pkl")
joblib.dump(best_model, MODEL_PATH)
print(f"Modelo guardado en {MODEL_PATH}")
