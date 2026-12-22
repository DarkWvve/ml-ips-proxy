import os

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.model_selection import GridSearchCV

from features import extract_features
from features import FEATURE_NAMES


DATA_PATH = os.path.join("..", "data", "csic_database.csv")
MODEL_PATH = os.path.join("..", "proxy", "model.onnx")

N_FEATURES = len(extract_features("", ""))

def load_data(path):
    df = pd.read_csv(path)

    if df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: "label_str"})


    df.columns = [c.strip().lower() for c in df.columns]

    if "url" not in df.columns:
        raise ValueError(f"url not found. have {list(df.columns)}")
    if "label_str" not in df.columns:
        raise ValueError(f"label_str not found. have {list(df.columns)}")

    x, y = [], []

    for row in df.itertuples():
        raw_url = str(getattr(row, "url", "") or "")
        url = raw_url.split(" HTTP/")[0].strip()

        body = str(getattr(row, "content","") or "")

        class_val = str(getattr(row, "label_str","") or "").strip().lower()

        label = 0 if class_val == "normal" else 1

        x.append(extract_features(url, body))
        y.append(label)

    return np.array(x,dtype=np.float32), np.array(y,dtype=np.int64)

def main():
    X, y = load_data(DATA_PATH)
    print(f"X: {X.shape}, y: {y.shape}, N_FEATURES: {N_FEATURES}")
    print(f"Classes: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = (
        train_test_split(X, y, test_size=0.2, random_state=42, stratify=y))
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    print("\n----------TRAINING----------")

    param_grid = {
        "max_depth": [10,20,25],
        "n_estimators": [100,200,300],
        "min_samples_leaf": [1, 3, 5],
    }

    gs = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
        param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=1,
    )

    gs.fit(X_train, y_train)
    print(gs.best_params_, gs.best_score_)

    best = gs.best_estimator_
    y_pred = best.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nReport by class:")
    print(classification_report(y_test, y_pred, digits=4))

    importances = best.feature_importances_
    order = np.argsort(importances)[::-1]
    print("\nTop 10 important signs:")
    for i in order[:10]:
        print(f"  {FEATURE_NAMES[i]:20s} {importances[i]:.4f}")

    print("\n--------export ONNX---------")
    onnx_model = convert_sklearn(best,
                                 initial_types=[("float_input", FloatTensorType([None, N_FEATURES]))],
                                 options={id(best) : {"zipmap" : False}})

    with open(MODEL_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print(f"Model saved: {MODEL_PATH}")
    print(f"Size: {os.path.getsize(MODEL_PATH)} byte")

if __name__ == '__main__':
    main()