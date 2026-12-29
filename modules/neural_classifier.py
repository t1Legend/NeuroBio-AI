
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def train_neural_classifier(data):

    feature_columns = [
        "Mean Voltage",
        "Maximum Voltage",
        "Minimum Voltage",
        "Standard Deviation"
    ]

    missing = [
        col for col in feature_columns + ["Spike Count"]
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(data) < 2:
        raise ValueError("At least two samples are required.")

    X = data[feature_columns].copy()
    y = (data["Spike Count"] > 0).astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain both spike and non-spike samples."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_scaled, y)

    return model, scaler, feature_columns
