
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def cluster_neural_activity(data):

    required_columns = [
        "Mean Voltage",
        "Maximum Voltage",
        "Minimum Voltage",
        "Standard Deviation",
        "Spike Count"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = data[required_columns].copy()

    if X.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    data = data.copy()
    data["Cluster"] = model.fit_predict(X_scaled)

    return data, model, scaler
