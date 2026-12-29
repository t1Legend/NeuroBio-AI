
import numpy as np
from scipy.signal import find_peaks


def extract_signal_features(
    time_ms,
    voltage_mv,
    spike_threshold=0.0,
    min_spike_distance_ms=2.0
):
    """
    Extract statistical and action-potential features
    from a neural voltage signal.
    """

    time_ms = np.asarray(time_ms, dtype=float)
    voltage_mv = np.asarray(voltage_mv, dtype=float)

    if len(time_ms) != len(voltage_mv):
        raise ValueError("Time and voltage must have equal lengths.")

    if len(time_ms) < 3:
        raise ValueError("Signal must contain at least 3 samples.")

    if not np.all(np.diff(time_ms) > 0):
        raise ValueError("Time values must be strictly increasing.")

    if min_spike_distance_ms <= 0:
        raise ValueError("Minimum spike distance must be positive.")

    # Sampling interval
    dt_ms = np.mean(np.diff(time_ms))

    # Minimum distance between detected peaks
    min_distance_samples = max(
        1,
        int(np.ceil(min_spike_distance_ms / dt_ms))
    )

    # Detect action potential peaks
    peaks, properties = find_peaks(
        voltage_mv,
        height=spike_threshold,
        prominence=20.0,
        distance=min_distance_samples
    )

    # Statistical features
    features = {
        "mean_voltage": float(np.mean(voltage_mv)),
        "maximum_voltage": float(np.max(voltage_mv)),
        "minimum_voltage": float(np.min(voltage_mv)),
        "standard_deviation": float(np.std(voltage_mv)),
        "amplitude_range": float(
            np.max(voltage_mv) - np.min(voltage_mv)
        ),
        "spike_count": int(len(peaks)),
        "peak_time_ms": float(time_ms[np.argmax(voltage_mv)]),
        "spike_peak_times_ms": time_ms[peaks].tolist()
    }

    return features
