
import pandas as pd

from modules.neural_signal import simulate_action_potential
from modules.signal_features import extract_signal_features


def compare_neural_activity(stimulus_levels=None):

    if stimulus_levels is None:
        stimulus_levels = [5, 10, 15, 20]

    results = []

    for stimulus in stimulus_levels:

        time_ms, voltage_mv = simulate_action_potential(
            stimulus=float(stimulus),
            duration=40.0
        )

        features = extract_signal_features(
            time_ms,
            voltage_mv
        )

        results.append({
            "Stimulus": stimulus,
            "Mean Voltage": features["mean_voltage"],
            "Maximum Voltage": features["maximum_voltage"],
            "Minimum Voltage": features["minimum_voltage"],
            "Standard Deviation": features["standard_deviation"],
            "Spike Count": features["spike_count"]
        })

    return pd.DataFrame(results)
