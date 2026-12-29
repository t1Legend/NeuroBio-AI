
import numpy as np
import plotly.graph_objects as go
from scipy.signal import butter, sosfiltfilt


def process_neural_signal(
    time_ms,
    voltage_mv,
    noise_level=2.0,
    cutoff_hz=1000.0
):
    """
    Add reproducible Gaussian noise and apply a Butterworth low-pass filter.

    Returns:
        noisy_voltage: voltage with added noise
        filtered_voltage: filtered voltage
    """

    time_ms = np.asarray(time_ms, dtype=float)
    voltage_mv = np.asarray(voltage_mv, dtype=float)

    if len(time_ms) != len(voltage_mv) or len(time_ms) < 20:
        raise ValueError("Time and voltage must have equal lengths (at least 20 samples).")

    dt_ms = np.mean(np.diff(time_ms))

    if dt_ms <= 0:
        raise ValueError("Time values must be increasing.")

    sampling_rate_hz = 1000.0 / dt_ms
    nyquist_hz = sampling_rate_hz / 2.0

    if not 0 < cutoff_hz < nyquist_hz:
        raise ValueError(
            f"Cutoff must be between 0 and {nyquist_hz:.1f} Hz."
        )

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative.")

    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, noise_level, len(voltage_mv))
    noisy_voltage = voltage_mv + noise

    sos = butter(
        4,
        cutoff_hz,
        btype="lowpass",
        fs=sampling_rate_hz,
        output="sos"
    )

    filtered_voltage = sosfiltfilt(sos, noisy_voltage)

    return noisy_voltage, filtered_voltage


def create_signal_processing_figure(
    time_ms,
    original_voltage,
    noisy_voltage,
    filtered_voltage
):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=time_ms,
        y=original_voltage,
        mode="lines",
        name="Original Signal",
        line=dict(color="#42f5b0", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=time_ms,
        y=noisy_voltage,
        mode="lines",
        name="Noisy Signal",
        line=dict(color="#ffb347", width=1),
        opacity=0.55
    ))

    fig.add_trace(go.Scatter(
        x=time_ms,
        y=filtered_voltage,
        mode="lines",
        name="Filtered Signal",
        line=dict(color="#42a5ff", width=2)
    ))

    fig.update_layout(
        title="Neural Signal Processing",
        xaxis_title="Time (ms)",
        yaxis_title="Membrane Voltage (mV)",
        template="plotly_dark",
        height=500,
        legend=dict(orientation="h", y=1.12)
    )

    return fig
