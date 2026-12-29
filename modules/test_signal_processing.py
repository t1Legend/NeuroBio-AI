
import numpy as np

from modules.neural_signal import simulate_action_potential
from modules.signal_processing import (
    process_neural_signal,
    create_signal_processing_figure
)

# Generate the original neural signal
time_ms, voltage_mv = simulate_action_potential(
    stimulus=10.0,
    duration=40.0
)

# Add noise and filter the signal
noisy, filtered = process_neural_signal(
    time_ms,
    voltage_mv,
    noise_level=2.0,
    cutoff_hz=1000.0
)

# Calculate signal errors
noisy_error = np.mean((noisy - voltage_mv) ** 2)
filtered_error = np.mean((filtered - voltage_mv) ** 2)

print("=" * 45)
print("NEUROBIO AI - SIGNAL PROCESSING TEST")
print("=" * 45)

print(f"Original maximum: {np.max(voltage_mv):.2f} mV")
print(f"Noisy maximum: {np.max(noisy):.2f} mV")
print(f"Filtered maximum: {np.max(filtered):.2f} mV")

print(f"\nNoisy signal MSE: {noisy_error:.4f}")
print(f"Filtered signal MSE: {filtered_error:.4f}")

if filtered_error < noisy_error:
    print("\nRESULT: Filtering reduced the signal error.")
else:
    print("\nRESULT: Filtering did not reduce the signal error.")

fig = create_signal_processing_figure(
    time_ms,
    voltage_mv,
    noisy,
    filtered
)

fig.write_html("results/signal_processing_test.html")

print("\nChart saved in results/signal_processing_test.html")
print("TEST COMPLETED")
