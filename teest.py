import numpy as np
import matplotlib.pyplot as plt

def compute_sdr(original, estimated):
    # Ensure inputs are numpy arrays and 1D
    original = np.asarray(original).flatten()
    estimated = np.asarray(estimated).flatten()

    # Match lengths
    min_len = min(len(original), len(estimated))
    original = original[:min_len]
    estimated = estimated[:min_len]

    # Step 1: Compute signal energy
    signal_energy = np.sum(original ** 2)

    # Step 2: Compute error energy
    error_energy = np.sum((estimated - original) ** 2)

    # Step 3: Compute SDR
    if error_energy == 0:
        return float('inf')  # Perfect match
    sdr = 10 * np.log10(signal_energy / error_energy)
    return sdr

# === Example usage ===
original_signal = np.array([1, 2, 3, 4, 5])
estimated_signal = np.array([1.2, 2.1, 2.9, 3.8, 5.1])

sdr_value = compute_sdr(original_signal, estimated_signal)
print(f"SDR: {sdr_value:.2f} dB")

# === Plotting the signals ===
plt.plot(original_signal, label='Original Signal', marker='o')
plt.plot(estimated_signal, label='Estimated Signal', marker='x')
plt.title("Original vs Estimated Signal")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.show()
