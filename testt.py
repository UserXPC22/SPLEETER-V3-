import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt

# =============================================
# Load MUSDB18 Dataset & Model Predictions
# =============================================
def load_dataset():
    # Initialize MUSDB18 dataset (ensure path is correct)
    mus_train = musdb.DB(root="path/to/MUSDB18", subsets="train", split=None)
    return mus_train

# =============================================
# Compute Metrics (SDR/SIR/SAR) for All Tracks
# =============================================
def compute_metrics(dataset):
    sdr_scores, sir_scores, sar_scores = [], [], []

    for track in dataset:
        # Load ground truth stems (vocals, drums, etc.)
        true_vocals, _ = librosa.load(track.targets['vocals'].path, sr=22050)
        true_drums, _ = librosa.load(track.targets['drums'].path, sr=22050)
        
        # Load your model's separated stems (replace with your U-Net output paths)
        pred_vocals, _ = librosa.load("path/to/your_model_output/vocals.wav", sr=22050)
        pred_drums, _ = librosa.load("path/to/your_model_output/drums.wav", sr=22050)

        # Compute metrics (using functions from Chapter 4)
        sdr_vocals = compute_sdr(true_vocals, pred_vocals)
        sir_vocals = compute_sir(true_vocals, pred_vocals)
        sar_vocals = compute_sar(true_vocals, pred_vocals)

        sdr_scores.append(sdr_vocals)
        sir_scores.append(sir_vocals)
        sar_scores.append(sar_vocals)

    return sdr_scores, sir_scores, sar_scores

# =============================================
# Plot Results (Boxplot for SDR/SIR/SAR)
# =============================================
def plot_metrics(sdr, sir, sar):
    plt.figure(figsize=(10, 6))
    plt.boxplot([sdr, sir, sar], labels=['SDR', 'SIR', 'SAR'])
    plt.title('Performance Metrics (U-Net vs Spleeter)')
    plt.ylabel('dB')
    plt.grid(True)
    plt.savefig('metrics_comparison.png')
    plt.show()

# =============================================
# Main Execution
# =============================================
if __name__ == "__main__":
    # Load dataset
    dataset = load_dataset()
    
    # Compute metrics
    sdr, sir, sar = compute_metrics(dataset)
    
    # Plot results
    plot_metrics(sdr, sir, sar)