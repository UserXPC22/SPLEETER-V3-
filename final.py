import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import subprocess
import tensorflow as tf

# Enable GPU usage for faster training - OPTIMIZED
# os.environ['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Suppress TensorFlow warnings but keep errors
# os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Allow GPU memory growth

# Configure TensorFlow for optimal GPU performance
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU acceleration enabled: {len(gpus)} GPU(s) available")
    except RuntimeError as e:
        print(f"GPU memory growth setting failed: {e}")
else:
    print("⚠ No GPU found, falling back to CPU")

# Disable TensorFlow warnings and info messages
tf.get_logger().setLevel('ERROR')

def _ensure_2d(signal: np.ndarray) -> np.ndarray:
    """Ensure shape (num_samples, num_channels)."""
    if signal.ndim == 1:
        return signal[:, np.newaxis]
    return signal

def compute_sdr(reference: np.ndarray, estimated: np.ndarray) -> float:
    """Signal-to-Distortion Ratio (stereo-safe)."""
    reference = _ensure_2d(reference)
    estimated = _ensure_2d(estimated)
    min_len = min(reference.shape[0], estimated.shape[0])
    reference = reference[:min_len]
    estimated = estimated[:min_len]
    noise = reference - estimated
    return 10 * np.log10(np.sum(reference ** 2) / (np.sum(noise ** 2) + 1e-10))

def compute_sir(signal_energy: float, interference_energy: float) -> float:
    """Signal-to-Interference Ratio."""
    return 10 * np.log10(signal_energy / (interference_energy + 1e-10))

def compute_sar(estimated: np.ndarray, artifacts: np.ndarray) -> float:
    """Signal-to-Artifacts Ratio (stereo-safe)."""
    estimated = _ensure_2d(estimated)
    artifacts = _ensure_2d(artifacts)
    min_len = min(estimated.shape[0], artifacts.shape[0])
    estimated = estimated[:min_len]
    artifacts = artifacts[:min_len]
    return 10 * np.log10(np.sum(estimated ** 2) / (np.sum(artifacts ** 2) + 1e-10))

def _downmix_to_mono(signal: np.ndarray) -> np.ndarray:
    signal = _ensure_2d(signal)
    return np.mean(signal, axis=1)

def _compute_lag_via_xcorr(reference: np.ndarray, estimated: np.ndarray, max_lag_seconds: float, sr: int) -> int:
    """Estimate lag (in samples) between reference and estimated using cross-correlation.
    Positive lag means estimated should be shifted forward (pad at start)."""
    ref_mono = _downmix_to_mono(reference)
    est_mono = _downmix_to_mono(estimated)
    min_len = min(ref_mono.shape[0], est_mono.shape[0])
    ref_mono = ref_mono[:min_len]
    est_mono = est_mono[:min_len]
    max_lag = int(max_lag_seconds * sr)
    corr = np.correlate(est_mono, ref_mono, mode='full')
    lags = np.arange(-min_len + 1, min_len)
    valid = (lags >= -max_lag) & (lags <= max_lag)
    corr = corr[valid]
    lags = lags[valid]
    best_idx = int(np.argmax(corr))
    return int(lags[best_idx])

def _shift_signal(signal: np.ndarray, lag_samples: int) -> np.ndarray:
    """Shift signal by lag samples. Positive lag shifts forward (pads at start)."""
    signal = _ensure_2d(signal)
    if lag_samples == 0:
        return signal
    if lag_samples > 0:
        pad = np.zeros((lag_samples, signal.shape[1]), dtype=signal.dtype)
        return np.vstack([pad, signal])
    # negative lag: drop -lag samples from start
    return signal[-lag_samples:]

def compute_peass_metrics(reference, estimated, mixture, fs=44100):
    """
    Compute simplified PEASS-like metrics. Stereo-safe.
    """
    reference = _ensure_2d(np.asarray(reference))
    estimated = _ensure_2d(np.asarray(estimated))
    mixture = _ensure_2d(np.asarray(mixture))

    # Align lengths
    min_len = min(reference.shape[0], estimated.shape[0], mixture.shape[0])
    reference = reference[:min_len]
    estimated = estimated[:min_len]
    mixture = mixture[:min_len]

    # Align channels (broadcast mono to stereo if needed)
    max_ch = max(reference.shape[1], estimated.shape[1], mixture.shape[1])
    def match_channels(x):
        if x.shape[1] == max_ch:
            return x
        if x.shape[1] == 1 and max_ch == 2:
            return np.repeat(x, 2, axis=1)
        return x
    reference = match_channels(reference)
    estimated = match_channels(estimated)
    mixture = match_channels(mixture)

    # Compute basic metrics
    sdr = compute_sdr(reference, estimated)

    # Compute interference (mixture - reference)
    interference = mixture - reference

    # Compute artifacts (estimated - reference)
    artifacts = estimated - reference

    # Compute SIR and SAR
    sir = compute_sir(float(np.sum(reference ** 2)), float(np.sum(interference ** 2)))
    sar = compute_sar(estimated, artifacts)

    # Weighted combination (as before)
    ops = 0.4 * sdr + 0.3 * sir + 0.3 * sar
    tps = 0.7 * sdr + 0.3 * sar
    ips = sir
    aps = sar

    return {
        'OPS': ops,
        'TPS': tps,
        'IPS': ips,
        'APS': aps
    }

def main():
    # Print TensorFlow configuration
    print("TensorFlow Configuration:")
    print(f"Version: {tf.__version__}")
    print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"Available devices: {tf.config.list_physical_devices()}")
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU acceleration: {len(gpus)} GPU(s) available")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
    else:
        print("⚠ No GPU devices found - using CPU")
    
    print("="*50)

    # Load MUSDB18 dataset
    # Configure dataset here
    musdb_dataset = musdb.DB(
        root=r".\MUSDB18",
        is_wav=False,
        subsets='train'  # or 'test'
    )
    dataset_is_wav = False  # set to True if you switch to .\MUSDB18HQ with is_wav=True

    print(f"Loaded {len(musdb_dataset.tracks)} tracks from dataset.")
    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found. Check dataset path and structure.")
        return

    # Initialize separator (spleeter 4 stems: vocals, drums, bass, other)
    # Use the pretrained model for now, or specify your retrained model path
    separator = Separator(r'.\model_dir\config.json')
    # or use forward slashes:
    # separator = Separator('./model_dir/config.json')

    # Select one track to analyze
    track_index = 0  
    track = musdb_dataset.tracks[track_index]
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\separated stems"

    stems = ['vocals', 'drums', 'bass', 'other']
    metrics = ['SDR', 'SIR', 'SAR', 'OPS', 'TPS', 'IPS', 'APS']
    results = {stem: {metric: [] for metric in metrics} for stem in stems}

    print(f"\nSeparating {track.name}...")
    separator.separate_to_file(track.path, output_folder)
    separated_path = os.path.join(output_folder, track_name)

    # Load estimated stems (keep stereo, no unnecessary resampling)
    estimated_stems = {}
    for stem in stems:
        est_path = os.path.join(separated_path, f"{stem}.wav")
        estimated, est_sr = sf.read(est_path, always_2d=True)
        if est_sr != track.rate:
            # Resample using librosa but keep channels
            y, _ = librosa.load(est_path, sr=track.rate, mono=False)
            estimated = y if y.ndim == 2 else np.vstack([y, y])
            estimated = estimated.T
        estimated_stems[stem] = estimated

    # Evaluate each stem
    for stem in stems:
        print(f"\nProcessing {stem}...")

        reference = track.targets[stem].audio  # stereo
        estimated = estimated_stems[stem]      # stereo

        min_len = min(reference.shape[0], estimated.shape[0])
        reference = reference[:min_len]
        estimated = estimated[:min_len]

        # Auto-align estimate to reference only for MP4 MUSDB18 (AAC delay). Skip for WAV HQ.
        if not dataset_is_wav:
            lag = _compute_lag_via_xcorr(reference, estimated, max_lag_seconds=0.15, sr=track.rate)
            if lag != 0:
                estimated = _shift_signal(estimated, lag)
                # Re-trim to common length after shift
                min_len = min(reference.shape[0], estimated.shape[0])
                reference = reference[:min_len]
                estimated = estimated[:min_len]

        # Compute interference (sum of all other ground truth stems)
        interference = np.zeros_like(reference)
        for other_stem in stems:
            if other_stem != stem:
                other_ref = track.targets[other_stem].audio[:min_len]
                if other_ref.ndim == 1:
                    other_ref = other_ref[:, np.newaxis]
                if other_ref.shape[1] != interference.shape[1]:
                    if other_ref.shape[1] == 1 and interference.shape[1] == 2:
                        other_ref = np.repeat(other_ref, 2, axis=1)
                interference += other_ref

        artifacts = estimated - reference

        sdr = compute_sdr(reference, estimated)
        sir = compute_sir(float(np.sum(reference ** 2)), float(np.sum(interference ** 2)))
        sar = compute_sar(estimated, artifacts)

        # Compute PEASS metrics
        peass_metrics = compute_peass_metrics(reference, estimated, track.audio.mean(axis=1), track.rate)

        # Store results
        results[stem]['SDR'].append(sdr)
        results[stem]['SIR'].append(sir)
        results[stem]['SAR'].append(sar)
        results[stem]['OPS'].append(peass_metrics['OPS'])
        results[stem]['TPS'].append(peass_metrics['TPS'])
        results[stem]['IPS'].append(peass_metrics['IPS'])
        results[stem]['APS'].append(peass_metrics['APS'])

    # Compute average for each stem
    averages = {
        stem: {m: np.mean(results[stem][m]) for m in metrics}
        for stem in stems
    }

    # Display metrics
    print(f"\n{'='*40}")
    print(f"Results for '{track.name}':")
    print(f"{'STEM':<8} | {'SDR (dB)':<10} | {'SIR (dB)':<10} | {'SAR (dB)':<10} | {'OPS':<10} | {'TPS':<10} | {'IPS':<10} | {'APS':<10}")
    for stem in stems:
        print(f"{stem.upper():<8} | {averages[stem]['SDR']:.2f}      | {averages[stem]['SIR']:.2f}      | {averages[stem]['SAR']:.2f}      | {averages[stem]['OPS']:.2f}      | {averages[stem]['TPS']:.2f}      | {averages[stem]['IPS']:.2f}      | {averages[stem]['APS']:.2f}")

if __name__ == "__main__":
    main()  