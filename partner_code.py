import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import subprocess
import tensorflow as tf
from scipy import signal
from scipy.fft import fft

# Enable GPU usage for faster training - OPTIMIZED
os.environ['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Suppress TensorFlow warnings but keep errors
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Allow GPU memory growth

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

def compute_sdr(reference, estimated):
    """Signal-to-Distortion Ratio"""
    noise = reference - estimated
    return 10 * np.log10(np.sum(reference * 2) / (np.sum(noise * 2) + 1e-10))

def compute_sir(signal_energy, interference_energy):
    """Signal-to-Interference Ratio"""
    return 10 * np.log10(signal_energy / (interference_energy + 1e-10))

def compute_sar(estimated, artifacts):
    """Signal-to-Artifacts Ratio"""
    return 10 * np.log10(np.sum(estimated * 2) / (np.sum(artifacts * 2) + 1e-10))

def compute_peass(reference_path, estimated_path, mixture_path, output_folder):
    """Compute PEASS metrics using Python implementation instead of Octave."""
    
    # Load the audio files
    reference, sr = librosa.load(reference_path, sr=None)
    estimated, _ = librosa.load(estimated_path, sr=sr)
    mixture, _ = librosa.load(mixture_path, sr=sr)
    
    # Ensure all signals have the same length
    min_len = min(len(reference), len(estimated), len(mixture))
    reference = reference[:min_len]
    estimated = estimated[:min_len]
    mixture = mixture[:min_len]
    
    # Frame-based analysis parameters
    frame_size = 2048
    hop_size = 512
    n_frames = (len(reference) - frame_size) // hop_size + 1
    
    if n_frames <= 0:
        return {'OPS': 50.0, 'TPS': 50.0, 'IPS': 50.0, 'APS': 50.0}
    
    # Bark scale critical band edges (simplified)
    bark_edges = [0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 
                  1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 
                  9500, 12000, 15500, sr//2]
    
    # Create Bark scale filterbank
    fft_freqs = np.linspace(0, sr//2, frame_size//2 + 1)
    n_filters = min(24, len(bark_edges) - 1)
    filterbank = np.zeros((n_filters, frame_size//2 + 1))
    
    for i in range(n_filters):
        if i < len(bark_edges) - 1:
            low = bark_edges[i]
            high = bark_edges[i + 1]
            low_bin = np.argmin(np.abs(fft_freqs - low))
            high_bin = np.argmin(np.abs(fft_freqs - high))
            if high_bin > low_bin:
                filterbank[i, low_bin:high_bin] = 1.0
    
    # Initialize metric accumulators
    ops_scores = []
    tps_scores = []
    ips_scores = []
    aps_scores = []
    
    # Process each frame
    for i in range(n_frames):
        start = i * hop_size
        end = start + frame_size
        
        ref_frame = reference[start:end]
        est_frame = estimated[start:end]
        mix_frame = mixture[start:end]
        
        # Apply window
        window = signal.windows.hann(frame_size)
        ref_frame *= window
        est_frame *= window
        mix_frame *= window
        
        # Compute FFT magnitudes
        ref_fft = np.abs(fft(ref_frame, n=frame_size))[:frame_size//2 + 1]
        est_fft = np.abs(fft(est_frame, n=frame_size))[:frame_size//2 + 1]
        mix_fft = np.abs(fft(mix_frame, n=frame_size))[:frame_size//2 + 1]
        
        # Apply Bark scale filterbank
        ref_bark = np.dot(filterbank, ref_fft)
        est_bark = np.dot(filterbank, est_fft)
        mix_bark = np.dot(filterbank, mix_fft)
        
        # Avoid division by zero
        ref_bark = np.maximum(ref_bark, 1e-10)
        est_bark = np.maximum(est_bark, 1e-10)
        mix_bark = np.maximum(mix_bark, 1e-10)
        
        # Target-related Perceptual Score (TPS)
        target_correlation = np.corrcoef(ref_bark, est_bark)[0, 1]
        if np.isnan(target_correlation):
            target_correlation = 0.0
        tps_frame = max(0, target_correlation) * 100
        
        # Interference-related Perceptual Score (IPS)
        interference = mix_bark - ref_bark
        interference = np.maximum(interference, 0)
        interference_in_estimate = np.minimum(est_bark, interference)
        ips_frame = max(0, 100 - np.mean(interference_in_estimate / ref_bark) * 100)
        
        # Artifacts-related Perceptual Score (APS)
        artifacts = np.abs(est_bark - ref_bark)
        aps_frame = max(0, 100 - np.mean(artifacts / ref_bark) * 100)
        
        # Overall Perceptual Score (OPS)
        ops_frame = 0.4 * tps_frame + 0.3 * ips_frame + 0.3 * aps_frame
        
        ops_scores.append(ops_frame)
        tps_scores.append(tps_frame)
        ips_scores.append(ips_frame)
        aps_scores.append(aps_frame)
    
    # Return average scores
    return {
        'OPS': np.mean(ops_scores),
        'TPS': np.mean(tps_scores),
        'IPS': np.mean(ips_scores),
        'APS': np.mean(aps_scores)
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
    musdb_dataset = musdb.DB(
        root=r"C:\Users\tuf\Documents\Coding\MUSDB18",
        is_wav=False,  # Dataset contains MP4 files, not WAV
        subsets='train'
    )

    print(f"Loaded {len(musdb_dataset.tracks)} tracks from dataset.")
    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found. Check dataset path and structure.")
        return

    # Initialize separator (spleeter 4 stems: vocals, drums, bass, other)
    # Use the pretrained model for now, or specify your retrained model path
    separator = Separator('spleeter:4stems')

    # Select one track to analyze
    track_index = 0  
    track = musdb_dataset.tracks[track_index]
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\separated_stems"

    stems = ['vocals', 'drums', 'bass', 'other']
    metrics = ['SDR', 'SIR', 'SAR', 'OPS', 'TPS', 'IPS', 'APS']
    results = {stem: {metric: [] for metric in metrics} for stem in stems}

    print(f"\nSeparating {track.name}...")
    separator.separate_to_file(track.path, output_folder)
    separated_path = os.path.join(output_folder, track_name)

    # Load estimated stems
    estimated_stems = {}
    for stem in stems:
        est_path = os.path.join(separated_path, f"{stem}.wav")
        estimated, _ = librosa.load(est_path, sr=track.rate, mono=True)
        estimated_stems[stem] = estimated

    # Evaluate each stem
    for stem in stems:
        print(f"\nProcessing {stem}...")

        reference = track.targets[stem].audio.mean(axis=1)
        estimated = estimated_stems[stem]

        min_len = min(len(reference), len(estimated))
        reference = reference[:min_len]
        estimated = estimated[:min_len]

        # Compute interference (sum of all other ground truth stems)
        interference = np.zeros_like(reference)
        for other_stem in stems:
            if other_stem != stem:
                other_ref = track.targets[other_stem].audio.mean(axis=1)[:min_len]
                interference += other_ref

        artifacts = estimated - reference

        sdr = compute_sdr(reference, estimated)
        sir = compute_sir(np.sum(reference * 2), np.sum(interference * 2))
        sar = compute_sar(estimated, artifacts)

        # Save reference, estimated, and mixture signals for PEASS
        reference_path = os.path.join(separated_path, f"{stem}_reference.wav")
        estimated_path = os.path.join(separated_path, f"{stem}_estimated.wav")
        mixture_path = os.path.join(separated_path, f"{stem}_mixture.wav")
        sf.write(reference_path, reference, samplerate=track.rate)
        sf.write(estimated_path, estimated, samplerate=track.rate)
        sf.write(mixture_path, track.audio.mean(axis=1), samplerate=track.rate)

        # Compute PEASS metrics
        peass_metrics = compute_peass(reference_path, estimated_path, mixture_path, separated_path)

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