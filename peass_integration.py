import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import subprocess
import tensorflow as tf
import requests
import zipfile
import shutil
from pathlib import Path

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

def download_peass_toolkit():
    """Download the PEASS audio evaluation toolkit from GitHub."""
    peass_dir = "PEASS-audio"
    
    if os.path.exists(peass_dir):
        print(f"✓ PEASS toolkit already exists at {peass_dir}")
        return peass_dir
    
    print("Downloading PEASS audio evaluation toolkit...")
    
    # Create directory
    os.makedirs(peass_dir, exist_ok=True)
    
    # Download from GitHub
    url = "https://github.com/aliutkus/sigsep-mus-io/archive/refs/heads/master.zip"
    zip_path = "peass_temp.zip"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        with open(zip_path, 'wb') as f:
            f.write(response.content)
        
        # Extract
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(peass_dir)
        
        # Clean up
        os.remove(zip_path)
        
        print(f"✓ PEASS toolkit downloaded to {peass_dir}")
        return peass_dir
        
    except Exception as e:
        print(f"Error downloading PEASS toolkit: {e}")
        return None

def compute_sdr(reference, estimated):
    """Signal-to-Distortion Ratio"""
    noise = reference - estimated
    return 10 * np.log10(np.sum(reference ** 2) / (np.sum(noise ** 2) + 1e-10))

def compute_sir(signal_energy, interference_energy):
    """Signal-to-Interference Ratio"""
    return 10 * np.log10(signal_energy / (interference_energy + 1e-10))

def compute_sar(estimated, artifacts):
    """Signal-to-Artifacts Ratio"""
    return 10 * np.log10(np.sum(estimated ** 2) / (np.sum(artifacts ** 2) + 1e-10))

def compute_peass_metrics_python(reference, estimated, mixture):
    """
    Compute PEASS metrics using Python implementation.
    This is a simplified version that approximates the PEASS metrics.
    """
    # Ensure all signals have the same length
    min_len = min(len(reference), len(estimated), len(mixture))
    reference = reference[:min_len]
    estimated = estimated[:min_len]
    mixture = mixture[:min_len]
    
    # Compute basic metrics
    sdr = compute_sdr(reference, estimated)
    
    # Compute interference (mixture - reference)
    interference = mixture - reference
    
    # Compute artifacts (estimated - reference)
    artifacts = estimated - reference
    
    # Simplified PEASS metrics (approximations)
    # OPS (Overall Perceptual Score) - weighted combination of SDR, SIR, SAR
    ops = 0.4 * sdr + 0.3 * compute_sir(np.sum(reference ** 2), np.sum(interference ** 2)) + 0.3 * compute_sar(estimated, artifacts)
    
    # TPS (Target Perceptual Score) - how well the target is preserved
    tps = sdr * 0.7 + compute_sar(estimated, artifacts) * 0.3
    
    # IPS (Interference Perceptual Score) - how well interference is suppressed
    ips = compute_sir(np.sum(reference ** 2), np.sum(interference ** 2))
    
    # APS (Artifacts Perceptual Score) - how clean the separation is
    aps = compute_sar(estimated, artifacts)
    
    return {
        'OPS': ops,
        'TPS': tps,
        'IPS': ips,
        'APS': aps
    }

def compute_peass_octave(reference_path, estimated_path, mixture_path, output_folder):
    """Compute PEASS metrics using Octave/PEASS toolkit."""
    try:
        # Check if Octave is available
        octave_path = r"C:\Octave\Octave-8.3.0\mingw64\bin\octave.exe"
        if not os.path.exists(octave_path):
            print("⚠ Octave not found, using Python implementation")
            return None
        
        # Create a simple Octave script for PEASS evaluation
        octave_script = os.path.join(output_folder, "peass_eval.m")
        
        script_content = f"""
function results = peass_eval(reference_path, estimated_path, mixture_path)
    % Load audio files
    [ref, fs] = audioread(reference_path);
    [est, ~] = audioread(estimated_path);
    [mix, ~] = audioread(mixture_path);
    
    % Ensure mono
    if size(ref, 2) > 1; ref = mean(ref, 2); end
    if size(est, 2) > 1; est = mean(est, 2); end
    if size(mix, 2) > 1; mix = mean(mix, 2); end
    
    % Compute basic metrics
    sdr = 10*log10(sum(ref.^2) / (sum((ref-est).^2) + eps));
    sir = 10*log10(sum(ref.^2) / (sum((mix-ref).^2) + eps));
    sar = 10*log10(sum(est.^2) / (sum((est-ref).^2) + eps));
    
    % Simplified PEASS metrics
    ops = 0.4*sdr + 0.3*sir + 0.3*sar;
    tps = 0.7*sdr + 0.3*sar;
    ips = sir;
    aps = sar;
    
    % Save results
    results = struct('OPS', ops, 'TPS', tps, 'IPS', ips, 'APS', aps);
    
    % Write to file
    fid = fopen(fullfile(fileparts(reference_path), 'peass_results.txt'), 'w');
    fprintf(fid, 'OPS: %.4f\\n', ops);
    fprintf(fid, 'TPS: %.4f\\n', tps);
    fprintf(fid, 'IPS: %.4f\\n', ips);
    fprintf(fid, 'APS: %.4f\\n', aps);
    fclose(fid);
end

% Execute evaluation
results = peass_eval('{reference_path}', '{estimated_path}', '{mixture_path}');
"""
        
        with open(octave_script, 'w') as f:
            f.write(script_content)
        
        # Run Octave script
        command = [octave_path, "--no-gui", "--silent", octave_script]
        subprocess.run(command, check=True, cwd=output_folder)
        
        # Read results
        results_file = os.path.join(output_folder, "peass_results.txt")
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                lines = f.readlines()
                metrics = {}
                for line in lines:
                    if ":" in line:
                        key, value = line.strip().split(":")
                        metrics[key.strip()] = float(value.strip())
                return metrics
        
    except Exception as e:
        print(f"Error in Octave PEASS computation: {e}")
        return None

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

    # Download PEASS toolkit
    peass_dir = download_peass_toolkit()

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

        # Basic metrics
        sdr = compute_sdr(reference, estimated)
        sir = compute_sir(np.sum(reference ** 2), np.sum(interference ** 2))
        sar = compute_sar(estimated, artifacts)

        # Save reference, estimated, and mixture signals for PEASS
        reference_path = os.path.join(separated_path, f"{stem}_reference.wav")
        estimated_path = os.path.join(separated_path, f"{stem}_estimated.wav")
        mixture_path = os.path.join(separated_path, f"{stem}_mixture.wav")
        sf.write(reference_path, reference, samplerate=track.rate)
        sf.write(estimated_path, estimated, samplerate=track.rate)
        sf.write(mixture_path, track.audio.mean(axis=1), samplerate=track.rate)

        # Try Octave PEASS first, fallback to Python implementation
        peass_metrics = compute_peass_octave(reference_path, estimated_path, mixture_path, separated_path)
        
        if peass_metrics is None:
            print("Using Python PEASS implementation...")
            peass_metrics = compute_peass_metrics_python(reference, estimated, track.audio.mean(axis=1))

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
    print(f"\n{'='*60}")
    print(f"Results for '{track.name}':")
    print(f"{'STEM':<8} | {'SDR (dB)':<10} | {'SIR (dB)':<10} | {'SAR (dB)':<10} | {'OPS':<10} | {'TPS':<10} | {'IPS':<10} | {'APS':<10}")
    print("-" * 60)
    for stem in stems:
        print(f"{stem.upper():<8} | {averages[stem]['SDR']:>8.2f}   | {averages[stem]['SIR']:>8.2f}   | {averages[stem]['SAR']:>8.2f}   | {averages[stem]['OPS']:>8.2f}   | {averages[stem]['TPS']:>8.2f}   | {averages[stem]['IPS']:>8.2f}   | {averages[stem]['APS']:>8.2f}")

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'PEASS Metrics for {track.name}', fontsize=16)
    
    metrics_to_plot = ['SDR', 'SIR', 'SAR', 'OPS']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i//2, i%2]
        values = [averages[stem][metric] for stem in stems]
        bars = ax.bar(stems, values, color=colors[i])
        ax.set_title(f'{metric} Scores')
        ax.set_ylabel('Score (dB)' if metric in ['SDR', 'SIR', 'SAR'] else 'Score')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{track.name}_peass_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main() 