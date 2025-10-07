import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import tensorflow as tf
import time

# Force CPU usage for faster and more reliable training - OPTIMIZED
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable GPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Suppress all TensorFlow logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'  # Enable Intel oneDNN optimizations
os.environ['OMP_NUM_THREADS'] = '16'       # Set OpenMP threads to logical cores
os.environ['MKL_NUM_THREADS'] = '16'       # Set MKL threads to logical cores

# Configure TensorFlow for optimal CPU performance
tf.config.threading.set_inter_op_parallelism_threads(16)  # Use all logical cores
tf.config.threading.set_intra_op_parallelism_threads(16)  # Use all logical cores

# Disable TensorFlow warnings and info messages
tf.get_logger().setLevel('ERROR')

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

def main():
    start_time = time.time()
    
    # Print TensorFlow configuration
    print("TensorFlow Configuration:")
    print(f"Version: {tf.__version__}")
    print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"Available devices: {tf.config.list_physical_devices()}")
    print(f"Using CPU: {tf.config.list_physical_devices('CPU')}")
    print("="*50)

    # Load MUSDB18 dataset
    musdb_dataset = musdb.DB(
        root=r"C:\MUSDB18 - HQ",
        is_wav=True,
        subsets='train'
    )

    print(f"Loaded {len(musdb_dataset.tracks)} tracks from dataset.")
    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found. Check dataset path and structure.")
        return

    # Initialize separator (spleeter 4 stems: vocals, drums, bass, other)
    print("Initializing Spleeter separator...")
    separator = Separator('spleeter:4stems')

    # Select one track to analyze
    track_index = 0  
    track = musdb_dataset.tracks[track_index]
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\separated_stems"

    stems = ['vocals', 'drums', 'bass', 'other']
    metrics = ['SDR', 'SIR', 'SAR']
    results = {stem: {metric: [] for metric in metrics} for stem in stems}

    print(f"\nSeparating {track.name}...")
    separation_start = time.time()
    separator.separate_to_file(track.path, output_folder)
    separation_time = time.time() - separation_start
    print(f"Separation completed in {separation_time:.2f} seconds")
    
    separated_path = os.path.join(output_folder, track_name)

    # Load estimated stems
    print("Loading separated stems...")
    estimated_stems = {}
    for stem in stems:
        est_path = os.path.join(separated_path, f"{stem}.wav")
        estimated, _ = librosa.load(est_path, sr=track.rate, mono=True)
        estimated_stems[stem] = estimated

    # Evaluate each stem
    print("Computing metrics...")
    for stem in stems:
        print(f"Processing {stem}...")
        stem_start = time.time()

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
        sir = compute_sir(np.sum(reference ** 2), np.sum(interference ** 2))
        sar = compute_sar(estimated, artifacts)

        # Store results
        results[stem]['SDR'].append(sdr)
        results[stem]['SIR'].append(sir)
        results[stem]['SAR'].append(sar)

        stem_time = time.time() - stem_start
        print(f"  {stem} processed in {stem_time:.2f} seconds")

    # Compute average for each stem
    averages = {
        stem: {m: np.mean(results[stem][m]) for m in metrics}
        for stem in stems
    }

    total_time = time.time() - start_time

    # Display metrics
    print(f"\n{'='*60}")
    print(f"Results for '{track.name}':")
    print(f"{'STEM':<8} | {'SDR (dB)':<10} | {'SIR (dB)':<10} | {'SAR (dB)':<10}")
    print("-" * 60)
    for stem in stems:
        print(f"{stem.upper():<8} | {averages[stem]['SDR']:>9.2f} | {averages[stem]['SIR']:>9.2f} | {averages[stem]['SAR']:>9.2f}")
    
    print(f"\nPerformance Summary:")
    print(f"Separation time: {separation_time:.2f} seconds")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Average time per stem: {total_time/len(stems):.2f} seconds")

if __name__ == "__main__":
    main() 