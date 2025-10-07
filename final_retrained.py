import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import subprocess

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
    """Compute PEASS metrics using the PEASS toolkit."""
    # Absolute path to PEASS-ng
    peass_script_path = r"C:\Users\tuf\Documents\Coding\PEASS-ng"
    output_file = os.path.join(output_folder, "peass_results.txt")

    # Execute the command 
    octave_path = r"C:\Octave\Octave-8.3.0\mingw64\bin\octave.exe"

    # Octave command with the correct path
    command = [
        octave_path, "--path", peass_script_path, "--eval",
        f"PEASS_eval('{reference_path}', '{estimated_path}', '{mixture_path}', '{output_file}')"
    ]

    print(f"Running Octave command: {' '.join(command)}")
    
    # Execute the command
    subprocess.run(command, check=True)

    # Parse the PEASS output
    with open(output_file, "r") as f:
        lines = f.readlines()
        metrics = {}
        for line in lines:
            if ":" in line:
                key, value = line.strip().split(":")
                metrics[key.strip()] = float(value.strip())
    return metrics

def main():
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

    # Choose which model to use
    use_retrained = True  # Set to False to use pretrained model
    
    if use_retrained:
        # Use your retrained model
        model_path = os.path.join(os.getcwd(), "model_dir", "config.json")
        if not os.path.exists(model_path):
            print(f"ERROR: Retrained model config not found at {model_path}")
            print("Falling back to pretrained model...")
            separator = Separator('spleeter:4stems')
        else:
            print(f"Using retrained model from: {model_path}")
            separator = Separator(model_path)
    else:
        # Use pretrained model
        print("Using pretrained spleeter:4stems model")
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