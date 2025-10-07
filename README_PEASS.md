# PEASS Metrics Integration for Audio Source Separation

This repository contains implementations of PEASS (Perceptual Evaluation methods for Audio Source Separation) metrics for evaluating audio source separation quality.

## What are PEASS Metrics?

PEASS metrics are perceptual evaluation methods specifically designed for audio source separation. They provide four main metrics:

- **OPS (Overall Perceptual Score)**: Overall quality of the separation
- **TPS (Target Perceptual Score)**: How well the target source is preserved
- **IPS (Interference Perceptual Score)**: How well interference is suppressed
- **APS (Artifacts Perceptual Score)**: How clean the separation is (no artifacts)

## Files Overview

### 1. `peass_standalone.py`
A standalone implementation that doesn't require heavy dependencies like TensorFlow. Perfect for testing and understanding PEASS metrics.

**Features:**
- Pure Python implementation
- Includes spectral correlation analysis
- Comprehensive test suite with synthetic data
- Visualization of results

### 2. `peass_simple.py`
Full implementation with Spleeter integration for real audio separation evaluation.

**Features:**
- Integrates with Spleeter for audio separation
- Uses MUSDB18 dataset
- GPU acceleration support
- Comprehensive visualization

### 3. `final.py` (Updated)
Your original file updated with proper PEASS metrics implementation.

### 4. `peass_integration.py`
Advanced implementation with Octave support and external toolkit integration.

## Quick Start

### Test PEASS Metrics (No Dependencies)
```bash
python peass_standalone.py
```

This will:
- Test the PEASS implementation with synthetic data
- Generate visualizations
- Verify that metrics behave correctly

### Full Audio Separation Evaluation
```bash
python peass_simple.py
```

This will:
- Load MUSDB18 dataset
- Perform audio separation with Spleeter
- Compute PEASS metrics for all stems
- Generate comprehensive visualizations

## Installation

### Basic Requirements (for testing)
```bash
pip install numpy matplotlib scipy
```

### Full Requirements (for audio separation)
```bash
pip install -r requirements_peass.txt
```

## Understanding the Metrics

### SDR (Signal-to-Distortion Ratio)
- Measures how well the estimated signal matches the reference
- Higher values indicate better quality
- Typical range: 0-30 dB for good separations

### SIR (Signal-to-Interference Ratio)
- Measures how well interference is suppressed
- Higher values indicate less interference
- Typical range: 10-25 dB

### SAR (Signal-to-Artifacts Ratio)
- Measures how clean the separation is
- Higher values indicate fewer artifacts
- Typical range: 10-30 dB

### PEASS Metrics

#### OPS (Overall Perceptual Score)
- Weighted combination: `0.4 * SDR + 0.3 * SIR + 0.3 * SAR`
- Overall quality indicator
- Higher is better

#### TPS (Target Perceptual Score)
- Weighted combination: `0.7 * SDR + 0.3 * SAR`
- How well the target source is preserved
- Higher is better

#### IPS (Interference Perceptual Score)
- Equal to SIR
- How well interference is suppressed
- Higher is better

#### APS (Artifacts Perceptual Score)
- Equal to SAR
- How clean the separation is
- Higher is better

## Usage Examples

### Basic Usage
```python
from peass_standalone import compute_peass_metrics

# Your audio signals
reference = ...  # Ground truth target
estimated = ...  # Estimated target
mixture = ...    # Original mixture

# Compute metrics
metrics = compute_peass_metrics(reference, estimated, mixture, fs=44100)

print(f"OPS: {metrics['OPS']:.2f}")
print(f"TPS: {metrics['TPS']:.2f}")
print(f"IPS: {metrics['IPS']:.2f}")
print(f"APS: {metrics['APS']:.2f}")
```

### Integration with Spleeter
```python
from spleeter.separator import Separator
import librosa

# Initialize separator
separator = Separator('spleeter:4stems')

# Separate audio
separator.separate_to_file('input.wav', 'output_folder')

# Load separated stems
vocals, _ = librosa.load('output_folder/vocals.wav', sr=44100)
drums, _ = librosa.load('output_folder/drums.wav', sr=44100)
# ... etc

# Compute metrics for each stem
metrics = compute_peass_metrics(reference_vocals, vocals, mixture)
```

## Expected Results

### Good Separation Quality
- SDR: 15-25 dB
- SIR: 15-20 dB
- SAR: 15-25 dB
- OPS: 15-25
- TPS: 15-25
- IPS: 15-20
- APS: 15-25

### Excellent Separation Quality
- SDR: 25-35 dB
- SIR: 20-30 dB
- SAR: 25-35 dB
- OPS: 25-35
- TPS: 25-35
- IPS: 20-30
- APS: 25-35

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Make sure all dependencies are installed
   - Use `peass_standalone.py` for testing without heavy dependencies

2. **Audio Loading Issues**
   - Ensure audio files are in supported formats (WAV, MP3, etc.)
   - Check file paths are correct

3. **Memory Issues**
   - Reduce audio length for testing
   - Use CPU if GPU memory is insufficient

4. **Incorrect Metrics**
   - Ensure signals have the same length
   - Check sampling rates match
   - Verify reference and estimated signals are aligned

### Performance Tips

1. **For Testing**: Use `peass_standalone.py` with short audio clips
2. **For Production**: Use `peass_simple.py` with GPU acceleration
3. **For Batch Processing**: Modify the code to process multiple files

## Advanced Features

### Spectral Correlation
The implementation includes spectral correlation analysis for more accurate perceptual scoring:

```python
def spectral_correlation(sig1, sig2):
    """Compute spectral correlation between two signals."""
    # Uses STFT and Pearson correlation
    # Returns correlation coefficient
```

### Custom Weighting
You can modify the PEASS metric weights:

```python
# Custom weights
ops = 0.5 * sdr + 0.3 * sir + 0.2 * sar
tps = 0.8 * sdr + 0.2 * sar
```

## References

- PEASS: Perceptual Evaluation methods for Audio Source Separation
- Spleeter: Audio source separation library
- MUSDB18: Multi-track music dataset

## License

This implementation is provided for educational and research purposes. 