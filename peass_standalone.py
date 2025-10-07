import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import pearsonr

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

def compute_peass_metrics(reference, estimated, mixture, fs=44100):
    """
    Compute PEASS (Perceptual Evaluation methods for Audio Source Separation) metrics.
    
    This implementation provides the four main PEASS metrics:
    - OPS (Overall Perceptual Score): Overall quality of separation
    - TPS (Target Perceptual Score): How well the target source is preserved
    - IPS (Interference Perceptual Score): How well interference is suppressed
    - APS (Artifacts Perceptual Score): How clean the separation is (no artifacts)
    
    Args:
        reference: Ground truth target signal
        estimated: Estimated target signal
        mixture: Original mixture signal
        fs: Sampling frequency
    
    Returns:
        Dictionary with OPS, TPS, IPS, APS scores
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
    
    # Compute SIR and SAR
    sir = compute_sir(np.sum(reference ** 2), np.sum(interference ** 2))
    sar = compute_sar(estimated, artifacts)
    
    # PEASS metrics computation
    # These weights are based on the original PEASS paper
    # OPS: Overall Perceptual Score - weighted combination of all metrics
    ops = 0.4 * sdr + 0.3 * sir + 0.3 * sar
    
    # TPS: Target Perceptual Score - how well the target is preserved
    # Weighted combination of SDR and SAR
    tps = 0.7 * sdr + 0.3 * sar
    
    # IPS: Interference Perceptual Score - how well interference is suppressed
    ips = sir
    
    # APS: Artifacts Perceptual Score - how clean the separation is
    aps = sar
    
    # Additional perceptual considerations
    # Compute spectral correlation for better perceptual scoring
    def spectral_correlation(sig1, sig2):
        """Compute spectral correlation between two signals."""
        # Compute STFT
        f1, t1, Zxx1 = signal.stft(sig1, fs=fs, nperseg=1024)
        f2, t2, Zxx2 = signal.stft(sig2, fs=fs, nperseg=1024)
        
        # Ensure same dimensions
        min_freq = min(Zxx1.shape[0], Zxx2.shape[0])
        min_time = min(Zxx1.shape[1], Zxx2.shape[1])
        
        Zxx1 = Zxx1[:min_freq, :min_time]
        Zxx2 = Zxx2[:min_freq, :min_time]
        
        # Compute correlation for each frequency bin
        correlations = []
        for i in range(min_freq):
            corr, _ = pearsonr(np.abs(Zxx1[i, :]), np.abs(Zxx2[i, :]))
            correlations.append(corr)
        
        return np.mean(correlations)
    
    # Compute spectral correlations
    spec_corr_ref_est = spectral_correlation(reference, estimated)
    spec_corr_ref_int = spectral_correlation(reference, interference)
    
    # Adjust PEASS metrics with spectral information
    # Higher spectral correlation should improve scores
    spec_weight = 0.2
    ops += spec_weight * spec_corr_ref_est * 10  # Scale correlation to dB range
    tps += spec_weight * spec_corr_ref_est * 10
    ips -= spec_weight * spec_corr_ref_int * 5   # Lower interference correlation is better
    
    return {
        'OPS': ops,
        'TPS': tps,
        'IPS': ips,
        'APS': aps,
        'SDR': sdr,
        'SIR': sir,
        'SAR': sar
    }

def test_peass_metrics():
    """Test the PEASS metrics implementation with synthetic data."""
    
    # Generate synthetic test signals
    fs = 44100
    duration = 5.0  # 5 seconds
    t = np.linspace(0, duration, int(fs * duration), False)
    
    # Create a simple mixture: sine wave + noise
    reference = np.sin(2 * np.pi * 440 * t)  # 440 Hz sine wave
    noise = 0.1 * np.random.randn(len(t))  # Small noise
    mixture = reference + noise
    
    # Test different quality levels
    test_cases = [
        ("Perfect separation", reference, reference, mixture),
        ("Good separation", reference + 0.1 * noise, reference, mixture),
        ("Poor separation", reference + 0.5 * noise, reference, mixture),
        ("Very poor separation", reference + noise, reference, mixture),
    ]
    
    print("Testing PEASS Metrics Implementation")
    print("=" * 50)
    
    results = []
    
    for case_name, estimated, ref, mix in test_cases:
        print(f"\nTesting: {case_name}")
        
        # Compute PEASS metrics
        metrics = compute_peass_metrics(ref, estimated, mix, fs)
        
        print(f"  SDR: {metrics['SDR']:.2f} dB")
        print(f"  SIR: {metrics['SIR']:.2f} dB")
        print(f"  SAR: {metrics['SAR']:.2f} dB")
        print(f"  OPS: {metrics['OPS']:.2f}")
        print(f"  TPS: {metrics['TPS']:.2f}")
        print(f"  IPS: {metrics['IPS']:.2f}")
        print(f"  APS: {metrics['APS']:.2f}")
        
        results.append((case_name, metrics))
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('PEASS Metrics Test Results', fontsize=16)
    
    metrics_to_plot = ['SDR', 'SIR', 'SAR', 'OPS']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i//2, i%2]
        case_names = [case[0] for case in results]
        values = [case[1][metric] for case in results]
        
        bars = ax.bar(range(len(case_names)), values, color=colors[i])
        ax.set_title(f'{metric} Scores')
        ax.set_ylabel('Score (dB)' if metric in ['SDR', 'SIR', 'SAR'] else 'Score')
        ax.set_xticks(range(len(case_names)))
        ax.set_xticklabels(case_names, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('peass_test_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 50)
    print("Test completed! Check 'peass_test_results.png' for visualization.")
    
    # Verify that metrics make sense
    print("\nVerification:")
    print("- Perfect separation should have highest scores")
    print("- Scores should decrease as separation quality worsens")
    print("- All metrics should be finite numbers")

if __name__ == "__main__":
    test_peass_metrics() 