import numpy as np
import matplotlib.pyplot as plt
from peass_simple import compute_peass_metrics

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