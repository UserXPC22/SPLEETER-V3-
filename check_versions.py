import tensorflow as tf
import sys
import subprocess
import os

def check_versions():
    print("="*60)
    print("VERSION COMPATIBILITY CHECK")
    print("="*60)
    
    # TensorFlow version
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Python version: {sys.version}")
    
    # Check if TensorFlow was built with CUDA
    print(f"TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")
    
    # TensorFlow version compatibility matrix
    tf_version = tf.__version__
    major, minor, patch = map(int, tf_version.split('.'))
    
    print(f"\nTensorFlow {tf_version} Compatibility:")
    print("-" * 40)
    
    if major == 2:
        if minor == 9:
            print("✓ Compatible CUDA versions: 11.0, 11.2")
            print("✓ Compatible cuDNN versions: 8.1, 8.2, 8.3, 8.4")
            print("✓ Recommended: CUDA 11.2 + cuDNN 8.2")
        elif minor == 8:
            print("✓ Compatible CUDA versions: 11.0, 11.2")
            print("✓ Compatible cuDNN versions: 8.1, 8.2, 8.3")
        elif minor == 7:
            print("✓ Compatible CUDA versions: 10.1, 11.0")
            print("✓ Compatible cuDNN versions: 7.6, 8.0")
        elif minor == 6:
            print("✓ Compatible CUDA versions: 10.1, 11.0")
            print("✓ Compatible cuDNN versions: 7.6, 8.0")
        else:
            print("⚠ Check TensorFlow documentation for compatibility")
    else:
        print("⚠ TensorFlow 1.x - check documentation for compatibility")
    
    print("\n" + "="*40)
    print("SYSTEM CUDA CHECK")
    print("="*40)
    
    # Try to check if CUDA is installed
    try:
        result = subprocess.run(['nvcc', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ CUDA compiler found:")
            print(result.stdout.strip())
        else:
            print("✗ CUDA compiler not found")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("✗ CUDA compiler not found or not in PATH")
    
    # Try to check nvidia-smi
    try:
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("\n✓ NVIDIA GPU detected:")
            # Extract driver version
            lines = result.stdout.split('\n')
            for line in lines:
                if 'Driver Version' in line:
                    print(f"  {line.strip()}")
                    break
        else:
            print("\n✗ nvidia-smi not available")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("\n✗ nvidia-smi not found - no NVIDIA GPU or drivers")
    
    print("\n" + "="*40)
    print("INSTALLATION RECOMMENDATIONS")
    print("="*40)
    
    if major == 2 and minor == 9:
        print("For TensorFlow 2.9.3, install:")
        print("1. CUDA Toolkit 11.2")
        print("2. cuDNN 8.2")
        print("3. Add CUDA to system PATH")
        print("\nAlternative: Use conda for easier installation:")
        print("  conda install tensorflow-gpu=2.9.3")
    
    print("\n" + "="*40)
    print("ENVIRONMENT VARIABLES")
    print("="*40)
    
    # Check current environment variables
    cuda_path = os.environ.get('CUDA_PATH', 'Not set')
    cuda_home = os.environ.get('CUDA_HOME', 'Not set')
    cudnn_path = os.environ.get('CUDNN_PATH', 'Not set')
    
    print(f"CUDA_PATH: {cuda_path}")
    print(f"CUDA_HOME: {cuda_home}")
    print(f"CUDNN_PATH: {cudnn_path}")
    
    # Check PATH for CUDA
    path_dirs = os.environ.get('PATH', '').split(os.pathsep)
    cuda_in_path = any('cuda' in dir.lower() for dir in path_dirs)
    print(f"CUDA in PATH: {'Yes' if cuda_in_path else 'No'}")

if __name__ == "__main__":
    check_versions() 