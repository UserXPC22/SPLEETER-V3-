import tensorflow as tf
import sys
import os

def check_tensorflow_gpu():
    print("="*60)
    print("TENSORFLOW GPU DIAGNOSTIC REPORT")
    print("="*60)
    
    # Basic TensorFlow info
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Python version: {sys.version}")
    print(f"TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")
    # Note: is_built_with_cudnn() is not available in TensorFlow 2.9.3
    
    print("\n" + "="*40)
    print("AVAILABLE DEVICES")
    print("="*40)
    
    # List all physical devices
    physical_devices = tf.config.list_physical_devices()
    print(f"All physical devices: {physical_devices}")
    
    # Check specific device types
    gpu_devices = tf.config.list_physical_devices('GPU')
    cpu_devices = tf.config.list_physical_devices('CPU')
    
    print(f"\nGPU devices: {gpu_devices}")
    print(f"CPU devices: {cpu_devices}")
    
    if gpu_devices:
        print(f"\nNumber of GPUs available: {len(gpu_devices)}")
        for i, gpu in enumerate(gpu_devices):
            print(f"GPU {i}: {gpu}")
            
        # Check GPU memory growth
        print("\nGPU Memory Growth Settings:")
        for gpu in gpu_devices:
            try:
                memory_growth = tf.config.experimental.get_memory_growth(gpu)
                print(f"  {gpu.name}: Memory growth = {memory_growth}")
            except:
                print(f"  {gpu.name}: Could not get memory growth setting")
    else:
        print("\nNo GPU devices found!")
    
    print("\n" + "="*40)
    print("ENVIRONMENT VARIABLES")
    print("="*40)
    
    # Check relevant environment variables
    env_vars = [
        'CUDA_VISIBLE_DEVICES',
        'TF_CPP_MIN_LOG_LEVEL',
        'TF_ENABLE_ONEDNN_OPTS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS'
    ]
    
    for var in env_vars:
        value = os.environ.get(var, 'Not set')
        print(f"{var}: {value}")
    
    print("\n" + "="*40)
    print("GPU TEST")
    print("="*40)
    
    # Test if GPU is actually being used
    if gpu_devices:
        print("Testing GPU computation...")
        try:
            # Create a simple tensor and move it to GPU
            with tf.device('/GPU:0'):
                a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
                c = tf.matmul(a, b)
                print(f"Matrix multiplication result: {c}")
                print(f"Tensor device: {c.device}")
                print("✓ GPU computation successful!")
        except Exception as e:
            print(f"✗ GPU computation failed: {e}")
    else:
        print("No GPU available for testing.")
    
    print("\n" + "="*40)
    print("RECOMMENDATIONS")
    print("="*40)
    
    if not gpu_devices:
        print("1. Install CUDA and cuDNN compatible with your TensorFlow version")
        print("2. Install GPU version of TensorFlow: pip install tensorflow[gpu]")
        print("3. Check if your GPU is CUDA-compatible")
    else:
        print("1. GPU is available and should be working")
        print("2. Consider enabling memory growth to prevent GPU memory allocation issues")
        print("3. Monitor GPU usage with: nvidia-smi (if available)")

if __name__ == "__main__":
    check_tensorflow_gpu() 