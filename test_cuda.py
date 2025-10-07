import os
import tensorflow as tf

# Set CUDA environment variables
os.environ['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
os.environ['PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin;' + os.environ['PATH']

print("="*50)
print("TESTING CUDA 11.2 WITH TENSORFLOW 2.10.0")
print("="*50)

print(f"TensorFlow version: {tf.__version__}")
print(f"CUDA_PATH: {os.environ.get('CUDA_PATH', 'Not set')}")

# Check if CUDA is available
print(f"TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")

# List devices
print("\nAvailable devices:")
print(tf.config.list_physical_devices())

# Check GPU devices specifically
gpu_devices = tf.config.list_physical_devices('GPU')
print(f"\nGPU devices: {gpu_devices}")

if gpu_devices:
    print("✓ GPU detected!")
    
    # Test GPU computation
    try:
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            c = tf.matmul(a, b)
            print(f"\nGPU computation result: {c}")
            print(f"Tensor device: {c.device}")
            print("✓ GPU computation successful!")
    except Exception as e:
        print(f"✗ GPU computation failed: {e}")
else:
    print("✗ No GPU devices found")
    
    # Check what CUDA libraries are missing
    print("\nChecking for missing CUDA libraries...")
    cuda_libs = [
        'cudart64_110.dll',
        'cublas64_11.dll', 
        'cublasLt64_11.dll',
        'cufft64_10.dll',
        'curand64_10.dll',
        'cusolver64_11.dll',
        'cusparse64_11.dll',
        'cudnn64_8.dll'
    ]
    
    cuda_bin_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin'
    for lib in cuda_libs:
        lib_path = os.path.join(cuda_bin_path, lib)
        if os.path.exists(lib_path):
            print(f"✓ {lib} found")
        else:
            print(f"✗ {lib} missing") 