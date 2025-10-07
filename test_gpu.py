import os
import tensorflow as tf

# Set environment variables to enable GPU
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("TensorFlow version:", tf.__version__)
print("Built with CUDA:", tf.test.is_built_with_cuda())

# List all physical devices
print("\nAll physical devices:")
print(tf.config.list_physical_devices())

# List GPU devices specifically
print("\nGPU devices:")
gpus = tf.config.list_physical_devices('GPU')
print(gpus)

if gpus:
    try:
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"\n✅ GPU memory growth enabled for {len(gpus)} GPU(s)")
        
        # Test GPU computation
        print("\nTesting GPU computation...")
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            c = tf.matmul(a, b)
            print("Matrix multiplication result:", c.numpy())
            print("✅ GPU computation successful!")
            
    except RuntimeError as e:
        print(f"❌ Error configuring GPU: {e}")
else:
    print("\n❌ No GPU devices found")
    print("\nPossible reasons:")
    print("1. CUDA drivers not properly installed")
    print("2. TensorFlow not compiled with CUDA support")
    print("3. CUDA version mismatch")
    print("4. GPU not compatible")
    
    # Check if CUDA is available
    try:
        import subprocess
        result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\nCUDA is installed: {result.stdout.split('release ')[1].split(',')[0]}")
        else:
            print("\nCUDA not found in PATH")
    except:
        print("\nCould not check CUDA installation") 