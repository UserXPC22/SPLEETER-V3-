import os
import subprocess
import sys

def run_spleeter_with_gpu():
    # Set environment variables for GPU
    env = os.environ.copy()
    env['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
    env['PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin;' + env['PATH']
    
    # Remove any CUDA 12.9 paths from PATH
    path_dirs = env['PATH'].split(';')
    filtered_path = []
    for dir_path in path_dirs:
        if 'cuda' in dir_path.lower() and 'v12.9' not in dir_path:
            filtered_path.append(dir_path)
        elif 'cuda' not in dir_path.lower():
            filtered_path.append(dir_path)
    
    env['PATH'] = ';'.join(filtered_path)
    
    print("="*60)
    print("RUNNING SPLEETER WITH GPU ACCELERATION")
    print("="*60)
    print(f"CUDA_PATH: {env['CUDA_PATH']}")
    print(f"PATH contains CUDA 11.2: {'v11.2' in env['PATH']}")
    print(f"PATH contains CUDA 12.9: {'v12.9' in env['PATH']}")
    
    # Test TensorFlow GPU availability
    print("\nTesting TensorFlow GPU availability...")
    try:
        result = subprocess.run([
            sys.executable, '-c', 
            'import tensorflow as tf; gpus = tf.config.list_physical_devices("GPU"); print(f"GPUs: {gpus}")'
        ], env=env, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print(f"✓ TensorFlow GPU test: {result.stdout.strip()}")
        else:
            print(f"✗ TensorFlow GPU test failed: {result.stderr}")
    except Exception as e:
        print(f"✗ TensorFlow GPU test error: {e}")
    
    # Run Spleeter training
    print("\nStarting Spleeter training with GPU...")
    cmd = [
        'spleeter', 'train',
        '--data', 'combined_dataset',
        '--params_filename', r'C:\Users\tuf\Documents\Coding\spleeter\spleeter_custom_config.json',
        '--verbose'
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print("\n" + "="*60)
    
    try:
        # Run the command
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Monitor output
        for line in process.stdout:
            print(line.rstrip())
            if 'GPU' in line or 'gpu' in line:
                print("🎯 GPU-related output detected!")
            if 'step' in line.lower() and 'loss' in line.lower():
                print("📊 Training step detected!")
                
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        process.terminate()
    except Exception as e:
        print(f"Error running Spleeter: {e}")

if __name__ == "__main__":
    run_spleeter_with_gpu() 