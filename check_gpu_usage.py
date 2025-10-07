import subprocess
import time
import os
import tensorflow as tf

def check_gpu_usage():
    print("="*60)
    print("GPU USAGE MONITORING")
    print("="*60)
    
    # Check TensorFlow GPU availability
    print("TensorFlow GPU Status:")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ {len(gpus)} GPU(s) available to TensorFlow")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
    else:
        print("✗ No GPUs available to TensorFlow")
    
    print("\n" + "="*40)
    print("NVIDIA GPU STATUS")
    print("="*40)
    
    # Check nvidia-smi
    try:
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ NVIDIA GPU detected:")
            lines = result.stdout.split('\n')
            for line in lines:
                if 'Driver Version' in line or 'CUDA Version' in line:
                    print(f"  {line.strip()}")
                if 'Processes' in line:
                    print(f"  {line.strip()}")
                    # Look for TensorFlow processes
                    for i, process_line in enumerate(lines):
                        if 'python' in process_line.lower() or 'tensorflow' in process_line.lower():
                            print(f"    {process_line.strip()}")
        else:
            print("✗ nvidia-smi failed")
    except Exception as e:
        print(f"✗ nvidia-smi error: {e}")
    
    print("\n" + "="*40)
    print("SPLEETER GPU CONFIGURATION")
    print("="*40)
    
    # Check Spleeter environment
    spleeter_env = os.environ.copy()
    spleeter_env['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
    
    print(f"CUDA_PATH: {spleeter_env.get('CUDA_PATH', 'Not set')}")
    print(f"CUDA_VISIBLE_DEVICES: {spleeter_env.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
    
    # Test if Spleeter can see GPU
    try:
        result = subprocess.run([
            'python', '-c', 
            'import tensorflow as tf; print(f"TF GPUs: {tf.config.list_physical_devices(\"GPU\")}")'
        ], env=spleeter_env, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"✓ Spleeter TensorFlow GPU test: {result.stdout.strip()}")
        else:
            print(f"✗ Spleeter TensorFlow GPU test failed: {result.stderr}")
    except Exception as e:
        print(f"✗ Spleeter GPU test error: {e}")

def monitor_gpu_during_training():
    print("\n" + "="*60)
    print("MONITORING GPU DURING TRAINING")
    print("="*60)
    print("Run this command in another terminal to monitor GPU usage:")
    print("nvidia-smi -l 1")
    print("\nOr use this Python script to monitor:")
    print("python -c \"import time; import subprocess;")
    print("while True:")
    print("    try:")
    print("        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True)")
    print("        if result.returncode == 0:")
    print("            gpu_util, mem_used, mem_total = result.stdout.strip().split(',')")
    print("            print(f'GPU: {gpu_util}%, Memory: {mem_used}/{mem_total} MB')")
    print("    except: pass")
    print("    time.sleep(2)\"")

if __name__ == "__main__":
    check_gpu_usage()
    monitor_gpu_during_training() 