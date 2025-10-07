import sys
import subprocess
import platform

def check_gpu_availability():
    """Check if GPU is available and working"""
    print("=" * 50)
    print("GPU AVAILABILITY CHECK")
    print("=" * 50)
    
    # Check Python version and platform
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.architecture()}")
    print()
    
    # Try to import common GPU libraries
    gpu_libraries = {
        'torch': 'PyTorch',
        'tensorflow': 'TensorFlow',
        'cupy': 'CuPy',
        'numba': 'Numba',
        'cuda': 'CUDA Python'
    }
    
    available_gpus = {}
    
    for lib, name in gpu_libraries.items():
        try:
            if lib == 'torch':
                import torch
                print(f"✓ {name} is available")
                if torch.cuda.is_available():
                    print(f"  - CUDA available: Yes")
                    print(f"  - CUDA version: {torch.version.cuda}")
                    print(f"  - GPU count: {torch.cuda.device_count()}")
                    for i in range(torch.cuda.device_count()):
                        print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
                    available_gpus['PyTorch'] = True
                else:
                    print(f"  - CUDA available: No")
                    available_gpus['PyTorch'] = False
                    
            elif lib == 'tensorflow':
                import tensorflow as tf
                print(f"✓ {name} is available")
                if tf.config.list_physical_devices('GPU'):
                    print(f"  - GPU devices: {len(tf.config.list_physical_devices('GPU'))}")
                    for gpu in tf.config.list_physical_devices('GPU'):
                        print(f"  - {gpu}")
                    available_gpus['TensorFlow'] = True
                else:
                    print(f"  - GPU devices: None found")
                    available_gpus['TensorFlow'] = False
                    
            elif lib == 'cupy':
                import cupy as cp
                print(f"✓ {name} is available")
                print(f"  - CUDA available: Yes")
                print(f"  - GPU count: {cp.cuda.runtime.getDeviceCount()}")
                available_gpus['CuPy'] = True
                
            elif lib == 'numba':
                import numba
                from numba import cuda
                print(f"✓ {name} is available")
                if cuda.is_available():
                    print(f"  - CUDA available: Yes")
                    print(f"  - GPU count: {cuda.gpus.lst}")
                    available_gpus['Numba'] = True
                else:
                    print(f"  - CUDA available: No")
                    available_gpus['Numba'] = False
                    
            elif lib == 'cuda':
                import cuda
                print(f"✓ {name} is available")
                available_gpus['CUDA Python'] = True
                
        except ImportError:
            print(f"✗ {name} is not installed")
            available_gpus[name] = False
        except Exception as e:
            print(f"✗ {name} error: {str(e)}")
            available_gpus[name] = False
        print()
    
    # Test GPU computation if available
    print("=" * 50)
    print("GPU COMPUTATION TEST")
    print("=" * 50)
    
    if available_gpus.get('PyTorch', False):
        print("Testing PyTorch GPU computation...")
        try:
            import torch
            # Create tensors on GPU
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            
            # Perform matrix multiplication
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            
            start_time.record()
            z = torch.mm(x, y)
            end_time.record()
            
            torch.cuda.synchronize()
            elapsed_time = start_time.elapsed_time(end_time)
            
            print(f"✓ GPU computation successful!")
            print(f"  - Matrix multiplication time: {elapsed_time:.2f} ms")
            print(f"  - Result shape: {z.shape}")
            print(f"  - Result device: {z.device}")
            
        except Exception as e:
            print(f"✗ PyTorch GPU computation failed: {str(e)}")
    
    elif available_gpus.get('TensorFlow', False):
        print("Testing TensorFlow GPU computation...")
        try:
            import tensorflow as tf
            import time
            
            # Create tensors on GPU
            with tf.device('/GPU:0'):
                x = tf.random.normal([1000, 1000])
                y = tf.random.normal([1000, 1000])
                
                start_time = time.time()
                z = tf.matmul(x, y)
                end_time = time.time()
                
                print(f"✓ GPU computation successful!")
                print(f"  - Matrix multiplication time: {(end_time - start_time) * 1000:.2f} ms")
                print(f"  - Result shape: {z.shape}")
                print(f"  - Result device: {z.device}")
                
        except Exception as e:
            print(f"✗ TensorFlow GPU computation failed: {str(e)}")
    
    else:
        print("No GPU libraries available for computation test")
    
    # Check system GPU info using nvidia-smi
    print("\n" + "=" * 50)
    print("SYSTEM GPU INFORMATION")
    print("=" * 50)
    
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ nvidia-smi output:")
            print(result.stdout)
        else:
            print("✗ nvidia-smi not available or failed")
    except FileNotFoundError:
        print("✗ nvidia-smi not found (NVIDIA drivers may not be installed)")
    except subprocess.TimeoutExpired:
        print("✗ nvidia-smi timed out")
    except Exception as e:
        print(f"✗ Error running nvidia-smi: {str(e)}")
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    working_gpus = [name for name, available in available_gpus.items() if available]
    if working_gpus:
        print(f"✓ GPU is working! Available libraries: {', '.join(working_gpus)}")
    else:
        print("✗ No GPU libraries are working")
        print("  - You may need to install GPU-enabled versions of libraries")
        print("  - Check if NVIDIA drivers are installed")
        print("  - Verify CUDA toolkit installation")

if __name__ == "__main__":
    check_gpu_availability() 