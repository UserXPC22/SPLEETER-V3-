import os
import sys
import subprocess
import platform

def check_system_info():
    """Check basic system information"""
    print("=" * 60)
    print("SYSTEM INFORMATION")
    print("=" * 60)
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python Version: {sys.version}")
    print(f"Architecture: {platform.machine()}")
    print()

def check_nvidia_gpu():
    """Check for NVIDIA GPU using nvidia-smi"""
    print("=" * 60)
    print("NVIDIA GPU DETECTION")
    print("=" * 60)
    
    try:
        # Try to run nvidia-smi
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ NVIDIA GPU detected!")
            print("GPU Information:")
            print(result.stdout)
            return True
        else:
            print("❌ nvidia-smi failed to run")
            print(f"Error: {result.stderr}")
            return False
    except FileNotFoundError:
        print("❌ nvidia-smi not found. NVIDIA drivers may not be installed.")
        return False
    except subprocess.TimeoutExpired:
        print("❌ nvidia-smi timed out")
        return False
    except Exception as e:
        print(f"❌ Error running nvidia-smi: {e}")
        return False

def check_cuda():
    """Check CUDA installation"""
    print("=" * 60)
    print("CUDA DETECTION")
    print("=" * 60)
    
    # Check CUDA environment variables
    cuda_path = os.environ.get('CUDA_PATH')
    cuda_home = os.environ.get('CUDA_HOME')
    
    if cuda_path:
        print(f"✅ CUDA_PATH found: {cuda_path}")
    else:
        print("❌ CUDA_PATH not found")
    
    if cuda_home:
        print(f"✅ CUDA_HOME found: {cuda_home}")
    else:
        print("❌ CUDA_HOME not found")
    
    # Try to run nvcc
    try:
        result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ CUDA compiler (nvcc) found!")
            print("CUDA Version:")
            print(result.stdout)
            return True
        else:
            print("❌ nvcc failed to run")
            return False
    except FileNotFoundError:
        print("❌ nvcc not found. CUDA toolkit may not be installed.")
        return False
    except Exception as e:
        print(f"❌ Error running nvcc: {e}")
        return False

def check_tensorflow_gpu():
    """Check TensorFlow GPU support"""
    print("=" * 60)
    print("TENSORFLOW GPU DETECTION")
    print("=" * 60)
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        # Check if TensorFlow can see GPUs
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ TensorFlow detected {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu.name}")
            
            # Test GPU computation
            print("\n🧪 Testing GPU computation...")
            with tf.device('/GPU:0'):
                a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
                c = tf.matmul(a, b)
                print(f"   Matrix multiplication result: {c.numpy()}")
                print("✅ GPU computation successful!")
            
            return True
        else:
            print("❌ No GPUs detected by TensorFlow")
            print("Available devices:")
            print(tf.config.list_physical_devices())
            return False
            
    except ImportError:
        print("❌ TensorFlow not installed")
        return False
    except Exception as e:
        print(f"❌ Error checking TensorFlow GPU: {e}")
        return False

def check_pytorch_gpu():
    """Check PyTorch GPU support"""
    print("=" * 60)
    print("PYTORCH GPU DETECTION")
    print("=" * 60)
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        
        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   Number of GPUs: {torch.cuda.device_count()}")
            
            # Test GPU computation
            print("\n🧪 Testing GPU computation...")
            device = torch.device('cuda:0')
            a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
            b = torch.tensor([[1.0, 1.0], [0.0, 1.0]], device=device)
            c = torch.matmul(a, b)
            print(f"   Matrix multiplication result: {c.cpu().numpy()}")
            print("✅ GPU computation successful!")
            
            return True
        else:
            print("❌ CUDA not available in PyTorch")
            return False
            
    except ImportError:
        print("❌ PyTorch not installed")
        return False
    except Exception as e:
        print(f"❌ Error checking PyTorch GPU: {e}")
        return False

def check_spleeter_gpu():
    """Check Spleeter GPU support"""
    print("=" * 60)
    print("SPLEETER GPU DETECTION")
    print("=" * 60)
    
    try:
        from spleeter.separator import Separator
        print("✅ Spleeter imported successfully")
        
        # Check if TensorFlow is being used by Spleeter
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        
        if gpus:
            print(f"✅ Spleeter can access {len(gpus)} GPU(s)")
            
            # Test Spleeter initialization
            try:
                separator = Separator('spleeter:2stems')
                print("✅ Spleeter separator initialized successfully")
                return True
            except Exception as e:
                print(f"❌ Error initializing Spleeter separator: {e}")
                return False
        else:
            print("❌ Spleeter cannot access GPUs")
            return False
            
    except ImportError:
        print("❌ Spleeter not installed")
        return False
    except Exception as e:
        print(f"❌ Error checking Spleeter GPU: {e}")
        return False

def main():
    """Main function to run all GPU checks"""
    print("🚀 GPU DETECTION AND TESTING SCRIPT")
    print("This script will check if GPU is working in your IDE")
    print()
    
    check_system_info()
    
    # Run all checks
    nvidia_gpu = check_nvidia_gpu()
    print()
    
    cuda_available = check_cuda()
    print()
    
    tf_gpu = check_tensorflow_gpu()
    print()
    
    torch_gpu = check_pytorch_gpu()
    print()
    
    spleeter_gpu = check_spleeter_gpu()
    print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"NVIDIA GPU: {'✅ Available' if nvidia_gpu else '❌ Not Available'}")
    print(f"CUDA: {'✅ Available' if cuda_available else '❌ Not Available'}")
    print(f"TensorFlow GPU: {'✅ Available' if tf_gpu else '❌ Not Available'}")
    print(f"PyTorch GPU: {'✅ Available' if torch_gpu else '❌ Not Available'}")
    print(f"Spleeter GPU: {'✅ Available' if spleeter_gpu else '❌ Not Available'}")
    
    if nvidia_gpu and cuda_available and (tf_gpu or torch_gpu):
        print("\n🎉 GPU is working in your IDE!")
        if spleeter_gpu:
            print("🎉 Spleeter can use GPU for audio separation!")
        else:
            print("⚠️  Spleeter GPU support needs to be configured")
    else:
        print("\n⚠️  GPU setup needs attention")
        if not nvidia_gpu:
            print("   - Install NVIDIA drivers")
        if not cuda_available:
            print("   - Install CUDA toolkit")
        if not tf_gpu and not torch_gpu:
            print("   - Install GPU-enabled TensorFlow or PyTorch")

if __name__ == "__main__":
    main() 