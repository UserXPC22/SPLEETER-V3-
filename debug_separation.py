import os
import sys
import tensorflow as tf
import numpy as np
import librosa
import soundfile as sf

# Add the spleeter directory to the path
sys.path.insert(0, os.path.join(os.getcwd(), 'spleeter'))

from spleeter.model import model_fn
from spleeter.utils.configuration import load_configuration
from tensorflow_estimator.python.estimator.estimator import Estimator
from tensorflow_estimator.python.estimator.run_config import RunConfig

def debug_separation():
    print("🔍 Debugging separation process...")
    
    # Load configuration
    config_path = "spleeter/spleeter_custom_config.json"
    config = load_configuration(config_path)
    
    # Use the correct model directory
    model_dir = os.path.abspath("spleeter/model_dir")
    config['model_dir'] = model_dir
    
    print(f"✅ Using model directory: {model_dir}")
    
    # Find the latest checkpoint
    checkpoint_files = [f for f in os.listdir(model_dir) if f.startswith('model.ckpt-') and f.endswith('.index')]
    if not checkpoint_files:
        print("❌ No checkpoint files found!")
        return
    
    steps = [int(f.split('-')[1].split('.')[0]) for f in checkpoint_files]
    latest_step = max(steps)
    print(f"✅ Found checkpoint at step: {latest_step}")
    
    # Create estimator
    run_config = RunConfig(model_dir=model_dir)
    estimator = Estimator(
        model_fn=model_fn,
        config=run_config,
        params=config
    )
    
    # Load a small sample of audio for testing
    input_audio = "thescriptman.mp3"
    print("🔄 Loading audio file...")
    waveform, sample_rate = librosa.load(input_audio, sr=44100, mono=False, duration=10)  # Only 10 seconds
    print(f"✅ Audio loaded. Shape: {waveform.shape}")
    
    # Ensure stereo
    if waveform.ndim == 1:
        waveform = np.stack([waveform, waveform], axis=0)
    elif waveform.shape[0] == 2:
        waveform = waveform.T
    
    print(f"Final waveform shape: {waveform.shape}")
    
    # Prepare input for prediction
    features = {
        'waveform': waveform,
        'audio_id': np.array(['test'])
    }
    
    try:
        print("🔄 Running prediction...")
        prediction = next(estimator.predict(
            input_fn=lambda: tf.data.Dataset.from_tensors(features)
        ))
        
        print("🔍 Prediction keys:", list(prediction.keys()))
        
        # Check what each stem contains
        for stem_name in ['vocals', 'drums', 'bass', 'other']:
            stem_key = f'{stem_name}_waveform'
            if stem_key in prediction:
                stem_data = prediction[stem_key]
                print(f"\n{stem_name}:")
                print(f"  Shape: {stem_data.shape}")
                print(f"  Min: {np.min(stem_data):.6f}")
                print(f"  Max: {np.max(stem_data):.6f}")
                print(f"  Mean: {np.mean(stem_data):.6f}")
                print(f"  Std: {np.std(stem_data):.6f}")
                
                # Check if it's just silence or noise
                if np.std(stem_data) < 0.001:
                    print(f"  ⚠️  WARNING: {stem_name} appears to be mostly silence!")
                elif np.allclose(stem_data, waveform.reshape(-1, 2), atol=0.1):
                    print(f"  ⚠️  WARNING: {stem_name} appears to be identical to input!")
                else:
                    print(f"  ✅ {stem_name} looks like proper separation")
            else:
                print(f"❌ {stem_key} not found in prediction")
        
        # Save a small sample for manual inspection
        os.makedirs("debug_output", exist_ok=True)
        for stem_name in ['vocals', 'drums', 'bass', 'other']:
            stem_key = f'{stem_name}_waveform'
            if stem_key in prediction:
                stem_data = prediction[stem_key].reshape(-1, 2)
                output_path = f"debug_output/{stem_name}_debug.wav"
                sf.write(output_path, stem_data, sample_rate)
                print(f"💾 Saved debug sample: {output_path}")
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_separation()

