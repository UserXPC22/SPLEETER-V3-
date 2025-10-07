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

def separate_audio():
    print("🔄 Starting audio separation with your trained model...")
    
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
    
    # Load audio
    input_audio = "thescriptman.mp3"
    output_dir = "separated_stems"
    
    print("🔄 Loading audio file...")
    waveform, sample_rate = librosa.load(input_audio, sr=44100, mono=False)
    print(f"✅ Audio loaded. Shape: {waveform.shape}")
    
    # Ensure stereo
    if waveform.ndim == 1:
        waveform = np.stack([waveform, waveform], axis=0)
    elif waveform.shape[0] == 2:
        waveform = waveform.T
    
    # Process in smaller chunks for better quality
    chunk_size = 44100 * 10  # 10 seconds
    total_length = waveform.shape[0]
    print(f"🔄 Processing {total_length} samples in {chunk_size//44100}s chunks...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each chunk
    separated_stems = {
        'vocals': [],
        'drums': [],
        'bass': [],
        'other': []
    }
    
    for start in range(0, total_length, chunk_size):
        end = min(start + chunk_size, total_length)
        chunk = waveform[start:end]
        
        print(f"🔄 Processing chunk {start//44100}s - {end//44100}s...")
        
        # Pad if necessary
        if chunk.shape[0] < chunk_size:
            pad_length = chunk_size - chunk.shape[0]
            chunk = np.pad(chunk, ((0, pad_length), (0, 0)), mode='constant')
        
        # Prepare input for prediction
        features = {
            'waveform': chunk,
            'audio_id': np.array(['chunk'])
        }
        
        try:
            # Run prediction
            prediction = next(estimator.predict(
                input_fn=lambda: tf.data.Dataset.from_tensors(features)
            ))
            
            # Extract stems
            for stem_name in separated_stems.keys():
                stem_key = f'{stem_name}_waveform'
                if stem_key in prediction:
                    stem_output = prediction[stem_key]
                    # Reshape back to [time, channels]
                    stem_reshaped = stem_output.reshape(-1, 2)
                    # Trim to actual chunk length
                    actual_length = min(chunk.shape[0], stem_reshaped.shape[0])
                    separated_stems[stem_name].append(stem_reshaped[:actual_length, :])
                else:
                    print(f"⚠️ Warning: {stem_key} not found in prediction")
            
        except Exception as e:
            print(f"❌ Error processing chunk: {e}")
            continue
    
    # Concatenate and save results
    print("🔄 Saving separated stems...")
    for stem_name, stem_chunks in separated_stems.items():
        if stem_chunks:
            full_stem = np.concatenate(stem_chunks, axis=0)
            full_stem = full_stem[:total_length, :]  # Trim to original length
            
            output_path = os.path.join(output_dir, f"{stem_name}.wav")
            sf.write(output_path, full_stem, sample_rate)
            print(f"✅ Saved {stem_name} to {output_path}")
        else:
            print(f"❌ No data for {stem_name}")
    
    print("🎉 Separation complete! Check the separated_stems folder.")

if __name__ == "__main__":
    separate_audio()

