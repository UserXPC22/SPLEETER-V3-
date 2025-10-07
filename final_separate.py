import os
import sys
import numpy as np
import librosa
import soundfile as sf

# Add the spleeter directory to the path
sys.path.insert(0, os.path.join(os.getcwd(), 'spleeter'))

from spleeter.separator import Separator
from spleeter.utils.configuration import load_configuration

def main():
    print("🔄 Starting audio separation with Spleeter...")
    
    # Load configuration
    config_path = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/spleeter/spleeter_custom_config.json"
    
    try:
        print("🔄 Loading configuration...")
        config = load_configuration(config_path)
        print(f"✅ Config loaded. Model dir: {config['model_dir']}")
        
        # Check if model directory exists
        model_dir = config['model_dir']
        if not os.path.exists(model_dir):
            print(f"❌ Model directory not found: {model_dir}")
            return
        
        # Find checkpoints
        checkpoint_files = [f for f in os.listdir(model_dir) if f.startswith('model.ckpt-') and f.endswith('.index')]
        if not checkpoint_files:
            print("❌ No checkpoint files found!")
            return
        
        steps = [int(f.split('-')[1].split('.')[0]) for f in checkpoint_files]
        latest_step = max(steps)
        print(f"✅ Found checkpoint at step: {latest_step}")
        
        # Create separator
        print("🔄 Creating Spleeter separator...")
        separator = Separator(config_path)
        
        # Set the model directory explicitly
        separator._params['model_dir'] = model_dir
        
        # Input and output paths
        input_audio = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/thescriptman.mp3"
        output_dir = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/separated_stems"
        
        print("🔄 Separating audio...")
        print(f"Input: {input_audio}")
        print(f"Output: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Use the separate_to_file method
        separator.separate_to_file(
            input_audio,
            output_dir,
            filename_format="{instrument}.{codec}",
            codec="wav"
        )
        
        print("✅ Separation complete!")
        
        # Check what files were created
        if os.path.exists(output_dir):
            files = os.listdir(output_dir)
            if files:
                print(f"✅ Created files: {files}")
            else:
                print("❌ No output files created")
        else:
            print("❌ Output directory not created")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

