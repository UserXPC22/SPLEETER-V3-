import os
from spleeter.separator import Separator
from spleeter.audio.adapter import AudioAdapter

def main():
    # Path to exported models folder
    exported_models_dir = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/exported_model"
    
    # Pick the latest exported model folder
    model_folders = [f for f in os.listdir(exported_models_dir) if os.path.isdir(os.path.join(exported_models_dir, f))]
    if not model_folders:
        raise FileNotFoundError("No exported model folders found.")
    
    # Sort by creation time to get the latest folder
    latest_model_folder = max(model_folders, key=lambda f: os.path.getctime(os.path.join(exported_models_dir, f)))
    model_path = os.path.join(exported_models_dir, latest_model_folder)
    
    # Explicitly set the path to your custom JSON
    config_file = os.path.join(model_path, "spleeter_custom_config.json")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found in {model_path}.")
    
    # Initialize the separator using the JSON config
    separator = Separator(params_descriptor=config_file)

    # Path to the audio you want to separate
    audio_file = "thescriptman.mp3"
    
    # Create output folder based on audio file name
    audio_name = os.path.splitext(os.path.basename(audio_file))[0]
    output_folder = os.path.join("separated_stems", audio_name)
    os.makedirs(output_folder, exist_ok=True)

    # Load audio
    audio_loader = AudioAdapter.default()
    waveform, sr = audio_loader.load(audio_file, sample_rate=44100)  # removed mono argument
    
    # Separate audio
    prediction = separator.separate(waveform)

    # Export each stem
    for stem_name, data in prediction.items():
        output_path = os.path.join(output_folder, f"{stem_name}.wav")
        audio_loader.save(output_path, data, sr)
    
    print(f"✅ Done! Check {output_folder}/ for your separated stems.")

if __name__ == "__main__":
    main()
