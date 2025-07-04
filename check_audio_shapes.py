import os
import soundfile as sf

root = "combined_dataset"
for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if os.path.isdir(folder_path):
        for stem in ["mixture.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"]:
            file_path = os.path.join(folder_path, stem)
            if os.path.exists(file_path):
                data, sr = sf.read(file_path)
                print(f"{file_path}: shape={data.shape}")
