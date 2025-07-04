import os
import soundfile as sf

root = "combined_dataset"
for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if os.path.isdir(folder_path):
        shapes = []
        for stem in ["mixture.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"]:
            file_path = os.path.join(folder_path, stem)
            if os.path.exists(file_path):
                data, sr = sf.read(file_path)
                shapes.append((stem, data.shape))
        if len(set([s[1] for s in shapes])) > 1:
            print(f"Inconsistent shapes in {folder_path}: {shapes}")
