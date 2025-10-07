import librosa
import soundfile as sf
import os

def make_hpss_estimate(mix_path):
    """Given a mix (wav or mp4), extract the harmonic component as a stand-in 'vocals'."""
    # 1) load full mix
    y, sr = librosa.load(mix_path, sr=None)
    # 2) HPSS split
    y_harmonic, _ = librosa.effects.hpss(y)
    # 3) write out a temporary WAV
    out_path = os.path.splitext(mix_path)[0] + "_hpss_vocals.wav"
    sf.write(out_path, y_harmonic, sr)
    print(f"[HPSS] wrote estimate to {out_path}")
    return out_path
