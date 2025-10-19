import librosa
import numpy as np
import pyrubberband as pyrb
import soundfile as sf

def autotune_audio(input_file, output_file="autotuned.wav"):
    y, sr = librosa.load(input_file)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_mean = np.mean(pitches[pitches > 0])
    target_pitch = librosa.note_to_hz('C4')

    ratio = target_pitch / pitch_mean if pitch_mean > 0 else 1
    y_tuned = pyrb.pitch_shift(y, sr, n_steps=np.log2(ratio)*12)
    sf.write(output_file, y_tuned, sr)
    print(f"AutoTuned audio saved to {output_file}")