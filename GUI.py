import streamlit as st
import sounddevice as sd
import librosa
import numpy as np
import soundfile as sf
from scipy.io.wavfile import write
from pydub import AudioSegment
from pydub.playback import play
import os
from librosa.effects import pitch_shift

def record_audio(filename="mom_singing.wav", duration=5, fs=44100):
    st.info(f"🎙️ Recording for {duration} seconds...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, audio)
    st.success(f"✅ Recorded as {filename}")

def pitch_stretch(input_file, output_file="stretched.wav",
                  pitch_shift_steps=0, stretch_rate=0.75,
                  high_note_steps=0, high_tail_pct=0.25):
    """
    stretch_rate <1 stretches (slows) to elongate
    pitch_shift_steps: semitones for base pitch shift
    high_note_steps: semitones to shift the final tail upward
    high_tail_pct: proportion of audio length to treat as the "tail"
    """
    st.info("🎶 Processing your voice...")

    # Load and stretch
    y, sr = librosa.load(input_file, sr=None)
    y_proc = librosa.effects.time_stretch(y, rate=stretch_rate)

    # Base pitch shift if desired
    if pitch_shift_steps != 0:
        y_proc = pitch_shift(y=y_proc, sr=sr, n_steps=pitch_shift_steps)

    # Normalize
    y_proc = y_proc / np.max(np.abs(y_proc))

    # If no high-note, just save and return
    if high_note_steps == 0:
        sf.write(output_file, y_proc, sr)
        st.success("✅ Voice stretched!")
        return

    # Otherwise: add high‑note tail
    total_len = len(y_proc)
    tail_start = int(total_len * (1 - high_tail_pct))
    head = y_proc[:tail_start]
    tail = y_proc[tail_start:]

    # Pitch‑shift the tail up
    tail_shifted = pitch_shift(y=tail, sr=sr, n_steps=high_note_steps)
    tail_shifted = tail_shifted / np.max(np.abs(tail_shifted))

    # Concatenate head + high tail
    y_final = np.concatenate([head, tail_shifted])
    y_final = y_final / np.max(np.abs(y_final))

    sf.write(output_file, y_final, sr)
    st.success(f"✅ High‑note added (+{high_note_steps} semitones on last {int(high_tail_pct*100)}%).")

def play_audio(file_path):
    st.info("🔊 Playing audio...")
    song = AudioSegment.from_file(file_path)
    play(song)
    st.success("✅ Done!")

# ---- Streamlit UI ----

st.set_page_config(page_title="EchoStretch", page_icon="🎶")
st.title("🎶 EchoStretch — Elongated & High‑Note Voice")

st.markdown("""
- **Record** your voice  
- **Stretch** vowels to make them oooh’s  
- **Pitch‑shift** (optional)  
- **Add a high‑note tail** even if you can’t naturally hit it  
""")

duration = st.slider("Recording Duration (sec)", 2, 10, 4)
stretch = st.slider("Stretch Amount (0.5 = longer, 1.5 = shorter)", 0.5, 1.5, 0.75)
pitch_steps = st.slider("Base Pitch Shift (semitones)", -12, 12, 0)
high_steps = st.slider("High‑Note Shift (semitones)", 0, 24, 12)
tail_pct = st.slider("High‑Note Tail %", 5, 50, 25) / 100.0

if st.button("🎙️ Record"):
    record_audio(duration=duration)

if st.button("🎵 Generate"):
    if os.path.exists("mom_singing.wav"):
        pitch_stretch(
            "mom_singing.wav",
            output_file="stretched.wav",
            pitch_shift_steps=pitch_steps,
            stretch_rate=stretch,
            high_note_steps=high_steps,
            high_tail_pct=tail_pct
        )
    else:
        st.warning("⚠️ Please record your voice first.")

if st.button("🔊 Play"):
    if os.path.exists("stretched.wav"):
        play_audio("stretched.wav")
    else:
        st.warning("⚠️ Please generate the output first.")