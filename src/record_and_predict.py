"""
Microphone Recording and Live Emotion Prediction Module
========================================================
Records live audio from a microphone (or loads a recorded clip) and runs
immediate emotion classification using the trained SER model.
"""

import os
import sys
import time
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import predict_emotion, get_default_model_path
from src.config import RESULTS_DIR


def record_audio(duration: float = 3.5, sample_rate: int = 48000, output_path: str = "temp_recording.wav"):
    """
    Records audio from the default system microphone.
    
    Args:
        duration: Recording duration in seconds (default: 3.5s)
        sample_rate: Audio sampling frequency (default: 48000 Hz)
        output_path: Destination filepath for the recorded WAV
        
    Returns:
        str: Filepath of the recorded audio
    """
    try:
        import sounddevice as sd
    except ImportError:
        print("Error: 'sounddevice' library is not installed for live recording.")
        print("To install: pip install sounddevice")
        print("Falling back to existing audio file test...")
        return None

    print(f"\n[Microphone] Preparing to record for {duration} seconds...")
    print("Speak now!")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(0.4)

    try:
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32"
        )
        sd.wait()
        print("Recording complete!")
        sf.write(output_path, recording, sample_rate)
        return output_path
    except Exception as e:
        print(f"Microphone recording failed: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Record live speech from microphone and predict emotion."
    )
    parser.add_argument("--duration", type=float, default=3.5, help="Recording length in seconds")
    parser.add_argument("--file", "-f", default=None, help="Use existing WAV file instead of live recording")
    parser.add_argument("--model", "-m", default=None, help="Path to .keras model")

    args = parser.parse_args()
    model_path = args.model or get_default_model_path()

    if args.file:
        audio_path = args.file
    else:
        temp_wav = os.path.join(RESULTS_DIR, "live_recording.wav")
        audio_path = record_audio(duration=args.duration, output_path=temp_wav)
        if audio_path is None:
            # Fallback to sample file
            sample_wav = "dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav"
            print(f"\nUsing sample file for demonstration: {sample_wav}")
            audio_path = sample_wav

    print(f"\nRunning Emotion Inference on: {audio_path}")
    result = predict_emotion(audio_path, model_path=model_path)

    print("\n" + "=" * 55)
    print("LIVE SPEECH EMOTION RECOGNITION RESULT")
    print("=" * 55)
    print(f"File:               {result['audio_path']}")
    print(f"Model:              {result['model_used']}")
    print(f"Predicted Emotion:  {result['predicted_emotion'].upper()}")
    print(f"Confidence:         {result['confidence'] * 100:.2f}%")
    print("\n-------------------------------------------------------")
    print("Class Probability Distribution:")
    print("-------------------------------------------------------")
    for emotion, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
        bar_len = int(prob * 25)
        bar = "=" * bar_len + " " * (25 - bar_len)
        print(f"  {emotion:<10} : {prob * 100:6.2f}%  [{bar}]")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
