import logging
logging.getLogger("whisperx").setLevel(logging.ERROR) 
#  python check_audio_to_text_conversion.py path\to\audio_file.wav
import sys
from src import stt

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_stt.py <path_to_audio_file>")
        sys.exit(1)

    audio_path = sys.argv[1]
    print(f"Transcribing: {audio_path} ...")

    text = stt.transcribe_audio(audio_path)

    print("\n--- Transcript ---")
    print(text)
    print(f"\nLength: {len(text)} characters")

if __name__ == "__main__":
    main()