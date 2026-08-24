import wave

# path = r"path_to_the_audio\audio_file.wav"
path = r"output_audio\answer.wav"
with wave.open(path, "rb") as w:
    print("Channels:", w.getnchannels())
    print("Sample width (bytes):", w.getsampwidth())
    print("Frame rate (Hz):", w.getframerate())
    print("Frames:", w.getnframes())
    print("Duration (s):", w.getnframes() / w.getframerate())

    frames = w.readframes(w.getnframes())

import struct
# assume 16-bit samples
samples = struct.unpack(f"<{len(frames)//2}h", frames)
peak = max(abs(s) for s in samples)
avg = sum(abs(s) for s in samples) / len(samples)
print("Peak amplitude:", peak, "/ 32767")
print("Average amplitude:", avg)