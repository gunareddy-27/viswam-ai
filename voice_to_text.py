import speech_recognition as sr
from pydub import AudioSegment
from pydub.utils import which
import os
import imageio_ffmpeg

# Set FFmpeg path using imageio-ffmpeg - Robust Cross-Platform Fix
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_dir = os.path.dirname(ffmpeg_exe)

# Add to system PATH so subprocess can find it
os.environ["PATH"] += os.pathsep + ffmpeg_dir

# Explicitly tell pydub where it is
AudioSegment.converter = ffmpeg_exe
AudioSegment.ffmpeg = ffmpeg_exe
AudioSegment.ffprobe = ffmpeg_exe

def transcribe_audio(filepath):
    recognizer = sr.Recognizer()

    # Always convert to a compatible WAV format using pydub
    # This handles mismatched extensions (e.g. WebM named as .wav) and ensures correct codec/sample rate
    try:
        wav_path = filepath + "_converted.wav"
        
        # Load file (pydub sniffs format automatically)
        audio = AudioSegment.from_file(filepath)
        
        # specific export parameters for SpeechRecognition compatibility
        audio = audio.set_channels(1) # Mono
        audio = audio.set_frame_rate(16000) # 16kHz typical for speech models
        audio.export(wav_path, format='wav')
        
        # Update filepath to use the converted compatible file
        filepath = wav_path
        
    except Exception as e:
        return f"❌ Audio processing error: {e}"

    # Transcribe WAV audio
    try:
        with sr.AudioFile(filepath) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio)
        return text
    except sr.UnknownValueError:
        return "⚠️ Speech not recognized."
    except sr.RequestError:
        return "❌ Could not request results from Google Speech Recognition service."
    except Exception as e:
        return f"❌ Transcription error: {e}"
