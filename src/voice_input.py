# src/voice_input.py
import sounddevice as sd
import soundfile as sf
import tempfile
import os
import whisper

SUPPORTED_LANGS = {
    "english": "en",
    "hindi": "hi",
    "tamil": "ta",
}

def record_audio(duration=6, sample_rate=16000) -> str:
    print(f"Recording for {duration} seconds...")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    print("Recording done.")

    audio = audio * 2.0
    audio = audio.clip(-1.0, 1.0)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, sample_rate)
    return tmp.name


def record_and_transcribe(duration=10, language=None, model=None) -> tuple:
    """
    Returns (transcribed_text, detected_language)
    model must be passed from app.py via st.cache_resource.
    """
    if model is None:
        raise ValueError("Whisper model must be passed in.")

    audio_path = record_audio(duration=duration)
    try:
        result = model.transcribe(audio_path, language=language)
        text = result["text"].strip()
        detected_lang = result.get("language", "en")
        print(f"[Whisper] Lang: {detected_lang} | Text: {text}")
        return text, detected_lang
    finally:
        os.unlink(audio_path)


def transcribe_file(audio_path: str, language=None) -> dict:
    """
    Standalone file transcription for API endpoint.
    Uses tiny model for speed.
    Returns {'text': str, 'language': str}
    """
    print(f"[Whisper API] Transcribing {audio_path}...")
    model = whisper.load_model("tiny")
    result = model.transcribe(audio_path, language=language)
    os.unlink(audio_path)  # Cleanup
    return {
        "text": result["text"].strip(),
        "language": result.get("language", "en")
    }

