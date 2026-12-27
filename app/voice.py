"""Voice pipeline helpers: faster-whisper STT, spoken text formatting, edge-tts + Piper hook."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from app.config import get_settings

_CITATION_BRACKETS_RE = re.compile(r"\s*\[[^\[\]\n]+,\s*§\s*\d+[^\]]*\]")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_CHARS_RE = re.compile(r"[`*_>#~]+")
_WHITESPACE_RE = re.compile(r"\s+")
_MIN_AUDIO_BYTES = 512


@lru_cache(maxsize=2)
def _get_whisper_model(model_name: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def format_spoken_text(text: str) -> str:
    """Strip Markdown and inline citation brackets so TTS sounds natural."""
    cleaned = _CITATION_BRACKETS_RE.sub("", text)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = _MARKDOWN_CHARS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def transcribe_audio(audio_path: str | None) -> str:
    """Transcribe a Gradio filepath audio clip with faster-whisper, guarding empty/silent clips."""
    if not audio_path:
        return ""
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size < _MIN_AUDIO_BYTES:
        return ""

    settings = get_settings()
    model = _get_whisper_model(settings.whisper_model)
    segments, _ = model.transcribe(str(path), vad_filter=True)
    transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return transcript


def _synthesize_with_piper(text: str, out_path: Path) -> bool:
    """Optional offline Piper TTS fallback when PIPER_MODEL_PATH and piper binary are present."""
    piper_bin = shutil.which("piper")
    piper_model = os.environ.get("PIPER_MODEL_PATH", "").strip()
    if not piper_bin or not piper_model or not Path(piper_model).is_file():
        return False
    proc = subprocess.run(
        [piper_bin, "--model", piper_model, "--output_file", str(out_path)],
        input=text,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0


async def synthesize_speech(text: str, *, out_path: str | None = None) -> str | None:
    """Synthesize already-redacted spoken_text via edge-tts, with optional Piper fallback."""
    clean_text = text.strip()
    if not clean_text:
        return None

    settings = get_settings()
    target = Path(out_path) if out_path else Path(tempfile.mkstemp(suffix=".mp3")[1])

    try:
        import edge_tts

        await edge_tts.Communicate(clean_text, voice=settings.tts_voice).save(str(target))
        if target.is_file() and target.stat().st_size > 0:
            return str(target)
    except Exception:
        pass

    wav_target = target.with_suffix(".wav")
    if _synthesize_with_piper(clean_text, wav_target):
        target.unlink(missing_ok=True)
        return str(wav_target)

    target.unlink(missing_ok=True)
    return None


async def _smoke_test_audio() -> None:
    """Quick CLI check verifying edge-tts and faster-whisper inside Docker."""
    sample = "AegisDesk audio smoke test."
    out_file = await synthesize_speech(sample)
    if not out_file:
        raise RuntimeError("TTS smoke test failed to produce audio.")
    transcript = transcribe_audio(out_file)
    print("edge-tts bytes:", Path(out_file).stat().st_size, "| stt:", transcript)
    Path(out_file).unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(_smoke_test_audio())
