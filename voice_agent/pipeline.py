"""
Low-Latency Voice AI Agent Pipeline (`voice_agent/pipeline.py`):
  1. STT (Speech-to-Text): Audio bytes -> Transcript (Groq Whisper / Deepgram interface)
  2. Streaming LLM: Generates tokens and splits at sentence boundaries (`.`, `?`, `!`)
  3. Sentence-Chunked TTS: Starts speaking Sentence 1 immediately (<500ms TTFA) instead of
     waiting for the full paragraph, and supports instant `barge_in` cancellation!
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator

SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class VoiceMetrics:
    transcript: str
    sentences_spoken: list[str]
    time_to_first_audio_sec: float
    total_time_sec: float
    interrupted_by_barge_in: bool = False


async def stt_transcribe(audio_bytes: bytes) -> str:
    """Stage 1: Speech-to-Text (mocked locally; swap with Groq Whisper / Deepgram in prod)."""
    await asyncio.sleep(0.05)  # ~50ms fast STT
    return audio_bytes.decode("utf-8", errors="ignore").strip() or "What is my next task?"


async def llm_token_stream(transcript: str) -> AsyncIterator[str]:
    """Stage 2: Fast streaming LLM yielding tokens."""
    reply = (
        f"Got it, you asked: {transcript} "
        "Your top priority task is Add 50 mails for research intern. "
        "Would you like me to mark it in progress?"
    )
    for word in reply.split(" "):
        await asyncio.sleep(0.02)  # ~20ms per token
        yield word + " "


async def tts_synthesize_sentence(sentence: str) -> bytes:
    """Stage 3: Text-to-Speech per sentence (swap with ElevenLabs / Cartesia / Sarvam)."""
    await asyncio.sleep(0.04)  # ~40ms TTS synthesis
    return f"<AUDIO:{sentence.strip()}>".encode("utf-8")


async def run_voice_turn(
    audio_bytes: bytes,
    barge_in_event: asyncio.Event | None = None,
) -> VoiceMetrics:
    """Execute low-latency STT -> Sentence-Chunked LLM -> TTS with barge-in support."""
    t_start = time.perf_counter()
    ttfa: float | None = None
    spoken: list[str] = []
    buffer = ""

    transcript = await stt_transcribe(audio_bytes)

    async for token in llm_token_stream(transcript):
        if barge_in_event and barge_in_event.is_set():
            return VoiceMetrics(
                transcript=transcript,
                sentences_spoken=spoken,
                time_to_first_audio_sec=round(ttfa or 0.0, 3),
                total_time_sec=round(time.perf_counter() - t_start, 3),
                interrupted_by_barge_in=True,
            )

        buffer += token
        parts = SENTENCE_END_RE.split(buffer)
        if len(parts) > 1:
            for complete_sentence in parts[:-1]:
                if complete_sentence.strip():
                    await tts_synthesize_sentence(complete_sentence)
                    if ttfa is None:
                        ttfa = time.perf_counter() - t_start
                    spoken.append(complete_sentence.strip())
            buffer = parts[-1]

    if buffer.strip() and not (barge_in_event and barge_in_event.is_set()):
        await tts_synthesize_sentence(buffer)
        if ttfa is None:
            ttfa = time.perf_counter() - t_start
        spoken.append(buffer.strip())

    return VoiceMetrics(
        transcript=transcript,
        sentences_spoken=spoken,
        time_to_first_audio_sec=round(ttfa or 0.0, 3),
        total_time_sec=round(time.perf_counter() - t_start, 3),
        interrupted_by_barge_in=False,
    )
