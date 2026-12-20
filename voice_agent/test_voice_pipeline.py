"""
Verify Low-Latency Voice AI Pipeline (`voice_agent/test_voice_pipeline.py`):
  1. Verifies Time-to-First-Audio (TTFA) is much faster than waiting for total completion
  2. Verifies sentence-by-sentence TTS chunking
  3. Verifies instant `barge_in_event` cancellation

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/voice_agent/test_voice_pipeline.py
"""

import asyncio
from pipeline import run_voice_turn


async def main() -> None:
    # 1. Normal streaming turn
    m1 = await run_voice_turn(b"What is my top task today?")
    print("1. Normal Voice Turn:")
    print(f"   Transcript: {m1.transcript}")
    print(f"   Sentences spoken: {len(m1.sentences_spoken)}")
    print(f"   Time-to-First-Audio (TTFA): {m1.time_to_first_audio_sec}s | Total: {m1.total_time_sec}s")
    assert len(m1.sentences_spoken) == 3
    assert m1.time_to_first_audio_sec < m1.total_time_sec, "TTFA should be faster than total turn!"

    # 2. Barge-in cancellation test (user interrupts after 220ms)
    barge_in = asyncio.Event()

    async def trigger_barge_in():
        await asyncio.sleep(0.22)
        barge_in.set()

    m2, _ = await asyncio.gather(
        run_voice_turn(b"Tell me everything.", barge_in_event=barge_in),
        trigger_barge_in(),
    )
    print("\n2. Barge-In Interruption Test:")
    print(f"   Interrupted: {m2.interrupted_by_barge_in} | Sentences before stop: {len(m2.sentences_spoken)}")
    assert m2.interrupted_by_barge_in is True
    assert len(m2.sentences_spoken) < 3

    print("\n✅ ALL VOICE AI STREAMING & BARGE-IN CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
