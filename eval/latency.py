"""Latency benchmark.

1. Noise real-time factor (offline, free): every suppressor on every Bosnian clip.
   RTF = processing time / audio length; below 1 keeps up with a live call. Run it on an
   otherwise idle machine: a parallel ASR run roughly doubles the numbers.
2. End to end: N voice turns through `run_voice_turn`, the exact pipeline the API and the
   WebSocket run, with real providers. Each turn starts a fresh session on a fresh DB, so
   history length and earlier bookings don't skew the numbers. The report takes p50/p95
   per stage from these rows. The first turn of each config is a warm-up and isn't kept
   (model load, TLS handshake).

Writes eval/results/noise_rtf.csv and eval/results/latency.csv (overwritten each run).

Run: uv run python -m eval.latency [--runs 20] [--stt elevenlabs,faster_whisper]
"""

import argparse
import asyncio
import csv
import tempfile
from itertools import cycle
from pathlib import Path
from time import perf_counter

from app.agent.loop import new_session
from app.agent.voice import run_voice_turn
from app.audio import SAMPLE_RATE
from app.config import Settings
from app.db import Database
from app.providers.base import ProviderError
from app.providers.registry import NOISE, build_llm, build_stt, build_tts
from eval.asr import RESULTS, load_audio, load_clips, stt_label


async def noise_rtf(clips: list[dict[str, str]]) -> None:
    rows = []
    for name, cls in NOISE.items():
        await cls().process(load_audio(clips[0]["path"]), SAMPLE_RATE)  # warm-up
        for clip in clips:
            pcm = load_audio(clip["path"])
            t = perf_counter()
            await cls().process(pcm, SAMPLE_RATE)
            ms = (perf_counter() - t) * 1000
            audio_ms = pcm.size / SAMPLE_RATE * 1000
            row = {"path": clip["path"], "noise": name, "audio_ms": round(audio_ms)}
            rows.append({**row, "ms": round(ms, 1), "rtf": round(ms / audio_ms, 4)})
        print(f"noise {name}: done")
    write(RESULTS / "noise_rtf.csv", rows)


async def end_to_end(clips: list[dict[str, str]], stt_names: list[str], runs: int) -> None:
    rows = []
    for stt_name in stt_names:
        settings = Settings(stt_provider=stt_name)
        stt, llm, tts = build_stt(settings), build_llm(settings), build_tts(settings)
        if stt is None or llm is None or tts is None:
            print(f"skipping {stt_name}: STT, LLM or TTS not configured")
            continue
        label = stt_label(stt, settings)
        noise = NOISE[settings.noise_provider]()
        clip_iter = cycle(clips)
        with tempfile.TemporaryDirectory() as tmp:
            for run in range(runs + 1):  # run 0 is the warm-up
                clip = next(clip_iter) if run else clips[0]
                db = Database(str(Path(tmp) / f"{run}.db"))
                await db.init()
                session = await new_session(db)
                try:
                    result = await run_voice_turn(
                        session, load_audio(clip["path"]), language=settings.stt_language,
                        noise=noise, stt=stt, llm=llm, tts=tts, db=db,
                    )  # fmt: skip
                except ProviderError as e:
                    print(f"  {label} run {run} failed: {e}")
                    continue
                if run:
                    row = {"stt": label, "noise": noise.name, "path": clip["path"]}
                    rows.append({**row, **result.timings.model_dump()})
        for provider in (stt, llm, tts):
            if hasattr(provider, "aclose"):
                await provider.aclose()
        print(f"end to end {label}: {sum(r['stt'] == label for r in rows)} runs")
    write(RESULTS / "latency.csv", rows)


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    RESULTS.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


async def run(stt_names: list[str], runs: int, limit: int | None) -> None:
    clips = [c for c in load_clips() if c["dataset"] == "bs"][:limit]
    await noise_rtf(clips)
    await end_to_end(clips, stt_names, runs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--stt", default="elevenlabs,faster_whisper")
    p.add_argument("--limit", type=int, help="only the first N clips")
    args = p.parse_args()
    asyncio.run(run(args.stt.split(","), args.runs, args.limit))


if __name__ == "__main__":
    main()
