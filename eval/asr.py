"""ASR matrix: every clip x condition x noise suppressor x STT provider, scored with WER/CER.

Conditions (brief §5.1): clean; DEMAND noise at 20/10/5/0 dB SNR; telephony; telephony +
10 dB noise. Each clip gets one noise environment (cafe/street/car/office) picked from a
hash of its path, so every SNR level hears the same mix of environments and a re-run
mixes exactly the same audio.

Plus the language sweep: clean audio, no suppression, language bs vs hr vs sr vs auto.

Results go to eval/results/asr.csv, one row per transcription, appended as they finish.
A re-run skips rows already there: an interrupted run resumes, and cloud audio is never
paid for twice. Delete the CSV (or rows) to re-measure.

Run: uv run python -m eval.asr [--stt elevenlabs,faster_whisper] [--limit N]
"""

import argparse
import asyncio
import csv
import zlib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from app.audio import SAMPLE_RATE, resample, wav_to_pcm
from app.config import Settings
from app.providers.base import AUTO_LANGUAGE, ProviderError, SpeechToText
from app.providers.registry import NOISE, build_stt
from eval.degrade import mix_at_snr, telephony
from eval.fetch_data import NOISE_ENVS
from eval.textnorm import score

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
ASR_CSV = RESULTS / "asr.csv"
MANIFESTS = {"bs": DATA / "manifest.csv", "ood": DATA / "ood" / "manifest.csv"}
SNRS = (20, 10, 5, 0)
SWEEP_LANGUAGES = ("hr", "sr", AUTO_LANGUAGE)  # "bs" is already in the main matrix
KEY = ("path", "condition", "noise", "stt", "language")
FIELDS = [
    *KEY,
    "dataset",
    "speaker_id",
    "env",
    "reference",
    "hypothesis",
    "wer",
    "cer",
    "wer_nodia",
    "cer_nodia",
    "ref_words",
    "audio_s",
    "noise_ms",
    "stt_ms",
]


def load_clips() -> list[dict[str, str]]:
    clips = []
    for dataset, manifest in MANIFESTS.items():
        if manifest.exists():
            with open(manifest, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    # OOD rows carry their own `dataset` column (hr/sr), which wins here.
                    clips.append({"dataset": dataset, **row})
    return clips


def load_audio(rel: str) -> np.ndarray:
    pcm, sr = wav_to_pcm((DATA / rel).read_bytes())
    return resample(pcm, sr, SAMPLE_RATE)


def seed(*parts: str) -> int:
    # crc32, not hash(): Python salts str hashes per process, which would change the mix.
    return zlib.crc32("|".join(parts).encode())


def clip_env(path: str) -> str:
    return list(NOISE_ENVS)[seed(path) % len(NOISE_ENVS)]


def conditions(path: str, noises: dict[str, np.ndarray]) -> dict[str, Callable]:
    env = clip_env(path)

    def noisy(snr: int) -> Callable[[np.ndarray], np.ndarray]:
        return lambda x: mix_at_snr(x, noises[env], snr, np.random.default_rng(seed(path)))

    conds: dict[str, Callable] = {"clean": lambda x: x}
    conds |= {f"snr{snr}": noisy(snr) for snr in SNRS}
    conds["tel"] = telephony
    conds["tel_snr10"] = lambda x: telephony(noisy(10)(x))
    return conds


def jobs(clip: dict[str, str], conds: list[str]) -> list[tuple[str, str, str]]:
    """(condition, noise, language) to run for one clip."""
    if clip["dataset"] != "bs":  # out-of-domain reference: clean, as the app would hear it
        return [("clean", "passthrough", "bs")]
    out = [(c, n, "bs") for c in conds for n in NOISE]
    return out + [("clean", "passthrough", lang) for lang in SWEEP_LANGUAGES]


def stt_label(stt: SpeechToText, settings: Settings) -> str:
    if stt.name == "faster_whisper":
        return f"faster_whisper_{settings.whisper_model_size}"
    return stt.name


async def transcribe(stt: SpeechToText, pcm: np.ndarray, language: str) -> tuple[str, float]:
    t = perf_counter()
    text = (await stt.transcribe(pcm, SAMPLE_RATE, language)).text
    return text, round((perf_counter() - t) * 1000, 1)


async def run(stt_names: list[str], limit: int | None) -> None:
    stts: list[tuple[str, SpeechToText]] = []
    for name in stt_names:
        settings = Settings(stt_provider=name)
        stt = build_stt(settings)
        if stt is None:
            print(f"skipping {name}: not configured (see the warning above)")
            continue
        stts.append((stt_label(stt, settings), stt))
    if not stts:
        raise SystemExit("no STT provider available")

    noises = {env: load_audio(f"noise/{env}.wav") for env in NOISE_ENVS}
    clips = load_clips()[:limit] if limit else load_clips()
    RESULTS.mkdir(exist_ok=True)
    done: set[tuple[str, ...]] = set()
    if ASR_CSV.exists():
        with open(ASR_CSV, encoding="utf-8", newline="") as f:
            done = {tuple(r[k] for k in KEY) for r in csv.DictReader(f)}
    new_file = not ASR_CSV.exists()

    with open(ASR_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new_file:
            writer.writeheader()
        for i, clip in enumerate(clips, 1):
            path = clip["path"]
            clean = load_audio(path)
            conds = conditions(path, noises)
            env = clip_env(path)
            ran = 0
            for cond, noise_name, lang in jobs(clip, list(conds)):
                todo = [(lb, s) for lb, s in stts if (path, cond, noise_name, lb, lang) not in done]
                if not todo:
                    continue
                pcm = conds[cond](clean)
                t = perf_counter()
                pcm = await NOISE[noise_name]().process(pcm, SAMPLE_RATE)
                noise_ms = round((perf_counter() - t) * 1000, 1)
                # Both providers at once: the cloud call overlaps the local CPU run.
                results = await asyncio.gather(
                    *(transcribe(s, pcm, lang) for _, s in todo), return_exceptions=True
                )
                for (label, _), res in zip(todo, results, strict=True):
                    if isinstance(res, ProviderError):  # not cached: retried next run
                        print(f"  {label} failed on {path} {cond}: {res}")
                        continue
                    if isinstance(res, BaseException):
                        raise res
                    text, stt_ms = res
                    row = {
                        "path": path,
                        "condition": cond,
                        "noise": noise_name,
                        "stt": label,
                        "language": lang,
                        "dataset": clip["dataset"],
                        "speaker_id": clip["speaker_id"],
                        "env": env if "snr" in cond else "",
                        "reference": clip["reference"],
                        "hypothesis": text,
                        **asdict(score(clip["reference"], text)),
                        "audio_s": round(clean.size / SAMPLE_RATE, 2),
                        "noise_ms": noise_ms,
                        "stt_ms": stt_ms,
                    }
                    writer.writerow(row)
                    ran += 1
                f.flush()
            print(f"[{i}/{len(clips)}] {path}: {ran} new transcriptions")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stt", default="elevenlabs,faster_whisper")
    p.add_argument("--limit", type=int, help="only the first N clips (smoke test)")
    args = p.parse_args()
    asyncio.run(run(args.stt.split(","), args.limit))


if __name__ == "__main__":
    main()
