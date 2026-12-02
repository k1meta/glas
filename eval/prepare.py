"""Turn phone recordings into the eval test set.

1. Converts every `audio/<speaker>/<speaker>_<id>.<ext>` that isn't WAV (m4a, mp3, ...) to
   16 kHz mono 16-bit WAV next to it, with ffmpeg. Existing WAVs are left alone.
2. Appends a row to `manifest.csv` for every WAV that isn't listed yet. The reference text
   comes from `prompts_bs.txt`, the device from `speakers.csv`. Rows already in the
   manifest are never rewritten, so a reference edited by hand (the speaker said something
   slightly different) survives a re-run.

Run: uv run python -m eval.prepare
"""

import csv
import re
import shutil
import subprocess
from pathlib import Path

DATA = Path(__file__).parent / "data"
AUDIO = DATA / "audio"
MANIFEST = DATA / "manifest.csv"
FIELDS = ["path", "reference", "speaker_id", "device"]
# <speaker>_<prompt id>, e.g. emin_p008. Anything else in the folder (replies, experiments)
# is ignored.
NAME = re.compile(r"^(?P<speaker>[a-z0-9]+)_(?P<id>p\d{3})$")
CONVERT = {".m4a", ".mp3", ".aac", ".ogg", ".opus", ".flac", ".amr", ".3gp", ".webm"}


def load_prompts() -> dict[str, str]:
    lines = (DATA / "prompts_bs.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split("|", 1) for line in lines if line.strip())


def load_devices() -> dict[str, str]:
    with open(DATA / "speakers.csv", encoding="utf-8", newline="") as f:
        return {row["speaker_id"]: row["device"] for row in csv.DictReader(f)}


def convert(src: Path) -> Path:
    dst = src.with_suffix(".wav")
    if not dst.exists():
        if shutil.which("ffmpeg") is None:
            raise SystemExit(f"ffmpeg not found; needed to convert {src.name}")
        # -ac 1 -ar 16000: mono 16 kHz, what every STT provider and suppressor gets.
        cmd = ["ffmpeg", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000"]
        subprocess.run([*cmd, "-c:a", "pcm_s16le", str(dst)], check=True)
        print(f"converted {src.relative_to(DATA)}")
    return dst


def main() -> None:
    prompts, devices = load_prompts(), load_devices()
    for src in sorted(AUDIO.glob("*/*")):
        if src.suffix.lower() in CONVERT and NAME.match(src.stem):
            convert(src)

    rows: list[dict[str, str]] = []
    if MANIFEST.exists():
        with open(MANIFEST, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    known = {r["path"] for r in rows}

    added = 0
    for wav in sorted(AUDIO.glob("*/*.wav")):
        m = NAME.match(wav.stem)
        path = wav.relative_to(DATA).as_posix()
        if m is None or path in known:
            continue
        speaker, pid = m["speaker"], m["id"]
        if speaker != wav.parent.name:
            raise SystemExit(f"{path}: file is in the wrong speaker folder")
        if pid not in prompts:
            raise SystemExit(f"{path}: {pid} is not in prompts_bs.txt")
        if speaker not in devices:
            raise SystemExit(f"{path}: add speaker {speaker!r} to speakers.csv first")
        ref, device = prompts[pid], devices[speaker]
        rows.append({"path": path, "reference": ref, "speaker_id": speaker, "device": device})
        added += 1

    rows.sort(key=lambda r: r["path"])
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest: {len(rows)} clips ({added} new)")


if __name__ == "__main__":
    main()
