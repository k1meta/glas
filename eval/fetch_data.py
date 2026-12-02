"""Download the open data the eval needs into eval/data/ (git-ignored; re-run to restore).

DEMAND noise (Thiemann, Ito, Vincent 2013; Zenodo record 1227121, CC BY 4.0): one
16 kHz channel of four environments a caller might phone from. The DEMAND 16 kHz set has no
"cafe" zip (SCAFE is 48 kHz only), so the cafeteria recording stands in for it.

ParlaSpeech-HR 2.0 (CC BY-SA 4.0, http://hdl.handle.net/11356/1914) and ParlaSpeech-RS 1.0
(CC BY 4.0): Croatian and Serbian parliament speech, an out-of-domain reference for the
Bosnian set. 50 utterances each, at seeded random positions, through the Hugging Face
rows API, so no 400 MB parquet shard has to be downloaded for 50 clips.

Run: uv run python -m eval.fetch_data
"""

import csv
import io
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np

from eval.prepare import convert

DATA = Path(__file__).parent / "data"
NOISE_DIR = DATA / "noise"
DEMAND_URL = "https://zenodo.org/api/records/1227121/files/{env}_16k.zip/content"
# Our name -> DEMAND environment.
NOISE_ENVS = {"cafe": "PCAFETER", "street": "STRAFFIC", "car": "TCAR", "office": "OOFFICE"}


def fetch_demand() -> None:
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    for name, env in NOISE_ENVS.items():
        dst = NOISE_DIR / f"{name}.wav"
        if dst.exists():
            continue
        print(f"downloading DEMAND {env} (~100 MB)")
        # ponytail: whole zip in memory (~130 MB max); stream to disk if that ever matters.
        resp = httpx.get(DEMAND_URL.format(env=env), follow_redirects=True, timeout=600)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            # 16 microphones of the same scene; one channel is a mono recording.
            dst.write_bytes(z.read(f"{env}/ch01.wav"))
        print(f"wrote {dst.relative_to(DATA)}")


OOD_DIR = DATA / "ood"
OOD_CLIPS = 50
# Rows come in blocks of consecutive utterances (one block = one stretch of one session):
# few API calls (the rows API rate-limits), still several sessions and speakers.
OOD_BLOCKS, BLOCK_ROWS = 5, 20
ROWS_URL = "https://datasets-server.huggingface.co/rows"
# Hugging Face dataset -> (our dataset label, number of rows, from the dataset card).
PARLASPEECH = {
    "classla/ParlaSpeech-HR": ("hr", 867_581),
    "classla/ParlaSpeech-RS": ("sr", 277_764),
}
MAX_CLIP_S = 15  # one caller turn is short; skip long parliamentary monologues


def get(client: httpx.Client, url: str, **params: object) -> httpx.Response:
    for wait_s in (5, 15, 45, 0):  # back off on 429 Too Many Requests
        resp = client.get(url, params=params or None)
        if resp.status_code != 429 or not wait_s:
            return resp.raise_for_status()
        time.sleep(wait_s)
    raise AssertionError("unreachable")


def fetch_parlaspeech() -> None:
    manifest = OOD_DIR / "manifest.csv"
    if manifest.exists():
        return
    rows = []
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for dataset, (label, n_rows) in PARLASPEECH.items():
            (OOD_DIR / label).mkdir(parents=True, exist_ok=True)
            starts = np.random.default_rng(0).choice(n_rows - BLOCK_ROWS, OOD_BLOCKS, replace=False)
            per_block = OOD_CLIPS // OOD_BLOCKS
            for start in starts:
                block = get(
                    client, ROWS_URL, dataset=dataset, config="default", split="train",
                    offset=int(start), length=BLOCK_ROWS,
                ).json()["rows"]  # fmt: skip
                short = [r["row"] for r in block if r["row"]["audio_length"] <= MAX_CLIP_S]
                for row in short[:per_block]:
                    flac = OOD_DIR / label / f"{label}_{len(rows):03d}.flac"
                    # The audio URL is signed and expires, so it is fetched right away.
                    flac.write_bytes(get(client, row["audio"][0]["src"]).content)
                    wav = convert(flac)
                    flac.unlink()
                    rows.append(
                        {
                            "path": wav.relative_to(DATA).as_posix(),
                            "reference": row["text"],  # Latin script for RS too
                            "speaker_id": row["speaker_name"],
                            "device": "parliament",
                            "dataset": label,
                        }
                    )
            print(f"ParlaSpeech {label}: {sum(r['dataset'] == label for r in rows)} clips")
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["path", "reference", "speaker_id", "device", "dataset"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    fetch_demand()
    fetch_parlaspeech()


if __name__ == "__main__":
    main()
