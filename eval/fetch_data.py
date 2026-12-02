"""Download the open data the eval needs into eval/data/ (git-ignored; re-run to restore).

DEMAND noise (Thiemann, Ito, Vincent 2013; Zenodo record 1227121, CC BY 4.0): one
16 kHz channel of four environments a caller might phone from. The DEMAND 16 kHz set has no
"cafe" zip (SCAFE is 48 kHz only), so the cafeteria recording stands in for it.

Run: uv run python -m eval.fetch_data
"""

import io
import zipfile
from pathlib import Path

import httpx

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


def main() -> None:
    fetch_demand()


if __name__ == "__main__":
    main()
