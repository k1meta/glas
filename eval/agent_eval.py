"""Agent eval: scripted calls from scenarios.toml, judged by the final database state.

Text mode sends each caller turn straight to the agent. Voice mode (scenarios marked
`voice = true`) speaks each turn with the TTS provider, adds cafe noise at 10 dB SNR, runs
the noise suppressor and STT, and gives the agent what STT heard: the same path a real
call takes, so recognition errors compound into agent errors. The receptionist's reply
isn't synthesized in voice mode (FakeTTS): only what the agent does is judged here.

The clock is pinned (see scenarios.toml) and each run gets a fresh DB. Every scenario runs
`--runs` times, since the LLM isn't deterministic.

Writes eval/results/agent.csv (one row per run) and agent_transcripts.jsonl (every turn,
for reading what failed). A full run overwrites both; --only replaces just the rows of the
scenarios (and modes) it re-runs.

Run: uv run python -m eval.agent_eval [--runs 3] [--mode text,voice] [--only id,...]
"""

import argparse
import asyncio
import csv
import json
import re
import sqlite3
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from app.agent.loop import new_session, run_turn
from app.agent.normalize import speak
from app.agent.voice import run_voice_turn
from app.audio import SAMPLE_RATE, pcm16_to_float, resample
from app.config import Settings
from app.db import Database
from app.providers.base import LLM, NoiseSuppressor, SpeechToText, TextToSpeech
from app.providers.fake_audio import FakeTTS
from app.providers.registry import NOISE, build_llm, build_stt, build_tts
from app.seed import SERVICES
from eval.asr import RESULTS, load_audio, seed
from eval.degrade import mix_at_snr
from eval.textnorm import normalize

SCENARIOS = Path(__file__).parent / "scenarios.toml"
NOW = datetime(2026, 12, 14, 9, 0)  # Monday, clinic open; see scenarios.toml
VOICE_SNR_DB = 10
DURATION = {sid: minutes for sid, _, minutes, _ in SERVICES}
REF = re.compile(r"OSM[- ]?([A-Z0-9]{4})")


@contextmanager
def pinned_clock() -> Iterator[None]:
    """Tools and the DB read the clock through now_local(); the prompt gets NOW directly.

    Wrap the whole batch, not each call: patches entered and exited by concurrent tasks
    would restore the real clock while other calls are still running."""
    with (
        patch("app.db.now_local", return_value=NOW),
        patch("app.agent.tools.now_local", return_value=NOW),
    ):
        yield


def load_scenarios() -> list[dict[str, Any]]:
    return tomllib.loads(SCENARIOS.read_text(encoding="utf-8"))["scenario"]


def insert_setup(db: Database, rows: list[dict[str, Any]]) -> None:
    # Straight SQL: Database.book() draws a random ref, and callers must quote a known one.
    with closing(sqlite3.connect(db.path)) as conn, conn:
        for r in rows:
            start = datetime.fromisoformat(r["start"])
            end = start + timedelta(minutes=DURATION[r["service_id"]])
            conn.execute(
                "INSERT INTO appointments (ref, service_id, patient_name, phone, start_at, "
                "end_at, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'booked', ?)",
                (r["ref"], r["service_id"], r["name"], r["phone"], r["start"],
                 end.strftime("%Y-%m-%dT%H:%M"), "2026-12-01T12:00"),
            )  # fmt: skip


def db_rows(db: Database) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(db.path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM appointments")]


def matches(row: dict[str, Any], exp: dict[str, Any]) -> bool:
    same = (row["service_id"], row["start_at"], row["phone"]) == (
        exp["service_id"], exp["start"], exp["phone"],
    )  # fmt: skip
    # Names compared without case or diacritics: "Cenanovic" for "Ćenanović" is still them.
    name = normalize(row["patient_name"], False) == normalize(exp.get("name", ""), False)
    return same and ("name" not in exp or name)


def judge(
    scenario: dict[str, Any], rows: list[dict[str, Any]], tools: list[str]
) -> tuple[bool, int, str]:
    """(success, wrong bookings, failure reason). A wrong booking is a booked row the agent
    wrote that the scenario doesn't expect: the wrong time, service, phone or patient, or a
    duplicate. A setup row left untouched (a cancel that didn't happen) is a failure, but
    not a wrong booking: the agent didn't write anything false."""
    booked = [r for r in rows if r["status"] == "booked"]
    reasons = []
    for exp in scenario.get("expect", []):
        match = next((r for r in booked if matches(r, exp)), None)
        if match is None:
            reasons.append(f"missing {exp['start']} service {exp['service_id']}")
        else:
            booked.remove(match)
    setup = {(s["ref"], s["start"]) for s in scenario.get("setup", [])}
    untouched = [r for r in booked if (r["ref"], r["start_at"]) in setup]
    wrong = [r for r in booked if r not in untouched]
    reasons += [f"{r['ref']} still booked" for r in untouched]
    reasons += [
        f"unexpected booking {r['start_at']} service {r['service_id']} "
        f"for {r['patient_name']!r}, {r['phone']}"
        for r in wrong
    ]
    reasons += [f"tool {t} not called" for t in scenario.get("expect_tools", []) if t not in tools]
    reasons += [f"tool {t} called" for t in scenario.get("forbid_tools", []) if t in tools]
    return not reasons, len(wrong), "; ".join(reasons)


class VoicePath:
    """Caller audio for voice mode: TTS once per text (cached), then noise per run."""

    def __init__(
        self, tts: TextToSpeech, stt: SpeechToText, noise: NoiseSuppressor, language: str
    ) -> None:
        self.tts, self.stt, self.noise, self.language = tts, stt, noise, language
        self.cache: dict[str, np.ndarray] = {}
        self.cafe = load_audio("noise/cafe.wav")

    async def caller_audio(self, text: str, run: int) -> np.ndarray:
        if text not in self.cache:
            # speak(): the caller TTS must read "061 123 456" digit by digit in Bosnian too.
            pcm16 = b"".join([c async for c in self.tts.synthesize(speak(text))])
            pcm = resample(pcm16_to_float(pcm16), self.tts.sample_rate, SAMPLE_RATE)
            # Half a second of silence each side, like a real turn cut by the VAD.
            pad = np.zeros(SAMPLE_RATE // 2, np.float32)
            self.cache[text] = np.concatenate([pad, pcm, pad])
        rng = np.random.default_rng(seed(text, str(run)))
        return mix_at_snr(self.cache[text], self.cafe, VOICE_SNR_DB, rng)


async def run_scenario(
    scenario: dict[str, Any], llm: LLM, run: int, voice: VoicePath | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One scripted call. Returns the result row and the turn log."""
    log: list[dict[str, Any]] = []
    tools: list[str] = []
    replies: list[str] = []
    per_turn: list[bool] = []
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(str(Path(tmp) / "eval.db"))
        await db.init()
        insert_setup(db, scenario.get("setup", []))
        session = await new_session(db, now=NOW)
        for text in scenario["turns"]:
            if session.ended:
                break
            if voice is None:
                turn, heard = await run_turn(session, text, llm, db), text
            else:
                result = await run_voice_turn(
                    session, await voice.caller_audio(text, run), language=voice.language,
                    noise=voice.noise, stt=voice.stt, llm=llm, tts=FakeTTS(), db=db,
                )  # fmt: skip
                turn, heard = result.turn, result.transcript
            tools += [c.name for c in turn.tool_calls]
            replies.append(turn.reply)
            calls = [c.model_dump() for c in turn.tool_calls]
            log.append({"caller": text, "heard": heard, "tools": calls, "reply": turn.reply})
            per_turn.append(judge(scenario, db_rows(db), tools)[0])
        rows = db_rows(db)

    success, wrong, reason = judge(scenario, rows, tools)
    refs = {r["ref"] for r in rows}
    # A reference spoken to the caller that isn't in the DB: either a claimed booking that
    # doesn't exist, or a misheard reference read back while asking. The transcript tells which.
    unknown = sum(f"OSM-{m}" not in refs for reply in replies for m in REF.findall(reply))
    # Turns until the DB reached the expected state for good (blank if it never did).
    stable = next((i for i in range(len(per_turn)) if all(per_turn[i:])), None)
    row = {
        "scenario": scenario["id"],
        "kind": scenario["kind"],
        "mode": "text" if voice is None else "voice",
        "run": run,
        "success": int(success),
        "wrong_bookings": wrong,
        "unknown_refs": unknown,
        "turns": len(log),
        "turns_to_success": "" if stable is None else stable + 1,
        "tool_calls": len(tools),
        "reason": reason,
    }
    return row, log


async def run(modes: list[str], runs: int, only: set[str] | None, noise_name: str) -> None:
    scenarios = [s for s in load_scenarios() if only is None or s["id"] in only]
    settings = Settings()
    llm = build_llm(settings)
    if llm is None:
        raise SystemExit("LLM not configured (ANTHROPIC_API_KEY)")
    voice = None
    if "voice" in modes:
        stt, tts = build_stt(settings), build_tts(settings)
        if stt is None or tts is None:
            raise SystemExit("voice mode needs STT and TTS configured")
        voice = VoicePath(tts, stt, NOISE[noise_name](), settings.stt_language)

    # A few calls at once: each is mostly waiting on the LLM.
    sem = asyncio.Semaphore(4)

    async def one(sc: dict[str, Any], r: int, v: VoicePath | None) -> tuple[dict, list]:
        async with sem:
            return await run_scenario(sc, llm, r, v)

    jobs = [one(sc, r, None) for sc in scenarios for r in range(runs)] if "text" in modes else []
    if voice is not None:
        jobs += [one(sc, r, voice) for sc in scenarios if sc.get("voice") for r in range(runs)]
    with pinned_clock():
        results = await asyncio.gather(*jobs)

    RESULTS.mkdir(exist_ok=True)
    rows = [{**row, "llm": settings.llm_model} for row, _ in results]
    records = [{**row, "log": log} for row, log in results]
    old_rows: list[dict[str, Any]] = []
    old_records: list[dict[str, Any]] = []
    csv_path, jsonl_path = RESULTS / "agent.csv", RESULTS / "agent_transcripts.jsonl"
    if only is not None and csv_path.exists() and jsonl_path.exists():
        # --only re-runs a few scenarios and keeps every other result, so the report
        # stays complete without paying for the whole eval again.
        def kept(r: dict[str, Any]) -> bool:
            return not (r["scenario"] in only and r["mode"] in modes)

        with open(csv_path, encoding="utf-8", newline="") as f:
            old_rows = [r for r in csv.DictReader(f) if kept(r)]
        with open(jsonl_path, encoding="utf-8") as f:
            old_records = [r for r in map(json.loads, f) if kept(r)]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(old_rows + rows)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in old_records + records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for mode in ("text", "voice"):
        rs = [r for r in rows if r["mode"] == mode]
        if rs:
            ok = sum(r["success"] for r in rs)
            wrong = sum(r["wrong_bookings"] for r in rs)
            print(f"{mode}: {ok}/{len(rs)} succeeded, {wrong} wrong bookings")
    for r in rows:
        if not r["success"]:
            print(f"  FAIL {r['mode']} {r['scenario']} run {r['run']}: {r['reason']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--mode", default="text,voice")
    p.add_argument("--only", help="comma-separated scenario ids")
    p.add_argument("--noise", default="passthrough", choices=list(NOISE))
    args = p.parse_args()
    # Windows pipes default to cp1252, which can't print names like "Ćenanović".
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    only = set(args.only.split(",")) if args.only else None
    asyncio.run(run(args.mode.split(","), args.runs, only, args.noise))


if __name__ == "__main__":
    main()
