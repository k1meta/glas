"""Regenerate every number and chart in REPORT.md.

Order: prepare recordings -> fetch open data -> ASR matrix -> latency -> agent scenarios
-> report. The ASR step is resumable (it skips rows already in eval/results/asr.csv), so a
re-run after adding recordings only transcribes the new clips.

Run: uv run python -m eval.run_all [--limit N] [--skip-cloud]
  --limit N      first N clips only (a quick smoke run)
  --skip-cloud   local faster-whisper only: no ElevenLabs or Anthropic calls, so no cost
"""

import argparse
import asyncio

from eval import agent_eval, asr, fetch_data, latency, make_report, prepare


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--limit", type=int)
    p.add_argument("--skip-cloud", action="store_true")
    args = p.parse_args()

    prepare.main()
    fetch_data.main()
    stts = ["faster_whisper"] if args.skip_cloud else ["elevenlabs", "faster_whisper"]
    asyncio.run(asr.run(stts, args.limit))
    if args.skip_cloud:
        # The end-to-end benchmark and the agent need the LLM and TTS: offline, only the
        # noise RTF runs.
        clips = [c for c in asr.load_clips() if c["dataset"] == "bs"][: args.limit]
        asyncio.run(latency.noise_rtf(clips))
    else:
        asyncio.run(latency.run(stts, runs=20, limit=args.limit))
        asyncio.run(agent_eval.run(["text", "voice"], runs=3, only=None, noise_name="passthrough"))
    make_report.main()


if __name__ == "__main__":
    main()
