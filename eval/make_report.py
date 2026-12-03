"""eval/results/*.csv -> REPORT.md + PNG charts. No numbers are typed in by hand: every
figure in the report is computed here from the result files.

Run: uv run python -m eval.make_report
"""

import csv
from collections import defaultdict
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from app.providers.registry import NOISE  # noqa: E402
from eval.asr import RESULTS  # noqa: E402
from eval.textnorm import error_breakdown, normalize  # noqa: E402

ROOT = Path(__file__).parent.parent
REPORT = ROOT / "REPORT.md"
CONDITIONS = ["clean", "snr20", "snr10", "snr5", "snr0", "tel", "tel_snr10"]
COND_LABEL = {
    "clean": "clean", "snr20": "20 dB", "snr10": "10 dB", "snr5": "5 dB", "snr0": "0 dB",
    "tel": "phone line", "tel_snr10": "phone + 10 dB",
}  # fmt: skip
# Per-clip WER above this is a hallucination loop (e.g. "0800000…" for a 5-word prompt), not
# misrecognition: 10x more errors than reference words.
RUNAWAY_WER = 10.0
STAGES = ["noise_ms", "stt_ms", "agent_ms", "tts_first_byte_ms"]
# Validated categorical palette (dataviz reference, light mode, slots 1-4), one per method.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def load(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@cache
def ref_chars(reference: str, diacritics: bool) -> int:
    return len(normalize(reference, diacritics))


def corpus(rows: Iterable[dict[str, str]], metric: str = "wer") -> float | None:
    """Corpus-level rate: total errors / total reference length, not a mean of per-clip
    rates (which would let a 3-word clip weigh as much as a 15-word one)."""
    errors = total = 0.0
    for r in rows:
        if metric.startswith("wer"):
            n = int(r["ref_words"])
        else:
            n = ref_chars(r["reference"], not metric.endswith("nodia"))
        errors += float(r[metric]) * n
        total += n
    return errors / total if total else None


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def where(rows: list[dict[str, str]], **kw: str) -> list[dict[str, str]]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# --- ASR ---------------------------------------------------------------------------------


def asr_section(rows: list[dict[str, str]]) -> tuple[list[str], dict[tuple[str, str], float]]:
    out: list[str] = []
    bs = where(rows, dataset="bs", language="bs")
    stts = sorted({r["stt"] for r in rows})
    n_clips = len({r["path"] for r in bs})
    speakers = sorted({r["speaker_id"] for r in bs})
    out.append(
        f"Test set: {n_clips} Bosnian clips from {len(speakers)} speaker(s) "
        f"({', '.join(speakers)}), read from `eval/data/prompts_bs.txt`."
    )

    # Headline: clean, no suppression, plus the out-of-domain parliament speech.
    head = []
    for stt in stts:
        clean = where(bs, stt=stt, condition="clean", noise="passthrough")
        cells = [
            stt,
            pct(corpus(clean)),
            pct(corpus(clean, "wer_nodia")),
            pct(corpus(clean, "cer")),
        ]
        for ds in ("hr", "sr"):
            cells.append(pct(corpus(where(rows, stt=stt, dataset=ds))))
        head.append(cells)
    out += [
        "\n### Q1. How accurate is speech-to-text on Bosnian clinic speech?\n",
        table(
            ["STT", "WER", "WER, no diacritics", "CER", "WER ParlaSpeech-HR", "WER ParlaSpeech-RS"],
            head,
        ),
        "\nClean audio, no noise suppression, `language=bs`. *No diacritics* scores č/ć, š, ž, "
        "đ as c, s, z, dj on both sides: the gap to plain WER is the share of errors that are "
        "only diacritics. ParlaSpeech columns are out-of-domain Croatian/Serbian parliament "
        "speech, also transcribed with `language=bs`.",
    ]

    # Error kinds.
    for stt in stts:
        clean = where(bs, stt=stt, condition="clean", noise="passthrough")
        if not clean:
            continue
        classes, subs = error_breakdown([(r["reference"], r["hypothesis"]) for r in clean])
        rows_ = [
            [k, str(n), pct(e / n if n else None)]
            for k, (e, n) in sorted(classes.items(), key=lambda kv: -kv[1][1])
        ]
        out += [
            f"\nErrors by word kind, **{stt}** (clean):\n",
            table(["kind", "words", "error rate"], rows_),
        ]
        top = [[f"{a} → {b}", str(c)] for (a, b), c in subs.most_common(10)]
        if top:
            out += ["\nMost common substitutions:\n", table(["reference → heard", "count"], top)]

    # Noise x condition matrix.
    out.append("\n### Q2. Does noise suppression help or hurt WER?\n")
    matrix: dict[tuple[str, str], float] = {}
    for stt in stts:
        body, notes = [], []
        for cond in CONDITIONS:
            vals = {n: corpus(where(bs, stt=stt, condition=cond, noise=n)) for n in NOISE}
            best = min((v for v in vals.values() if v is not None), default=None)
            cells = [COND_LABEL[cond]]
            for n, v in vals.items():
                cell = f"**{pct(v)}**" if v is not None and v == best else pct(v)
                # Kept in the number (it's what a caller would get), but flagged: one looping
                # output can add more errors than the other 149 clips together.
                clips = where(bs, stt=stt, condition=cond, noise=n)
                runaway = [r for r in clips if float(r["wer"]) > RUNAWAY_WER]
                if runaway:
                    cell += f" †{len(notes) + 1}"
                    rest = [r for r in clips if r not in runaway]
                    r = runaway[0]
                    notes.append(
                        f"†{len(notes) + 1} {len(runaway)} runaway output(s): "
                        f"`{Path(r['path']).stem}` ({r['ref_words']} words) came back as a "
                        f"{len(r['hypothesis'])}-character loop (`{r['hypothesis'][:12]}…`). "
                        f"Without it: {pct(corpus(rest))}."
                    )
                cells.append(cell)
            body.append(cells)
        for n in NOISE:
            vals = [corpus(where(bs, stt=stt, condition=c, noise=n)) for c in CONDITIONS]
            if all(v is not None for v in vals):
                matrix[(stt, n)] = mean(vals)  # type: ignore[arg-type]
        out += [f"\nWER, **{stt}** (best per row in bold):\n", table(["condition", *NOISE], body)]
        out += ["\n" + "\n".join(notes)] if notes else []
        chart = wer_chart(bs, stt)
        if chart:
            out.append(f"\n![WER vs SNR, {stt}]({chart})")
        verdicts = []
        for n in list(NOISE)[1:]:
            d = []
            for c in CONDITIONS:
                a = corpus(where(bs, stt=stt, condition=c, noise=n))
                b = corpus(where(bs, stt=stt, condition=c, noise="passthrough"))
                if a is not None and b is not None:
                    d.append((c, a - b))
            if d:
                helped = [COND_LABEL[c] for c, x in d if x < -0.005]
                hurt = [COND_LABEL[c] for c, x in d if x > 0.005]
                verdicts.append(
                    f"- **{n}**: mean change {mean(x for _, x in d) * 100:+.1f} points vs no "
                    f"suppression; helped at {', '.join(helped) or 'none'}; "
                    f"hurt at {', '.join(hurt) or 'none'} (±0.5 point counts as no change)."
                )
        out += [f"\nVerdict per method, **{stt}**:\n", *verdicts]

    # Telephony.
    tel = []
    for stt in stts:
        v = {
            c: corpus(where(bs, stt=stt, condition=c, noise="passthrough"))
            for c in ("clean", "tel", "snr10", "tel_snr10")
        }
        tel.append([stt, *(pct(x) for x in v.values())])
    out += [
        "\n### Q3. What does telephony degradation cost?\n",
        table(["STT", "clean", "phone line", "10 dB noise", "phone + 10 dB"], tel),
        "\nPhone line = 8 kHz, 300–3400 Hz band-pass, G.711 μ-law, back to 16 kHz. No suppression.",
    ]

    # Language sweep.
    sweep = []
    for stt in stts:
        cells = [stt]
        for lang in ("bs", "hr", "sr", "auto"):
            cells.append(
                pct(
                    corpus(
                        where(
                            rows,
                            dataset="bs",
                            stt=stt,
                            condition="clean",
                            noise="passthrough",
                            language=lang,
                        )
                    )
                )
            )
        sweep.append(cells)
    out += [
        "\nLanguage code on the clean Bosnian set (no suppression):\n",
        table(["STT", "bs", "hr", "sr", "auto"], sweep),
    ]

    # Speakers.
    if len(speakers) > 1:
        per = [
            [
                s,
                *(
                    pct(
                        corpus(
                            where(bs, stt=t, speaker_id=s, condition="clean", noise="passthrough")
                        )
                    )
                    for t in stts
                ),
            ]
            for s in speakers
        ]
        out += ["\nWER per speaker (clean):\n", table(["speaker", *stts], per)]
    return out, matrix


def spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so tied lines don't print their names on top of each other."""
    order = sorted(range(len(ys)), key=lambda k: ys[k])
    out = list(ys)
    for a, b in zip(order, order[1:], strict=False):
        out[b] = max(out[b], out[a] + gap)
    return out


def wer_chart(bs: list[dict[str, str]], stt: str) -> str | None:
    snr_conds = ["clean", "snr20", "snr10", "snr5", "snr0"]
    lines = {}
    for n in NOISE:
        ys = [corpus(where(bs, stt=stt, condition=c, noise=n)) for c in snr_conds]
        if all(y is not None for y in ys):
            lines[n] = [y * 100 for y in ys]  # type: ignore[operator]
    if not lines:
        return None
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    style(ax)
    top = max(max(v) for v in lines.values())
    ends = spread([v[-1] for v in lines.values()], gap=top * 0.06)
    for (n, ys), color, end in zip(lines.items(), SERIES, ends, strict=False):
        ax.plot(
            range(len(snr_conds)), ys, color=color, linewidth=2, marker="o", markersize=6, label=n
        )
        ax.annotate(n, (len(snr_conds) - 1, end), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_xticks(range(len(snr_conds)), [COND_LABEL[c] for c in snr_conds])
    ax.set_xlim(-0.2, len(snr_conds) - 0.2 + 1.0)  # room for the direct labels
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("WER (%)", color=INK_2)
    ax.set_title(f"WER vs background noise level, {stt}", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncols=4)
    name = f"wer_vs_snr_{stt}.png"
    fig.tight_layout()
    fig.savefig(RESULTS / name)
    plt.close(fig)
    return f"eval/results/{name}"


# --- Latency -----------------------------------------------------------------------------


def p(values: list[float], q: int) -> str:
    return f"{np.percentile(values, q) / 1000:.2f} s" if values else "–"


def latency_section(lat: list[dict[str, str]], rtf: list[dict[str, str]]) -> list[str]:
    out = ["\n### Q4. Where does latency go?\n"]
    if lat:
        configs = sorted({r["stt"] for r in lat})
        body = []
        for stt in configs:
            rs = where(lat, stt=stt)
            cols = [*STAGES, "first_audio_ms"]
            cells = [f"{stt} ({len(rs)} turns)"]
            cells += [
                f"{p([float(r[c]) for r in rs], 50)} / {p([float(r[c]) for r in rs], 95)}"
                for c in cols
            ]
            body.append(cells)
        out += [
            table(
                ["config", "noise", "STT", "agent (LLM + tools)", "TTS first byte", "first audio"],
                body,
            ),
            "\np50 / p95 per stage. *First audio* = end of the caller's audio to the first byte of "
            "reply audio, what a caller waits (excluding the VAD's end-of-speech silence, "
            "`VAD_SILENCE_MS`, which adds on top in a live call). Each turn is a fresh session.",
        ]
        chart = latency_chart(lat, configs)
        if chart:
            out.append(f"\n![Latency per stage]({chart})")
    if rtf:
        body = []
        for n in NOISE:
            vals = [float(r["rtf"]) for r in where(rtf, noise=n)]
            ms = [float(r["ms"]) for r in where(rtf, noise=n)]
            if vals:
                body.append(
                    [n, f"{mean(vals):.3f}", f"{np.percentile(vals, 95):.3f}", f"{mean(ms):.0f} ms"]
                )
        out += [
            "\nNoise suppression real-time factor (processing time / audio length; whole "
            "utterance processed after the caller stops speaking):\n",
            table(["method", "mean RTF", "p95 RTF", "mean time per clip"], body),
        ]
    return out


def latency_chart(lat: list[dict[str, str]], configs: list[str]) -> str | None:
    fig, ax = plt.subplots(figsize=(7, 1.6 + 0.6 * len(configs)), dpi=150)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    labels = ["noise suppression", "STT", "agent", "TTS first byte"]
    for i, stt in enumerate(configs):
        rs = where(lat, stt=stt)
        left = 0.0
        for color, stage, label in zip(SERIES, STAGES, labels, strict=True):
            w = float(np.percentile([float(r[stage]) for r in rs], 50)) / 1000
            # White edge = the 2px gap between stacked segments.
            ax.barh(i, w, left=left, color=color, edgecolor="white", linewidth=2, height=0.5,
                    label=label if i == 0 else None)  # fmt: skip
            left += w
        ax.annotate(f"{left:.2f} s", (left, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_yticks(range(len(configs)), configs)
    ax.set_title("Where the caller's wait goes (p50 per stage, seconds)", color=INK, fontsize=11,
                 loc="left")  # fmt: skip
    ax.legend(frameon=False, fontsize=9, ncols=4, loc="upper left", bbox_to_anchor=(0, -0.25))
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_stages.png")
    plt.close(fig)
    return "eval/results/latency_stages.png"


# --- Agent -------------------------------------------------------------------------------


def agent_section(rows: list[dict[str, str]]) -> list[str]:
    out = ["\n### Q5. How reliable is the agent, and what fails?\n"]
    if not rows:
        return [*out, "No agent results yet."]
    llm = rows[0]["llm"]
    body = []
    for mode in ("text", "voice"):
        rs = where(rows, mode=mode)
        if not rs:
            continue
        ok = sum(int(r["success"]) for r in rs)
        to_success = [int(r["turns_to_success"]) for r in rs if r["turns_to_success"]]
        body.append([
            mode, f"{ok}/{len(rs)} ({ok / len(rs) * 100:.0f}%)",
            str(sum(int(r["wrong_bookings"]) for r in rs)),
            str(sum(int(r["unknown_refs"]) for r in rs)),
            f"{mean(to_success):.1f}" if to_success else "–",
            f"{mean(int(r['tool_calls']) for r in rs):.1f}",
        ])  # fmt: skip
    scen = len({r["scenario"] for r in rows})
    runs = max(int(r["run"]) for r in rows) + 1
    out += [
        f"{scen} scripted scenarios, {runs} run(s) each, LLM `{llm}`. Judged on the final "
        "database state, not on what the agent said.\n",
        table(
            [
                "mode",
                "success",
                "wrong bookings",
                "refs not in DB",
                "turns to success",
                "tool calls / call",
            ],
            body,
        ),
        "\n*Wrong booking* = a booked row the agent wrote that the scenario doesn't expect "
        "(target: 0). *Refs not in DB* = booking references spoken to the caller that don't "
        "exist: a fabricated booking, or a misheard reference read back while asking (the "
        "transcripts tell which). Voice mode = caller turns spoken by TTS, cafe noise at "
        "10 dB, STT.",
    ]
    by_kind: dict[str, list[int]] = defaultdict(list)
    for r in where(rows, mode="text"):
        by_kind[r["kind"]].append(int(r["success"]))
    if by_kind:
        kinds = [[k, f"{sum(v)}/{len(v)}"] for k, v in sorted(by_kind.items())]
        out += ["\nText mode by scenario kind:\n", table(["kind", "success"], kinds)]
    fails = [r for r in rows if r["success"] == "0"]
    if fails:
        out += ["\nFailures (full turn logs in `eval/results/agent_transcripts.jsonl`):\n"]
        out += [f"- {r['mode']} `{r['scenario']}` run {r['run']}: {r['reason']}" for r in fails]
    return out


# --- Assembly ----------------------------------------------------------------------------


def recommendation(matrix: dict[tuple[str, str], float], lat: list[dict[str, str]]) -> list[str]:
    out = ["\n## Recommended configuration\n"]
    if not matrix:
        return [*out, "Not enough ASR results yet."]
    (stt, noise), wer = min(matrix.items(), key=lambda kv: kv[1])
    base = matrix.get((stt, "passthrough"))
    line = f"- Lowest WER averaged over all {len(CONDITIONS)} conditions: **{stt} + {noise}** "
    if noise == "passthrough":
        line += f"({pct(wer)}): no suppression method beat sending the audio as it is."
    else:
        line += f"({pct(wer)}; the same STT without suppression: {pct(base)})."
    out.append(line)
    first = [float(r["first_audio_ms"]) for r in where(lat, stt=stt)] if lat else []
    if first:
        out.append(f"- Its first-audio latency: p50 {p(first, 50)}, p95 {p(first, 95)}.")
    return out


def limitations(asr: list[dict[str, str]], agent: list[dict[str, str]]) -> list[str]:
    bs = where(asr, dataset="bs")
    speakers = {r["speaker_id"] for r in bs}
    clips = {r["path"] for r in bs}
    return [
        "\n## Limitations\n",
        f"- {len(clips)} Bosnian clips from {len(speakers)} speaker(s): a small test set. "
        "Differences of a point or two between methods are within noise.",
        "- Read speech from a script, not spontaneous calls; real callers hesitate and "
        "interrupt more.",
        "- Noise is mixed in digitally (DEMAND), and the phone line is simulated; a real "
        "network adds packet loss and echo.",
        f"- Agent scenarios are scripted ({len({r['scenario'] for r in agent})} of them): the "
        "caller doesn't adapt to what the receptionist asks.",
        '- Known failure mode: STT mishears a name ("Emin" as "Emil"), the agent reads it '
        "back, and the scripted caller confirms blindly, so the booking has the wrong name. A "
        "real caller would correct it; the fix would be spelling names back letter by letter.",
        "- Scenarios judge the database, not the words: a wrong spoken date that doesn't lead to "
        'a wrong booking (one run said "Monday the 15th" when Monday is the 14th) passes.',
    ]


# --- README headline ---------------------------------------------------------------------

README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def readme_block(
    asr: list[dict[str, str]],
    matrix: dict[tuple[str, str], float],
    lat: list[dict[str, str]],
    agent: list[dict[str, str]],
) -> list[str]:
    """The README's headline table: a few numbers from the same CSVs as the report."""
    rows: list[list[str]] = []
    bs = where(asr, dataset="bs", language="bs", noise="passthrough")
    clean = {stt: corpus(where(bs, stt=stt, condition="clean")) for stt in {r["stt"] for r in bs}}
    if clean:
        n_clips = len({r["path"] for r in bs})
        cells = ", ".join(f"{stt} {pct(w)}" for stt, w in sorted(clean.items(), key=lambda x: x[1]))
        rows.append([f"STT word error rate, clean Bosnian ({n_clips} clips)", cells])
        best = min(clean, key=lambda s: clean[s] or 1.0)
        tel = corpus(where(bs, stt=best, condition="tel"))
        rows.append(
            [f"Simulated phone line (8 kHz μ-law), {best}", f"{pct(clean[best])} → {pct(tel)}"]
        )
    if matrix:
        (stt, noise), wer = min(matrix.items(), key=lambda kv: kv[1])
        verdict = "none beat no suppression" if noise == "passthrough" else f"best: {noise}"
        rows.append([
            "Noise suppression (spectral, RNNoise, DeepFilterNet)",
            f"{verdict} (lowest mean WER over {len(CONDITIONS)} conditions: "
            f"{stt} + {noise}, {pct(wer)})",
        ])  # fmt: skip
        first = [float(r["first_audio_ms"]) for r in where(lat, stt=stt)]
        if first:
            rows.append([
                f"Wait for first reply audio, {stt}", f"p50 {p(first, 50)}, p95 {p(first, 95)}"
            ])  # fmt: skip
    for mode in ("text", "voice"):
        rs = where(agent, mode=mode)
        if rs:
            ok = sum(int(r["success"]) for r in rs)
            wrong = sum(int(r["wrong_bookings"]) for r in rs)
            rows.append(
                [f"Agent task success, {mode} mode", f"{ok}/{len(rs)}, {wrong} wrong booking(s)"]
            )
    return [
        table(["", "result"], rows),
        "\nFull numbers, charts and method: [REPORT.md](REPORT.md).",
    ]


def splice(text: str, block: str) -> str:
    """Replace what sits between the README markers; leave the text alone without them."""
    head, start, rest = text.partition(START)
    _, end, tail = rest.partition(END)
    if not (start and end):
        return text
    return f"{head}{START}\n{block}\n{END}{tail}"


def main() -> None:
    asr, lat = load("asr.csv"), load("latency.csv")
    rtf, agent = load("noise_rtf.csv"), load("agent.csv")
    parts = [
        "# Glas evaluation report\n",
        "Generated by `uv run python -m eval.run_all` (`eval/make_report.py`); every number "
        "comes from a CSV in `eval/results/`. Do not edit by hand.\n",
        "## Speech-to-text",
    ]
    matrix: dict[tuple[str, str], float] = {}
    if asr:
        asr_parts, matrix = asr_section(asr)
        parts += asr_parts
    parts += latency_section(lat, rtf)
    parts += agent_section(agent)
    parts += recommendation(matrix, lat)
    parts += limitations(asr, agent)
    parts += [
        "\n## Data and licenses\n",
        "- Noise: DEMAND (Thiemann, Ito, Vincent, 2013), Zenodo record 1227121, CC BY 4.0. "
        "Environments PCAFETER, STRAFFIC, TCAR, OOFFICE, channel 1, 16 kHz.",
        "- ParlaSpeech-HR 2.0 (CC BY-SA 4.0, http://hdl.handle.net/11356/1914) and "
        "ParlaSpeech-RS 1.0 (CC BY 4.0), CLASSLA via Hugging Face: 50 clips each.",
    ]
    REPORT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    readme = README.read_text(encoding="utf-8")
    block = "\n".join(readme_block(asr, matrix, lat, agent))
    if splice(readme, block) != readme:
        README.write_text(splice(readme, block), encoding="utf-8")
        print(f"updated {README.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
