"""Text normalization and error metrics for ASR scoring.

One normalizer for references and hypotheses, so WER counts recognition errors, not
formatting:
  1. Serbian Cyrillic -> Latin (Whisper sometimes answers "bs" audio in Cyrillic).
  2. Digits -> spoken words with the TTS normalizer `speak()`. References are written in
     words ("u deset i trideset"); Scribe writes "u 10:30". Same function the app uses
     to read numbers aloud, so the two can't drift apart. Times written with a dot
     ("10.30", "10. 30", the usual Bosnian spelling, which Whisper uses) become "10:30"
     first.
  3. Punctuation -> spaces ("check-up", "SMS-om", "0,6,1"), lowercase.
  4. Pure filler sounds (hm, ehm, ...) dropped from both sides: STT providers drop them on
     purpose. "ovaj" stays, since it is also an ordinary word ("this").
`strip_diacritics` is applied on top for the second score: č/ć, š, ž, đ errors are a
known Bosnian issue, so the report shows how much of WER they explain.
"""

import re
from collections import Counter
from dataclasses import dataclass

import jiwer

from app.agent.normalize import HUNDREDS, MONTHS_GEN, ONES, ORDINAL_GEN, TENS, speak

CYRILLIC = dict(
    zip(
        "абвгдђежзијклљмнњопрстћуфхцчџшАБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШ",
        "a b v g d đ e ž z i j k l lj m n nj o p r s t ć u f h c č dž š "
        "A B V G D Đ E Ž Z I J K L Lj M N Nj O P R S T Ć U F H C Č Dž Š".split(),
        strict=True,
    )
)
DIACRITICS = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj"})
FILLERS = {"hm", "hmm", "ehm", "mhm", "mm", "eh", "uh", "uhm", "um", "aa"}
# ponytail: spoken number forms from the TTS normalizer plus a few common extras; not a
# full Bosnian numeral grammar. It only sorts words into the "numbers" error class.
NUMBER_WORDS = (
    set(ONES + TENS + HUNDREDS + MONTHS_GEN)
    | set(ORDINAL_GEN.values())
    | {w + "og" for w in ONES + TENS}
    | {"dvije", "jedna", "jedno", "pola", "hiljadu", "prvi", "drugi", "treći", "četvrti"}
) - {""}


DOT_TIME = re.compile(r"\b([01]?\d|2[0-3])\.\s?([0-5]\d)\b(\.?)")


def _dot_time(m: re.Match[str]) -> str:
    """Turn "10.30" / "10. 30" into "10:30"; "15.12." stays a date (month <= 12, closing dot)."""
    if m[3] and int(m[2]) <= 12:
        return m[0]
    return f"{m[1]}:{m[2]}{m[3]}"


def to_latin(text: str) -> str:
    return "".join(CYRILLIC.get(ch, ch) for ch in text)


def words(text: str) -> list[str]:
    """Normalized tokens, case kept (the error analysis needs capitals to spot names)."""
    text = speak(DOT_TIME.sub(_dot_time, to_latin(text)))
    text = re.sub(r"[^\w\s]", " ", text)
    return [w for w in text.split() if w.lower() not in FILLERS]


def normalize(text: str, diacritics: bool = True) -> str:
    out = " ".join(words(text)).lower()
    return out if diacritics else out.translate(DIACRITICS)


@dataclass
class Score:
    wer: float
    cer: float
    wer_nodia: float  # diacritics stripped from both sides
    cer_nodia: float
    ref_words: int


def score(reference: str, hypothesis: str) -> Score:
    """Per-utterance scores. Corpus WER is computed from summed counts, not averaged."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_nd, hyp_nd = normalize(reference, False), normalize(hypothesis, False)
    return Score(
        wer=jiwer.wer(ref, hyp),
        cer=jiwer.cer(ref, hyp),
        wer_nodia=jiwer.wer(ref_nd, hyp_nd),
        cer_nodia=jiwer.cer(ref_nd, hyp_nd),
        ref_words=len(ref.split()),
    )


def word_class(word: str, index: int) -> str:
    """Bucket a reference word for error analysis: the error kinds brief §5.3 asks about."""
    low = word.lower()
    if low in NUMBER_WORDS:
        return "number"
    # Capitalized mid-sentence = a proper name (the prompts have one sentence each).
    if index > 0 and word[0].isupper():
        return "name"
    if any(ch in "čćšžđ" for ch in low):
        return "diacritic"
    return "other"


def error_breakdown(pairs: list[tuple[str, str]]) -> tuple[dict[str, tuple[int, int]], Counter]:
    """Over (reference, hypothesis) pairs: per word class (errors, total reference words),
    and the most common substitutions as (ref word, hyp word) counts."""
    by_class: dict[str, list[int]] = {}
    subs: Counter[tuple[str, str]] = Counter()
    for reference, hypothesis in pairs:
        ref_cased = words(reference)
        ref = [w.lower() for w in ref_cased]
        hyp = normalize(hypothesis).split()
        if not ref:
            continue
        wrong = [False] * len(ref)
        if hyp:
            out = jiwer.process_words(" ".join(ref), " ".join(hyp))
            for chunk in out.alignments[0]:
                if chunk.type in ("substitute", "delete"):
                    for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                        wrong[i] = True
                if chunk.type == "substitute":
                    for k in range(chunk.ref_end_idx - chunk.ref_start_idx):
                        subs[(ref[chunk.ref_start_idx + k], hyp[chunk.hyp_start_idx + k])] += 1
        else:
            wrong = [True] * len(ref)
        for i, (w, bad) in enumerate(zip(ref_cased, wrong, strict=True)):
            counts = by_class.setdefault(word_class(w, i), [0, 0])
            counts[0] += bad
            counts[1] += 1
    return {k: (v[0], v[1]) for k, v in by_class.items()}, subs
