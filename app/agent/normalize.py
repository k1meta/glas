"""Turn the agent's reply into text a TTS voice reads correctly in Bosnian.

The system prompt already asks the model to write numbers out; this is the safety net for
when it doesn't ("14:30", "80 KM", "OSM-7K3P", "061 123 456"). Applied only to what is
spoken; the API still returns the original reply text.

ponytail: masculine cardinals and genitive ordinals ("petnaestog decembra") only, which
fits times, prices and dates. Add gender/case agreement if TTS output sounds wrong.
"""

import re
from collections.abc import Callable

ONES = [
    "nula", "jedan", "dva", "tri", "četiri", "pet", "šest", "sedam", "osam", "devet",
    "deset", "jedanaest", "dvanaest", "trinaest", "četrnaest", "petnaest", "šesnaest",
    "sedamnaest", "osamnaest", "devetnaest",
]  # fmt: skip
TENS = [
    "", "", "dvadeset", "trideset", "četrdeset", "pedeset", "šezdeset", "sedamdeset",
    "osamdeset", "devedeset",
]  # fmt: skip
HUNDREDS = [
    "", "sto", "dvjesto", "tristo", "četiristo", "petsto", "šeststo", "sedamsto", "osamsto",
    "devetsto",
]  # fmt: skip
# Only the irregular ones; the rest are the cardinal + "og" (petnaest -> petnaestog).
ORDINAL_GEN = {1: "prvog", 2: "drugog", 3: "trećeg", 4: "četvrtog", 7: "sedmog", 8: "osmog"}
MONTHS_GEN = [
    "januara", "februara", "marta", "aprila", "maja", "juna", "jula", "augusta",
    "septembra", "oktobra", "novembra", "decembra",
]  # fmt: skip
# Bosnian letter names, for spelling booking references.
LETTERS = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "ef", "G": "ge", "H": "ha",
    "J": "je", "K": "ka", "L": "el", "M": "em", "N": "en", "P": "pe", "R": "er", "S": "es",
    "T": "te", "U": "u", "V": "ve", "Z": "ze",
}  # fmt: skip


def cardinal(n: int) -> str:
    """0..9999 in words: 1234 -> 'hiljadu dvjesto trideset četiri'."""
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, rest = divmod(n, 10)
        return TENS[tens] + (f" {ONES[rest]}" if rest else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return HUNDREDS[hundreds] + (f" {cardinal(rest)}" if rest else "")
    thousands, rest = divmod(n, 1000)
    words = {1: "hiljadu", 2: "dvije hiljade", 3: "tri hiljade", 4: "četiri hiljade"}.get(
        thousands, f"{cardinal(thousands)} hiljada"
    )
    return words + (f" {cardinal(rest)}" if rest else "")


def ordinal_gen(n: int) -> str:
    """Day of month, genitive: 15 -> 'petnaestog', 21 -> 'dvadeset prvog'."""
    if n < 20:
        return ORDINAL_GEN.get(n, ONES[n] + "og")
    tens, rest = divmod(n, 10)
    return TENS[tens] + (f" {ordinal_gen(rest)}" if rest else "og")


def marka(n: int) -> str:
    """'80 KM' -> 'osamdeset maraka'. The noun is feminine: jedna marka, dvije marke."""
    words = cardinal(n)
    words = re.sub(r"\bjedan$", "jedna", re.sub(r"\bdva$", "dvije", words))
    if n % 10 == 1 and n % 100 != 11:
        return f"{words} marka"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{words} marke"
    return f"{words} maraka"


def digits(s: str) -> str:
    """'+387 61 123' -> 'plus tri osam sedam, šest jedan, jedan dva tri'."""
    out: list[str] = []
    for ch in s:
        if ch.isdigit():
            out.append(ONES[int(ch)])
        elif ch == "+":
            out.append("plus")
        elif out and not out[-1].endswith(","):
            out[-1] += ","  # a separator becomes a short pause
    return " ".join(out)


def _time(m: re.Match[str]) -> str:
    hour, minute = int(m[1]), int(m[2])
    return cardinal(hour) + (f" i {cardinal(minute)}" if minute else "")


def _iso_date(m: re.Match[str]) -> str:
    spoken = f"{ordinal_gen(int(m[3]))} {MONTHS_GEN[int(m[2]) - 1]}"
    return spoken + (" u " if m[4] else "")


def _numeric_date(m: re.Match[str]) -> str:
    return f"{ordinal_gen(int(m[1]))} {MONTHS_GEN[int(m[2]) - 1]}"


def _ref(m: re.Match[str]) -> str:
    return "o es em, " + " ".join(LETTERS.get(c) or ONES[int(c)] for c in m[1])


def _number(m: re.Match[str]) -> str:
    n = int(m[0])
    return cardinal(n) if n < 10_000 else digits(m[0])


# "15. decembra" -> "petnaestog decembra": the month word is already there, in any case.
DAY_BEFORE_MONTH = re.compile(
    r"\b(\d{1,2})\.(?=\s*(?:jan|feb|mar|apr|maj|jun|jul|aug|avg|sep|okt|nov|dec))", re.IGNORECASE
)

# Order matters: specific shapes first, so "2026-12-15" isn't read as three numbers.
RULES: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(r"[*#]+"), ""),  # markdown leftovers
    (re.compile(r"\bOSM-?([A-Z0-9]{4})\b"), _ref),
    (re.compile(r"\b(\d{4})-(0[1-9]|1[0-2])-(\d{2})(T)?"), _iso_date),
    (re.compile(r"\b(\d{1,2})\.\s?(0?[1-9]|1[0-2])\.(?:\s?\d{4}\.?)?"), _numeric_date),
    (re.compile(r"(?:\+387|\b0)[\s/-]?\d{2}(?:[\s/-]?\d){5,7}\b"), lambda m: digits(m[0])),
    (re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b"), _time),
    (DAY_BEFORE_MONTH, lambda m: ordinal_gen(int(m[1]))),
    (re.compile(r"\b(\d+)\s?KM\b"), lambda m: marka(int(m[1]))),
    (re.compile(r"\b\d+\b"), _number),
]


def speak(text: str) -> str:
    for pattern, repl in RULES:
        text = pattern.sub(repl, text)
    return re.sub(r"\s{2,}", " ", text).strip()
