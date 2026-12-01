import pytest

from app.agent.normalize import cardinal, marka, ordinal_gen, speak


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "nula"),
        (7, "sedam"),
        (14, "četrnaest"),
        (30, "trideset"),
        (45, "četrdeset pet"),
        (250, "dvjesto pedeset"),
        (1000, "hiljadu"),
        (2026, "dvije hiljade dvadeset šest"),
        (5300, "pet hiljada tristo"),
    ],
)
def test_cardinal(n: int, words: str) -> None:
    assert cardinal(n) == words


@pytest.mark.parametrize(
    ("n", "words"),
    [(1, "prvog"), (3, "trećeg"), (7, "sedmog"), (15, "petnaestog"), (20, "dvadesetog"),
     (21, "dvadeset prvog"), (31, "trideset prvog")],
)  # fmt: skip
def test_ordinal_gen(n: int, words: str) -> None:
    assert ordinal_gen(n) == words


@pytest.mark.parametrize(
    ("n", "words"),
    [(1, "jedna marka"), (2, "dvije marke"), (12, "dvanaest maraka"), (21, "dvadeset jedna marka"),
     (32, "trideset dvije marke"), (80, "osamdeset maraka")],
)  # fmt: skip
def test_marka(n: int, words: str) -> None:
    assert marka(n) == words


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("u 14:30", "u četrnaest i trideset"),
        ("u 9:00", "u devet"),
        ("u 08:05", "u osam i pet"),
        ("Plomba košta 80 KM.", "Plomba košta osamdeset maraka."),
        ("u utorak, 15. decembra", "u utorak, petnaestog decembra"),
        ("dana 15.12.2026.", "dana petnaestog decembra"),
        ("2026-12-15T14:30", "petnaestog decembra u četrnaest i trideset"),
        ("Broj je OSM-7K3P.", "Broj je o es em, sedam ka tri pe."),
        ("na 061 123 456", "na nula šest jedan, jedan dva tri, četiri pet šest"),
        ("+387 61 123 456", "plus tri osam sedam, šest jedan, jedan dva tri, četiri pet šest"),
        ("traje 30 minuta", "traje trideset minuta"),
        ("**Važno:** dođite", "Važno: dođite"),
        ("Bez brojeva.", "Bez brojeva."),
    ],
)
def test_speak(text: str, spoken: str) -> None:
    assert speak(text) == spoken


def test_full_reply() -> None:
    reply = "Rezervisano za srijedu, 16. decembra u 10:30, plomba 80 KM. Broj je OSM-25AB."
    assert speak(reply) == (
        "Rezervisano za srijedu, šesnaestog decembra u deset i trideset, plomba osamdeset "
        "maraka. Broj je o es em, dva pet a be."
    )
