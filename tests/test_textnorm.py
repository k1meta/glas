from eval.textnorm import error_breakdown, normalize, score


def test_scribe_digits_match_spoken_reference() -> None:
    ref = "Može li u srijedu, petnaestog decembra, u deset i trideset?"
    s = score(ref, "Može li u srijedu, 15. decembra, u 10:30?")
    assert s.wer == 0 and s.cer == 0


def test_cyrillic_is_transliterated() -> None:
    assert normalize("Моја љубав, ђак и џеп.") == "moja ljubav đak i džep"


def test_diacritics_scored_both_ways() -> None:
    s = score("Treba mi čišćenje kamenca.", "treba mi cisćenje kamenca")
    assert s.wer > 0 and s.wer_nodia == 0


def test_fillers_and_hyphens() -> None:
    assert normalize("Hm, treba mi check-up.") == "treba mi check up"


def test_error_breakdown_buckets_words() -> None:
    classes, subs = error_breakdown(
        [("Termin je za Kenana, u deset.", "termin je za kenan u devet")]
    )
    assert classes["name"] == (1, 1)
    assert classes["number"] == (1, 1)
    assert classes["other"] == (0, 4)
    assert subs[("deset", "devet")] == 1


def test_whisper_dot_times_and_spaced_digits() -> None:
    assert normalize("od 10. 30.") == normalize("od 10.30") == "od deset i trideset"
    assert normalize("15.12. u 9.05") == "petnaestog decembra u devet i pet"
    assert normalize("broj 0,6,1") == "broj nula šest jedan"
