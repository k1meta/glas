# Bosnian test set: recording guide

`prompts_bs.txt` holds 150 realistic caller utterances for a dental clinic, one per line as
`id|text`. They cover dates, times, names with č/ć/š/ž/đ, phone numbers read digit by digit,
booking references, service names, hesitations, corrections, and natural code-switching.

## How to record

1. Read each line naturally, the way you would say it on a phone call. Don't over-enunciate.
   Hesitations like "ovaj" and "hm" are part of the text: say them.
2. Record on a phone (any recorder app is fine). Different phones per speaker are a plus.
3. Name each file `<speaker>_<id>.<ext>`, for example `emin_p001.m4a`.
   Speaker ids are short and lowercase (`emin`, `s2`, `s3`, ...).
4. Put files under `eval/data/audio/<speaker>/`. Any common phone format (m4a, mp3, ...) is
   fine.
5. Add one row for the speaker to `speakers.csv` (`speaker_id,device,gender,publish_consent`,
   e.g. `emin,Samsung A54,m,no`).
6. Run `uv run python -m eval.prepare`. It converts the recordings to 16 kHz mono WAV with
   ffmpeg and adds a row per new file to `manifest.csv` (`path,reference,speaker_id,device`),
   with `reference` copied from `prompts_bs.txt`. If a speaker said something different (a
   slip, a different word), edit that row's `reference` to what was actually said; re-runs
   only add new rows and never overwrite edited ones.

## Consent

Every speaker must agree to the recording being used for this evaluation. Audio is committed
to the public repo **only** for speakers who also agreed to publication. For everyone else,
keep the audio local (add it to `.git/info/exclude`) and commit only the manifest rows and
the results.
