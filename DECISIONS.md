# Decisions

A running log. Each entry: the decision, the alternatives, and why.

## 2026-12-01 — Phase 0

### uv for dependencies and Python version
- **Alternatives:** pip + venv + requirements.txt, Poetry.
- **Why:** one tool for the Python install, venv, lockfile, and running commands. `uv.lock` makes CI and Docker builds reproducible (`uv sync --locked` fails if the lock is stale).

### Flat `app/` at the repo root, not an installable package
- **Alternatives:** `src/glas/` layout (uv 0.13's default for `uv init --app`).
- **Why:** this is a service, not a library, so nothing needs to `pip install` it. `[tool.uv] package = false` skips the build step. Side effect: no package metadata at runtime, so the version lives in `app/__init__.py` and must be kept in sync with `pyproject.toml`.

### Docker: copy the uv binary into `python:3.12-slim`, two stages
- **Alternatives:** single stage; `ghcr.io/astral-sh/uv:python3.12-*` images.
- **Why:** this is the pattern uv's own docs show. The builder stage installs deps; the runtime stage gets only the venv and `app/`, runs as a non-root user (`glas`, uid 1000), and has no uv or build cache. Both stages share the same base, so the venv's interpreter path is valid in the runtime image. uv pinned to minor `0.13` to match local.

### CI: GitHub Actions with a container smoke test
- **Alternatives:** lint + test only; Jenkins only.
- **Why:** building the image isn't enough; the `docker` job starts it and polls `/health`, which catches import errors and bad `CMD`s. A `Jenkinsfile` mirroring these steps comes in Phase 7 (the job posting names Jenkins).

### Logging: stdlib `logging` with key=value format
- **Alternatives:** structlog, JSON logs.
- **Why:** no dependency, still grep- and parse-friendly. A request/session ID in every line arrives in Phase 1 together with sessions.

### Deferred to Phase 1
- API-key header auth and request-ID middleware: there are no endpoints to protect or correlate yet.

## 2026-12-01 — Phase 1: text agent

### Slots are generated, not stored
- **Alternatives:** a `slots` table filled ahead of time.
- **Why:** free slots = opening hours on a 30-minute grid minus overlapping bookings. No table to keep in sync, and changing the hours changes availability with no migration. One dentist chair is assumed, so any overlap is a conflict.

### Double-booking prevented with `BEGIN IMMEDIATE`
- **Alternatives:** a unique index on start time; app-level locks.
- **Why:** a unique index can't catch a 60-minute booking overlapping a 30-minute one. `BEGIN IMMEDIATE` takes SQLite's write lock before the overlap check, so "check, then insert" can't interleave with another booking, even across processes.

### sqlite3 in a worker thread, one connection per call
- **Alternatives:** aiosqlite; an ORM; one shared connection.
- **Why:** stdlib only. `asyncio.to_thread` keeps the event loop free. Connecting to a local file is cheap, and a fresh connection per call avoids sharing one connection across threads.

### LLM: Anthropic, `claude-opus-5-5`, effort `low`, no OpenAI adapter yet
- **Alternatives:** OpenAI; both; Sonnet/Haiku for speed.
- **Why:** Emin picked Anthropic. Effort `low` because replies are spoken and latency matters more than deep reasoning; the model and effort are env vars, so the Phase 5 eval can compare settings. A second provider only gets built if the eval needs it.
- Opus 5.5 specifics: thinking can't be disabled (effort controls it), forced `tool_choice` is rejected (the prompt steers tool use), and server-side `fallbacks="default"` is on so a safety-classifier decline retries on a fallback model in the same call. A final refusal becomes a polite Bosnian canned reply.
- The SDK does the timeout (30 s) and one retry with backoff (`max_retries=1`). Timeouts map to 504, other upstream failures to 502, a missing key to 503 (the app still starts, so CI's docker smoke test needs no secrets).

### Default model switched to `claude-haiku-5-5`
- **Alternatives:** keep Opus 5.5 ($4/$20 per MTok); Sonnet 5.5 ($2/$10).
- **Why:** Haiku 5.5 is $0.10/$0.50 per MTok, about 40x cheaper than Opus, and the fastest, which matters for spoken replies. API usage is billed separately from a Claude subscription, so cost per call counts. If the Phase 5 agent eval shows booking mistakes, step up to Sonnet by changing `LLM_MODEL`. The same request code works for all three; Haiku 5.5 has no server-side fallback, so `fallbacks="default"` makes it run alone.

### Raw provider blocks are replayed verbatim
- **Alternatives:** store only text and tool calls, rebuild the request from them.
- **Why:** Claude's thinking blocks are signed against the whole conversation before them. Rebuilding or editing history makes the API reject (or drop) them. `Message.provider_blocks` keeps the response exactly as received.

### System prompt frozen at session start
- **Alternatives:** re-render every request (fresh clock).
- **Why:** changing the system prompt mid-conversation invalidates thinking blocks and the prompt cache. A call doesn't outlive the day it started on, so the date stays correct.

### Context engineering choices
- Prompt in Bosnian (ijekavica, Latin), with today's date, hours, services, and an explicit **14-day calendar** (`utorak, 15. decembar 2026. = 2026-12-15`). Models resolve "next Tuesday" more reliably from a list than by weekday arithmetic.
- Rules: confirm service/date/time/name/phone before booking, a booking exists only if the tool returned a reference, short spoken sentences, no markdown, no medical advice, hand off emergencies.
- History: append-only up to 12 caller turns, then keep the last 6 plus a summary of confirmed facts (name, phone, service, booking ref, time) collected from successful tool results. Cuts happen only at caller-turn boundaries, so a tool call is never separated from its result. Thinking blocks are stripped from the kept turns because they were produced with the full history and would be rejected after a cut.
- Tool results are short JSON; availability returns at most 20 slots.

### Tool schemas come from pydantic models
- **Alternatives:** hand-written JSON schemas; `strict: true` tool mode.
- **Why:** one model per tool gives both the schema the LLM sees and validation of what it sends back. Invalid input becomes a structured error the model can recover from. `strict` was skipped: pydantic validates anyway, and strict mode restricts which schema features are allowed.

### Tools never raise; run sequentially
- Every failure, including bugs, becomes `{"error": ...}` so one bad call can't crash a session. Parallel tool calls in one response run in order, not concurrently: they write to SQLite and order should be deterministic. All results go back in one message (splitting them discourages parallel calls).
- `MAX_TOOL_STEPS = 5` LLM calls per caller turn, then a canned apology.

### Booking references `OSM-XXXX`
- Four characters from `ABCDEFGHJKLMNPRSTUVZ23456789`: no Q/W/X/Y (not in the Bosnian alphabet), no I/O/0/1 (confused when read aloud). ~600k combinations is plenty for one clinic; collisions are checked under the write lock.

### Phone numbers normalized to `+387...`
- Accepts `061 123 456`, `00387...`, `+387 ...`. Foreign numbers are rejected on purpose: the clinic and the SMS sender are local. E.164 is also what Infobip expects.

### `send_confirmation` is dry-run only in Phase 1
- Logs the Bosnian message text and returns `status=dry_run`. The real Infobip call comes in Phase 6.

### Auth: one `X-API-Key`, open when unset
- Constant-time comparison. Unset means local dev with no auth; startup logs `auth=off` so it's visible. `/health` stays open for probes. `/docs` shows an Authorize button.

### Sessions in an in-memory dict, one lock per session
- Single-process only; Redis if scaled horizontally. The per-session `asyncio.Lock` stops two concurrent requests from interleaving one conversation's history.

### Logging context via `contextvars`
- A middleware sets `request_id` (from a safe `X-Request-ID` or a new one, echoed back); session routes set `session_id`; a logging filter stamps both on every line. No dependency.

## 2026-12-01 — Phase 2: voice turns

### Cloud STT: ElevenLabs Scribe (`scribe_v3`), not OpenAI
- **Alternatives:** OpenAI transcription models (the brief's default); both.
- **Why:** Emin already pays for ElevenLabs, so one key covers STT and TTS and there is no second vendor to fund. Scribe lists Bosnian (`bos`), and its `language_code` accepts ISO-639-1, so `bs` works for both Scribe and Whisper. The OpenAI adapter can still be added if the eval needs a second cloud STT.
- Consequence: no OpenAI TTS fallback. With one TTS vendor, a "fallback" would only add code; `TTS_PROVIDER=fake` covers offline work.

### TTS model: `eleven_flash_v2_5` with `language_code=hr` (superseded 2026-12-02, see below)
- **Alternatives:** `eleven_v3` (lists Bosnian, no latency figure, built for expressiveness); `eleven_multilingual_v2` (no Bosnian, slower, rejects `language_code`); `eleven_v4*` (docs only mention the Text to Dialogue API).
- **Why:** Flash v2.5 has ~100 ms model latency, and latency is what a caller feels. It lists Croatian but not Bosnian; spoken ijekavica Latin is close enough that `hr` is the right pronunciation hint. Model and language are env vars, so switching to `eleven_v3` + `bs` is a config change; the Phase 5 eval can compare them.

### TTS yields raw PCM16, not MP3
- **Why:** the Phase 3 browser demo plays raw samples with Web Audio, and the Phase 5 eval feeds TTS output back through noise → STT. Both need samples, not a compressed stream. `output_format=pcm_16000` matches the rest of the pipeline. The REST endpoint wraps it in a WAV. Network chunks can split a 2-byte sample, so the adapter carries an odd byte over to the next chunk.

### ElevenLabs over plain httpx, not the SDK
- **Why:** two endpoints. httpx is already installed (Anthropic's SDK uses it), and the retry/timeout logic stays visible in ~40 lines. One `AsyncClient` per provider keeps the TLS connection alive between turns. One retry after 0.5 s on 429/5xx/connection errors; 4xx is not retried. TTS only retries before the first byte, because audio already sent can't be taken back.

### faster-whisper in an optional uv group
- **Alternatives:** a main dependency.
- **Why:** it pulls in CTranslate2 and onnxruntime and downloads a model on first use. The API image and CI don't need it; the eval machine runs `uv sync --group local`. The registry checks `find_spec("faster_whisper")` and returns 503 instead of crashing if it's missing. The model loads lazily (under a lock) and runs in `asyncio.to_thread`, so the event loop isn't blocked for the seconds a CPU transcription takes. Verified: 1.2.1 installs and runs on Windows / Python 3.12.

### Uploads: WAV only, decoded with stdlib `wave`
- **Alternatives:** accept any format via ffmpeg / pydub.
- **Why:** no system dependency in the image. 16-bit PCM WAV at any sample rate is accepted; stereo is averaged and everything is resampled to 16 kHz with `scipy.signal.resample_poly` (polyphase, with an anti-aliasing filter). Limits: 10 MB (413) and 60 s (422), since one upload is one caller turn. Phone recordings for the eval are converted by a script in Phase 5.

### The voice pipeline is a function, not part of the endpoint
- `app/agent/voice.py:run_voice_turn` runs noise → STT → agent → normalize → TTS and times each stage. The endpoint only does HTTP: parsing, limits, status codes. The WebSocket (Phase 3) and the latency benchmark (Phase 5) call the same function.
- `first_audio_ms` (end of caller audio to first reply audio byte) is the number a caller feels; `total_ms` includes the rest of the TTS stream.
- An empty transcript gets a canned "please repeat" without calling the LLM or touching history.

### Spoken-text normalization is a safety net
- The prompt already asks for spoken numbers. `speak()` handles what slips through: times, ISO and numeric dates, "15. decembra", prices in KM (with marka/marke/maraka), `OSM-` references spelled with Bosnian letter names, phone numbers digit by digit, and leftover integers. It's applied only to the TTS input; the API returns the original text.
- Known ceiling: masculine cardinals and genitive ordinals only. Gender and case agreement get added if TTS output sounds wrong in testing.

### One error-mapping helper for all providers
- `provider_errors()` turns `ProviderTimeout` into 504 and `ProviderError` into 502 for both `/messages` and `/turns`. A provider that isn't configured is 503, checked per request through dependencies, so the app still starts without keys.

### Phase 2 live check: ElevenLabs free plan needs a default voice
- First real run (2026-12-02) with two of Emin's phone recordings (p008 date/time, p038 phone number). Scribe transcribed both exactly; first reply audio came after 3.4 s and 2.0 s. Local faster-whisper `small` got the gist but mangled words ("možali u sredu"), and its first call took ~100 s because it downloads the model.
- A Voice Library voice returns `402 paid_plan_required` on the free plan; the app correctly maps it to 502. Built-in default voices work, so `.env.example` now says to pick one from "Default" voices.
- Recordings stay local (`eval/data/audio/` is git-ignored) until each speaker consents to publication.

### TTS model switched to `eleven_v4_turbo` with `language_code=bs`
- **Trigger:** Emin (native speaker) heard a Croatian accent in the Flash v2.5 + `hr` replies.
- **Check:** ElevenLabs' model docs list Bosnian (`bs`) for `eleven_v4`, `eleven_v4_turbo` and `eleven_v3`, not for Flash v2.5 or Multilingual v2. One sentence, voice Sarah, free plan, single run each (2026-12-02):

  | model + language | first byte | total |
  |---|---|---|
  | `eleven_flash_v2_5` + `hr` | 0.79 s | 1.15 s |
  | `eleven_v4_turbo` + `bs` | 0.39 s | 1.76 s |
  | `eleven_v4` + `bs` | 0.89 s | 4.38 s |
  | `eleven_v3` + `bs` | 0.64 s | 3.47 s |

- **Why:** Emin judged v4 Turbo the most Bosnian-sounding, and it was also first to the first byte, which is what a caller waits for. One run is anecdotal; the Phase 5 latency benchmark will measure it properly.

## 2026-12-02 — Phase 3: real-time streaming + demo

### VAD: `webrtcvad-wheels`, not silero or an energy threshold
- **Alternatives:** silero VAD is more accurate in noise but needs `onnxruntime` (tens of MB) or torch in the image. A plain energy threshold needs no dependency but triggers on any loud noise, and Phase 4 is about noisy audio.
- **Why:** webrtcvad is the classic telephony VAD: a small C library with prebuilt wheels (Windows and manylinux cp312, so no compiler in `python:3.12-slim`). The maintained `webrtcvad-wheels` fork imports cleanly on Python 3.12; the original package imports `pkg_resources`. If the Phase 5 eval shows that endpointing fails in noise, silero is the swap.

### Endpointing: ring buffer with a ratio, two knobs
- `app/audio.py:Endpointer` is the trigger from webrtcvad's own example. A turn starts when 90% of the last `VAD_START_MS` (240 ms, 400 ms since Phase 4) of 30 ms frames are voiced, and ends when 90% of the last `VAD_SILENCE_MS` (700 ms) are unvoiced, or at 60 s. 300 ms of pre-roll keeps the first syllable.
- A ratio instead of "N silent frames in a row" rides over short pauses inside a sentence. Both windows are settings because they are calibration values: the right silence depends on how people pause. Every millisecond of `VAD_SILENCE_MS` adds directly to the caller's wait.

### Protocol: one WebSocket, JSON events plus binary audio
- Mic audio goes up and reply audio comes down as raw PCM16 binary frames: no base64 overhead and no codec. Everything else is a JSON text frame with a `type` (`ready`, `speech_start`, `transcript`, `tool_call`, `reply_text`, `audio_end`, `timings`, `error`, `end`); the full list is in `app/api/v1/stream.py`.
- `run_voice_turn` got an optional `emit` callback instead of a second pipeline, so `/turns`, the WebSocket and the Phase 5 benchmark still run the same code.

### Auth in the first message, not a header or the URL
- Browsers can't set headers on a WebSocket, and a `?api_key=` query string would land in uvicorn's access log. The client's first frame is `{"type": "start", "api_key": ...}`; a bad key gets an `error` event and close code 1008.

### Barge-in cuts the speech, never the agent
- The client streams the mic the whole time. When the VAD hears speech during a reply, the server sends `speech_start` (the browser stops playback and drops the rest of that reply's audio) and sets an `asyncio.Event` that stops the TTS stream. `contextlib.aclosing` closes the ElevenLabs HTTP stream immediately.
- The agent always finishes its turn. Cancelling it between a `tool_use` and its `tool_result` would leave a history Claude rejects, and could interrupt a booking write halfway.
- Each queued utterance carries its own interrupt event, and a `speech_start` sets the event of the newest one. That way a caller who keeps talking also cuts a reply still being computed, without a later turn clearing an earlier interrupt.
- **Limitation:** history keeps the full reply even if the caller heard only part of it. Real systems trim the assistant message to what was played. Future work.
- Barge-in depends on the browser's echo cancellation; without it the receptionist hears itself. The demo recommends headphones, and `VAD_START_MS` is the knob if self-interruption shows up.

### On hang-up, finish the turn in progress, then stop
- When the socket closes mid-turn, the worker finishes that turn (sends are dropped) and answers nothing queued after it. Same reason as above: a half-cancelled turn corrupts the history and the DB. Provider errors become an `error` event (502/504, like the HTTP API) and the call continues. An unexpected exception sends `error` 500 and closes with 1011, so the client never hangs without a reason.

### Demo: one HTML file served by the app
- `demo/index.html` is mounted at `/demo/` from the same origin, so there's no CORS and the mic works on `http://localhost`. It uses vanilla JS: an AudioWorklet (inlined as a Blob) in a 16 kHz `AudioContext`, so the browser does the resampling, and reply chunks are scheduled back to back on the same context.
- Chrome/Edge are the target. Firefox has refused to connect a mic stream to an `AudioContext` with a different sample rate.

### Phase 3 live check: first audio ~3.1–3.4 s, the agent is most of it
- Scripted WebSocket client (not committed) streaming Emin's p038 and p008 recordings at real-time pace, ElevenLabs Scribe + Haiku 5.5 + v4 Turbo, 2026-12-02, one run each:

  | sample | STT | agent | TTS first byte | server first audio | client: end of WAV to first audio |
  |---|---|---|---|---|---|
  | p038 | 0.74 s | 2.40 s | 0.22 s | 3.35 s | 3.59 s |
  | p008 | 1.02 s | 1.82 s | 0.24 s | 3.08 s | 3.73 s |

- Transcripts were exact, and the agent again caught that 15 December 2026 is a Tuesday. The client-side number also includes the recording's own trailing silence and the 700 ms VAD hangover.
- This misses the ~2 s target. The LLM turn is the largest stage. Candidates, to be measured in the Phase 5 latency benchmark rather than guessed: stream LLM text and start TTS at the first sentence, a shorter `VAD_SILENCE_MS`, and streaming STT.

## 2026-12-02 — Phase 4: noise suppression

### Three suppressors, three different ideas
- `spectral` (`noisereduce`): classic DSP. It estimates noise per STFT bin and turns down bins below it. No model, and the cheapest (real-time factor ~0.01).
- `rnnoise` (`pyrnnoise`, Xiph RNNoise): a small recurrent net that predicts one gain per frequency band in 10 ms frames, built for real-time calls. RTF ~0.09.
- `deepfilternet` (`deepfilternet-rs`, DeepFilterNet 3): a larger net that also predicts a short complex filter to restore the harmonics of speech. RTF ~0.13.
- All three are CPU-bound, so they run in `asyncio.to_thread`. RNNoise and DeepFilterNet only run at 48 kHz; the app's 16 kHz audio is resampled with the existing `audio.resample` on the way in and out.
- RTFs above are from a single pre-check on one recording (Windows laptop CPU). Phase 5 measures them properly.

### DeepFilterNet through `deepfilternet-rs`, not the official package
- **Alternatives:** the official `deepfilternet` 0.5.6 (Aug 2023) pins `numpy<2`, needs torch + torchaudio, and its native `deepfilterlib` has no Python 3.12 wheels, so it fails to build. Shelling out to the official `deep-filter` Rust binary works but means temp WAV files and a process spawn per turn. `deepfilternet-slim` ships the C runtime but leaves the `ctypes` binding to us.
- **Why:** `deepfilternet-rs` (MIT) is a PyO3 binding to the official Rust runtime (upstream tag v0.5.6) and bundles the official DFN3 ONNX model: cp312 wheels for Windows and manylinux, no torch, numpy 2 fine. **Risk:** one maintainer, version 0.1.1. If it breaks, the `deep-filter` binary is the fallback with the same model.

### All noise libraries in the main dependencies
- They add ~175 MB to the image (mostly PyAV and matplotlib, pulled in by `pyrnnoise` and `noisereduce`). An optional uv group (like faster-whisper) would keep the image small, but then Docker and the demo could only run `passthrough`. Being able to switch methods live is the point of this phase.

### Fresh model per call; delays compensated
- RNNoise and DeepFilterNet keep state between frames, and calls from different sessions run in parallel threads, so each call builds its own model. RNNoise costs nothing to build; DeepFilterNet ~140 ms, which counts toward `noise_ms`. A pool of warm models is the fix if Phase 5 shows it matters.
- RNNoise's output trails its input by 960 samples at 48 kHz (measured by cross-correlation), so the wrapper pads the end and drops the first 960 samples. `deepfilternet-rs` removes its own delay. Both outputs are trimmed or padded to the input length, so the pipeline's audio length never changes.
- `pyrnnoise` expects int16-scale samples; float input in [-1, 1] comes out almost silent. The wrapper converts.

### Test: synthetic speech, not a sine
- `tests/test_noise.py` builds a crude vowel (a 120 Hz pulse train through three formant filters, gated into syllables), adds white noise at 0 dB SNR and checks that each method returns the same shape and dtype and raises SNR by more than 1 dB. Speech-trained models treat a plain sine as noise and remove it. Waveform SNR also fails on a misaligned output, so the test covers delay compensation too (RNNoise without it scores -1.9 dB).
- Pre-check on Emin's p008 recording + white noise: at 0 dB input, spectral 3.1 dB, RNNoise 9.0 dB, DeepFilterNet 10.1 dB. At 10 dB input, spectral gating came out at 4.2 dB: *worse* than its input. It removes noise but also distorts the speech. Whether that costs WER is a Phase 5 question.

### `NOISE_PROVIDER` is a `Literal`; the registry maps names to classes
- `NoiseName` in `app/config.py` lists the four methods, so pydantic rejects a typo like `NOISE_PROVIDER=RNNoise` at startup with the valid names in the message. The same type will give the per-request override an enum in `/docs`.
- `registry.NOISE` maps each name to its class, and a test checks that the dict and the `Literal` agree. Unlike the STT and TTS providers, a suppressor needs no key and loads its model per call, so building one is free and the override can create any of them on demand.

### Per-request override: a form field and a field in `start`
- `POST /turns` takes an optional `noise` form field next to the audio file. It is typed `NoiseName`, so `/docs` shows a dropdown and FastAPI answers 422 for an unknown name. The WebSocket `start` message takes an optional `"noise"`, which applies to the whole call; an unknown name gets an `error` 422 and close code 1008, like a bad key. `ready` echoes the method in use.
- **Why per request:** the Phase 5 eval and the demo compare methods on the same running server, without a restart per method. Without an override, the server's `NOISE_PROVIDER` applies.

### Noise RTF goes in the `turn_timings` log line, not the API response
- Each turn logs `noise=<method> noise_rtf=<ms / audio ms>` next to the stage timings. `noise_ms` was already in the response; RTF is just it divided by the audio length, so the Phase 5 benchmark computes it from its own clips instead of adding a field to every response.
- Live check, 2026-12-02: Emin's p008 recording (5.1 s) through `run_voice_turn` with fake STT/LLM/TTS, Windows laptop CPU, second (warm) run:

  | method | noise_ms | RTF |
  |---|---|---|
  | passthrough | 0 | 0.000 |
  | spectral | 46 | 0.009 |
  | rnnoise | 506 | 0.100 |
  | deepfilternet | 717 | 0.142 |

- **Consequence:** suppression runs on the whole utterance after the VAD ends it, so its time adds straight onto the caller's wait: +0.5 s for RNNoise and +0.7 s for DeepFilterNet on a 5 s sentence. Both libraries are streaming by design. Running them frame by frame while the caller speaks would hide almost all of it. Left for Phase 5, after the WER numbers show whether either method is worth it.

### Demo: noise method chosen per call
- `/demo/` has a "Potiskivanje šuma" dropdown, sent as `"noise"` in the `start` message. It is locked during a call, matching the protocol: the method is fixed per call, so switching means hanging up and calling again. A mid-call switch would need a new message type for no eval benefit. The first log line shows the method the server confirmed in `ready`.
- The four names are repeated in the HTML instead of fetched from `/openapi.json`; a fetch would add code to keep one list of four strings in sync.

### Phase 4 demo test: background noise interrupted the receptionist; stricter VAD
- Emin's browser test, 2026-12-02: DeepFilterNet sounded good. In a call with RNNoise, background noise kept cutting the receptionist off. The suppressor wasn't the cause: the VAD and barge-in run on the raw mic stream (`stream.py`), and suppression only runs later on the finished utterance (`voice.py`). So noise can interrupt with any method.
- **Quick fix:** `VAD_AGGRESSIVENESS` 2 -> 3 (webrtcvad's strictest mode) and `VAD_START_MS` 240 -> 400 ms, so a short noise burst can't start a turn or barge in. The cost is that a real barge-in takes ~160 ms longer to register.
- The longer window exposed a bug: the trigger fires ~360 ms into speech, but pre-roll kept only the last 300 ms, so the first ~60 ms of a word were cut. Pre-roll now counts from the start of the trigger window (`start_ms` + 300 ms), and a test checks that no speech is lost with a 400 ms window.
- **Proper fix (Phase 5):** run a streaming suppressor on each mic frame before the VAD. Then noise can't trigger the VAD at all, and the 0.5–0.7 s suppression delay mostly disappears. Both RNNoise and DeepFilterNet are streaming models.

## 2026-12-02 — Phase 5: evaluation harness

### Recordings flow in through one script
- `eval/prepare.py` converts phone recordings (m4a, mp3, ...) to 16 kHz mono WAV with ffmpeg and appends manifest rows, with the reference copied from `prompts_bs.txt` and the device from `eval/data/speakers.csv`. It never rewrites existing rows, so a reference edited to match what a speaker actually said survives re-runs. Speakers no longer type 150 manifest rows by hand.
- ffmpeg is only needed on the machine that converts recordings, not in the image or CI.

### Noise: DEMAND, one environment per clip
- **Alternatives:** MUSAN (large download, mixed sources), ESC-50 (CC BY-NC, short clips).
- **Why:** DEMAND is real multi-minute ambient recordings with a 16 kHz version per environment on Zenodo (CC BY 4.0). Four environments match the brief: cafeteria (`PCAFETER`; the 16 kHz set has no café zip), street, car, office. Channel 1 of the 16-mic array is used as a mono recording.
- Each clip gets **one** environment, picked from a crc32 of its path (Python's `hash()` is salted per process, so it would change the mix between runs). Every clip × every environment × every SNR × every suppressor × every STT would be 4× the transcriptions (and the cloud bill) for little extra insight. With 150 clips the environments are still spread evenly.
- SNR is measured over the whole clip, pauses included: the simple common definition. P.56 active speech level is the upgrade if clips with long silences skew it.

### Telephony simulated in numpy/scipy
- 16 → 8 kHz (`resample_poly`), 4th-order Butterworth band-pass 300–3400 Hz, 8-bit μ-law encode/decode, back to 16 kHz. μ-law is the continuous companding curve, not G.711's 8-segment table; both are 8-bit log quantization, and the difference is far below the codec's own noise. No `audioop-lts` dependency for a few lines of math.
- Tests check that the mix hits its SNR within 0.1 dB, μ-law round trip keeps > 30 dB SNR, and the band-pass passes 1 kHz but cuts 100 Hz and 5 kHz.

### One text normalizer, reusing the TTS number speller
- References are written as spoken words ("u deset i trideset"); Scribe writes "u 10:30" and Whisper "u 10.30" or "10. 30.". Counting that as an error would measure formatting, not recognition. The normalizer runs hypotheses (and references) through `app/agent/normalize.py:speak()`, the same function the app uses to read numbers aloud, after turning dot-times into colon-times. Then Cyrillic → Latin (Whisper sometimes answers in Serbian Cyrillic), punctuation → spaces, lowercase, and pure fillers (hm, ehm) dropped. "ovaj" is kept: it is also an ordinary word.
- A second score strips diacritics (č/ć → c, š → s, ž → z, đ → dj) on both sides; the gap between the two is the share of errors that are only diacritics.
- Corpus WER = total errors / total reference words, not a mean of per-clip WERs, so a three-word clip doesn't weigh as much as a fifteen-word one.
- Error analysis buckets reference words into numbers, names (capitalized mid-sentence), words with diacritics, and other, from jiwer's alignment, plus the most common substitution pairs.

### ASR results are a resumable cache
- `eval/results/asr.csv` gets one row per (clip, condition, suppressor, STT, language), appended as each finishes. A re-run skips rows that exist: an interrupted run resumes, new recordings only add their own rows, and no cloud audio is paid for twice. Failed provider calls aren't written, so they retry next time.
- Both STT providers transcribe each prepared clip concurrently (`asyncio.gather`): the cloud request overlaps the local CPU run.
- The language sweep (bs vs hr vs sr vs auto) is part of the same table; `language="auto"` became a provider option (no `language_code` for Scribe, `language=None` for Whisper).

### Out-of-domain reference: ParlaSpeech-HR/RS through the rows API
- Licenses checked first: ParlaSpeech-HR 2.0 is CC BY-SA 4.0 (CLARIN.SI 11356/1914), ParlaSpeech-RS 1.0 is CC BY 4.0. Audio stays local; only results and citations are published.
- The datasets ship as ~440 MB parquet shards. The Hugging Face rows API returns single rows with a signed FLAC URL, so 50 clips per language cost ~10 API calls and ~100 small downloads, with no `datasets`/`pyarrow` dependency. Rows come in blocks of 20 consecutive utterances from 5 random positions: the API rate-limits (429) per-row requests, and five blocks still give several sessions and speakers. Clips over 15 s are skipped (a caller turn is short).

### Agent scenarios: TOML, pinned clock, judged on the database
- **TOML over YAML:** `tomllib` is in the standard library; YAML would add a dependency for the same readability.
- The tools read the clock through `now_local()`, so the eval patches it to Monday 2026-12-14 09:00 for the whole batch. Scenario dates never go stale, and runs are reproducible. Patching per scenario was a bug waiting to happen: concurrent tasks entering and exiting `patch` restore the real clock while other calls are still running.
- Pass = the booked rows in the DB are exactly the expected ones (service, start, phone, and the name compared without case or diacritics) and the required tools were called. What the agent *said* isn't judged; the database is the truth, which is the "never claim a booking the DB doesn't contain" rule turned into a test.
- **Wrong booking** = a booked row the agent wrote that isn't expected. A setup booking left in place (a cancel that didn't happen) fails the scenario but isn't a wrong booking: nothing false was written. **Refs not in DB** counts booking references spoken that don't exist; the first run showed this includes a misheard reference read back as a question, so the report says to check transcripts rather than calling them all fabrications.
- Each scenario runs 3 times (the LLM isn't deterministic), four calls at a time.
- Voice mode: caller turns are spoken by the TTS provider (after `speak()`, so digits are read in Bosnian), padded with 0.5 s silence, mixed with café noise at 10 dB, then go through the suppressor and STT into the same `run_voice_turn`. The receptionist's reply isn't synthesized (FakeTTS): only what the agent does is judged.
- First real run (Haiku 5.5, text, 1 pass): 20/21 passed. The failure: the caller spelled "O S M, K, sedam, P, tri" and the model read it back as "OSM-7K3P". The cancel failed safely: the tool said the ref doesn't exist, and the agent asked for the phone number instead of claiming success.

### Report generated, never hand-written
- `eval/make_report.py` builds `REPORT.md` and the PNG charts from the CSVs only. Results and charts are committed under `eval/results/` so every number in the README can be traced to a row. Audio stays out of git.
- Charts follow a validated categorical palette (one fixed color per suppressor, colorblind-checked), thin lines, direct labels next to a legend, and every chart has the same numbers as a table.
- `uv run python -m eval.run_all` runs everything; `--skip-cloud` runs only the free, local parts.

### Booking ref example removed from the tool schema (agent iteration 1)
- **Symptom:** in the first full agent run (3 runs per scenario), `cancel_by_ref` failed 0/3. The caller spelled "O S M, K, sedam, P, tri" (OSM-K7P3), and Haiku read it back and called `cancel_appointment` with OSM-7K3P every time. It failed safely: the tool said the ref doesn't exist and the agent asked for the phone number instead.
- **Cause:** the schema's description was "Booking reference, e.g. OSM-7K3P.", which is the same characters in a different order. The model wrote what was spelled in the order of the example it was shown. Every request carries the tool schemas, so an example works as part of the context, not as a comment.
- **Alternatives:** a Bosnian system-prompt rule ("copy reference characters in the order spoken"), which adds tokens to every turn and leaves the misleading example in place; reading refs back character by character, which the agent already does and which didn't help, since it read back the wrong order.
- **Fix:** no example, a format description instead ("OSM- and 4 letters/digits, copied in exactly the order the caller said them"), shared by the three tools that take a ref. No prompt rule was needed.
- **Result** (`eval.agent_eval`, Haiku 5.5, 3 runs each): `cancel_by_ref` 0/3 → 3/3; text mode 60/63 → 63/63. Voice mode 14/15 → 13/15, and neither failure involves a ref: STT heard "Emin" as "Emil" and the scripted caller confirmed it (the same failure class as "Ćenanović" → "Džananović" in the first run, so still 1 wrong booking), and in one run the agent insisted on the phone number before a reschedule, which the scripted caller can't give.
- **Lesson:** examples in tool descriptions are few-shot prompts. Use an example that can't collide with real data, or describe the format.
- **Not judged yet:** in one voice run the agent offered "danas, u ponedjeljak, petnaestog decembra" when Monday is the 14th. Scenarios judge only the database, so a wrong spoken date that doesn't lead to a wrong booking passes.
- `--only` now replaces just the re-run scenarios' rows in `agent.csv`, so a targeted re-run doesn't wipe the rest of the report.

## Phase 6: Infobip confirmations

### Plain httpx, SMS API v3
- **Alternatives:** `infobip-api-python-sdk`.
- **Why:** one endpoint (`POST /sms/3/messages`, `Authorization: App <key>`), the same choice and reasoning as the ElevenLabs provider: the request, timeout and error handling stay visible in one short module (`app/infobip.py`).
- The base URL is account-specific (`xxxxx.api.infobip.com`, shown on the portal homepage); `https://` is added if missing.
- `sender` is optional. Left unset, Infobip uses the account default; on a free trial that's the shared test sender. A dedicated alphanumeric sender for Bosnia costs a one-time €5 registration fee and isn't needed for a trial.

### Dry run by default, real messages only to one number
- Only the running app calls `infobip.configure()` at startup. Tests and the eval never do, so a key in `.env` can't make them send anything.
- `INFOBIP_TEST_PHONE`: if set, only that number gets a real SMS and everyone else gets a dry run. Eval and demo phone numbers look real (061 123 456), and a real person could own them.
- Free trial limits (checked 2026-12-03 in the portal and Infobip's free-trial docs): 14 days, 15 free SMS, messages only to **verified** numbers (the one verified at sign-up), sent from Infobip's shared test sender. When the free messages run out, the shared test sender is removed.

### No retry on send
- The brief asks for one retry on idempotent calls. Sending an SMS isn't idempotent: if a timeout hides a request that did reach Infobip, a retry texts the caller twice. A timeout returns "the message may not have been sent", and the agent tells the caller.
- Every failure (HTTP error, `REJECTED`/`UNDELIVERABLE` status, timeout, connection error) becomes a tool error, never an exception, like every other tool.

### WhatsApp: error, not a fake success
- The account has no WhatsApp sender, and WhatsApp only lets a business message someone outside a 24-hour window with a pre-approved template. With Infobip configured, `channel="whatsapp"` returns an error that tells the agent to offer SMS, so it never claims a message that wasn't sent. Without Infobip, both channels are dry runs.

## 2026-12-03 — Phase 7: ship

### README results are generated, not copied
- **Alternatives:** copy the headline numbers into the README by hand.
- **Why:** a re-run of the eval would leave hand-copied numbers stale, and the brief says every number must come from a script. `eval/make_report.py` fills the block between `<!-- results:start -->` and `<!-- results:end -->` in `README.md` from the same CSVs as `REPORT.md`; without the markers it leaves the README alone. The prose around the table has no numbers in it.

### Voice-mode failures documented, not fixed
- Two failures stay: STT mishearing a name that the scripted caller then confirms, and the agent once naming the wrong weekday. Fixing them (for example spelling names back letter by letter) means more prompt changes and another paid eval run. Both are listed under Limitations in `REPORT.md`, with the likely fix.

### Kubernetes: one replica, emptyDir, secrets from `.env`
- **Alternatives:** a PersistentVolumeClaim, more replicas, Helm.
- **Why:** sessions are in memory and bookings in SQLite, so a second replica would split calls and data. `emptyDir` keeps the manifest portable for a demo (bookings reset when the pod is replaced; the comment says to swap in a PVC). Keys come from a Secret built with `kubectl create secret generic glas-env --from-env-file=.env`, so nothing secret is in the repo. Probes hit `/health`, and the pod runs as the image's non-root user.
- Checked only that the YAML parses into a Deployment and a Service; no cluster was available here, so it hasn't been applied.

### Jenkinsfile mirrors GitHub Actions
- **Why:** the posting names Jenkins. The pipeline has the same two stages as `ci.yml`: lint and test inside the official uv image, then build the app image, start it on a random port and poll `/health`. GitHub Actions stays the CI that actually runs; the Jenkinsfile hasn't been run on a Jenkins server.
