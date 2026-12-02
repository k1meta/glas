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
