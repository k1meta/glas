# Glas

A voice AI receptionist that speaks Bosnian, for a fictional Sarajevo dental clinic ("Stomatološka ordinacija Osmijeh"). Callers ask questions and book, move or cancel appointments by voice. The agent checks a real database and sends an SMS confirmation through Infobip.

The other half of the project is a **measured evaluation**: how well speech-to-text works on Bosnian phone-quality audio, whether noise suppression helps it, where the latency goes, and how often the agent gets a booking right. Open speech tooling and test data for Bosnian are thin, so every number below comes from a script in `eval/` that anyone can re-run.

![A booking call in the browser demo, sped up 2x](docs/demo.gif)

*A booking call in the browser demo (2x speed, no sound): the caller asks for a check-up tomorrow at 11, gives a name and phone number, confirms, and gets a booking reference. The tool calls and per-stage timings appear below the transcript.*

## Results

<!-- results:start -->
|  | result |
|---|---|
| STT word error rate, clean Bosnian (150 clips) | elevenlabs 7.6%, faster_whisper_small 35.5% |
| Simulated phone line (8 kHz μ-law), elevenlabs | 7.6% → 9.5% |
| Noise suppression (spectral, RNNoise, DeepFilterNet) | none beat no suppression (lowest mean WER over 7 conditions: elevenlabs + passthrough, 8.7%) |
| Wait for first reply audio, elevenlabs | p50 2.79 s, p95 4.38 s |
| Agent task success, text mode | 63/63, 0 wrong booking(s) |
| Agent task success, voice mode | 13/15, 1 wrong booking(s) |

Full numbers, charts and method: [REPORT.md](REPORT.md).
<!-- results:end -->

The short version: a cloud recognizer (ElevenLabs Scribe) handles Bosnian clinic speech well, a small local Whisper model does not, and **none of the three noise suppressors lowered the word error rate** of either recognizer, averaged over noise levels from clean to 0 dB SNR and a simulated phone line. They make the audio sound cleaner to a person but remove detail the recognizer uses, so the default configuration sends audio through unprocessed. The agent's biggest cost is latency: the LLM step is most of the caller's wait.

## How it works

```mermaid
flowchart LR
    caller([Caller: browser mic or WAV upload]) --> noise[Noise suppression<br/>none / spectral / RNNoise / DeepFilterNet]
    noise --> vad[VAD endpointing<br/>webrtcvad]
    vad --> stt[Speech-to-text<br/>ElevenLabs Scribe / faster-whisper]
    stt --> agent[LLM agent<br/>Claude Haiku, tool calling]
    agent <--> db[(SQLite<br/>services, slots, appointments)]
    agent --> sms[Infobip SMS<br/>confirmation]
    agent --> norm[Spoken-text normalization<br/>14:30 → četrnaest i trideset]
    norm --> tts[Text-to-speech<br/>ElevenLabs]
    tts --> caller
```

- **Agent** (`app/agent/`): a hand-written tool-calling loop, no framework. The LLM gets the tools (list services, check availability, book, find, cancel, reschedule, send confirmation, transfer to a human) and loops until it has a spoken reply, at most 5 tool steps. Tools validate their input and return errors as data, never raise, so the agent can't claim a booking the database doesn't hold.
- **Context**: the system prompt is in Bosnian (ijekavica) and carries today's date in Europe/Sarajevo, a 14-day calendar with weekdays, opening hours and prices. History is trimmed to the last turns plus a summary of confirmed facts (name, phone, service).
- **Providers** (`app/providers/`): one small `Protocol` per stage (noise, STT, LLM, TTS), so the evaluation can swap implementations. Fake providers make the whole pipeline testable offline without API keys.
- **API** (`app/api/v1/`): FastAPI, versioned under `/v1`, typed with Pydantic. Provider failures map to 502/504, bad input to 422, a missing provider key to 503.

## Quickstart

You need an [Anthropic API key](https://console.anthropic.com/) and an [ElevenLabs API key](https://elevenlabs.io/) with a voice ID (on the free plan, pick one of the built-in default voices; Voice Library voices return 402 through the API). Without keys the app still starts, and the endpoints that need a provider return 503.

```sh
git clone https://github.com/k1meta/glas.git && cd glas
cp .env.example .env    # fill in ANTHROPIC_API_KEY, ELEVENLABS_API_KEY, TTS_VOICE_ID
docker compose up --build
```

- http://localhost:8000/demo/: a live voice call in the browser (Chrome or Edge, with headphones so the receptionist doesn't hear itself). Pick a noise method, press the button, and talk in Bosnian.
- http://localhost:8000/docs: the OpenAPI docs, where you can also chat with the agent in text.

Booking confirmations are a dry run (logged, not sent) until `INFOBIP_API_KEY` is set; see `.env.example`.

**Without Docker** (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```sh
uv sync                       # add --group local for the faster-whisper STT
uv run uvicorn app.main:app --reload
uv run pytest                 # offline, no keys needed
```

**Re-run the evaluation:**

```sh
uv run python -m eval.run_all               # everything; cloud stages cost a few dollars
uv run python -m eval.run_all --skip-cloud  # only the free, local parts
```

This regenerates every number and chart in [REPORT.md](REPORT.md) and the table above. The recordings stay private (consent); `eval/data/README.md` explains how to record your own, and `eval/fetch_data.py` downloads the open noise (DEMAND) and Croatian/Serbian (ParlaSpeech) data.

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/v1/sessions` | Start a call; returns `session_id` and the greeting |
| `POST` | `/v1/sessions/{id}/messages` | One caller turn as text, the reply as text |
| `POST` | `/v1/sessions/{id}/turns` | One caller turn as a WAV upload: transcript, reply text, reply audio (base64), per-stage timings |
| `GET` | `/v1/sessions/{id}` | Transcript, tool calls, timings and confirmed facts |
| `WS` | `/v1/sessions/{id}/stream` | Live call: 16 kHz PCM in; reply audio and JSON events (`transcript`, `tool_call`, `reply_text`, `timings`, `error`, `end`) out |

Set `API_KEY` to require an `X-API-Key` header on `/v1` (on the WebSocket, the key goes in the first message). Full schemas and examples are at `/docs`.

## Repository layout

```
app/            FastAPI service: agent/, api/v1/, providers/, audio.py, db.py, infobip.py
demo/           one-file browser client (vanilla JS, Web Audio API)
eval/           evaluation harness; results/ holds the CSVs and charts behind REPORT.md
tests/          pytest, offline with fake providers
k8s/            minimal Deployment + Service
Dockerfile      two stages, non-root user
Jenkinsfile     the same pipeline as .github/workflows/ci.yml
```

CI (GitHub Actions) runs ruff, the tests, builds the Docker image, starts it and checks `/health`.

## Design decisions

Every decision, with the alternatives and the reason, is in [DECISIONS.md](DECISIONS.md). A few:

- **A hand-written agent loop** instead of an orchestration framework: about a hundred lines that show exactly what the model sees and does.
- **No noise suppression by default**, because the evaluation showed every method raised WER. The suppressors stay selectable per call.
- **Plain `httpx`** for ElevenLabs and Infobip instead of their SDKs: one endpoint each, with the timeout, retry and error mapping visible in one short module.
- **Examples in tool schemas are prompts.** A booking-reference example in a tool description made the model reorder a spelled reference; replacing it with a format description took that scenario from 0/3 to 3/3.
- **SMS is never retried**: sending isn't idempotent, so a timeout could text the caller twice.

## Running on Kubernetes

```sh
docker build -t glas:1.0.0 .
kubectl create secret generic glas-env --from-env-file=.env
kubectl apply -f k8s/deployment.yaml
kubectl port-forward service/glas 8000:80
```

One replica only: sessions live in memory and bookings in SQLite. Scaling out would need Redis for sessions and a server database.

## Future work

The browser demo stands in for a phone line. The next step is to put Glas behind a real number: Infobip Voice and WhatsApp Business Calling can stream call audio to a service over a WebSocket or SIP, which maps onto the existing `/stream` endpoint with an 8 kHz codec in front, and the same tools could be exposed to an Infobip AgentOS Voice AI agent instead of running the loop here. On the speech side: a streaming noise suppressor in front of the VAD (background noise currently triggers barge-in), streaming the LLM reply into TTS at the first sentence to cut the wait, fine-tuning Whisper on BCMS speech, and a larger test set with more speakers and real phone calls. The booking tools could also point at an existing clinic system instead of the demo database.
