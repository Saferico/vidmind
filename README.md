# VidMind

Paste a YouTube or Facebook link and get **the transcript, a summary, a mind map and a chat** - where every point in the map and every sentence in an answer carries a timestamp you can click to jump the player to that exact moment.

It runs on your own machine. No account, no API key, no cloud. Transcription is faster-whisper locally and the summary, mind map and chat use a local model through Ollama. If you prefer a hosted model, point it at one with two environment variables and it uses that instead.

![The mind map, the summary and the chat on one page](docs/screenshot.png)

---

## What you get from one link

- **A map that plays.** A collapsible tree of the video's ideas. Every node has a timestamp button; clicking it seeks the player.
- **The full summary.** Markdown, sectioned, in the order the video makes its points, with a timestamp on every bullet.
- **A chat that watched it.** Retrieval over the transcript, then a model answer that cites the moments it used. Answers stay inside the video.
- **The transcript.** Every segment with its timestamp, searchable.

---

## Quick start (one command)

You need Docker and about 4 GB of disk (the app image with the whisper model, plus the language model).

```bash
git clone https://github.com/Saferico/vidmind.git
cd vidmind
docker compose up --build
```

Open <http://localhost:8000>. The first start pulls `qwen2.5:3b-instruct` into the Ollama container; you will see `model ready` in the logs when it is done. After that, paste a link.

The compose file brings up three things: the app, Ollama, and a one-shot container that pulls the model so your first video does not fail while the model is still downloading.

### Change the model

```bash
LLM_MODEL=qwen2.5:7b-instruct docker compose up --build
```

Bigger model, better writing, slower on CPU. See [Choosing a model](#choosing-a-model).

---

## Run it without Docker

Requirements: Python 3.10+, `ffmpeg` on the PATH, and [Ollama](https://ollama.com) for the local model.

```bash
# 1. the model (skip if you set a hosted provider instead)
ollama pull qwen2.5:3b-instruct
ollama serve                       # if it is not already running

# 2. the app
git clone https://github.com/Saferico/vidmind.git
cd vidmind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # optional: the defaults already work

python -m app
```

Open <http://localhost:8000>. The first video downloads the whisper model (about 480 MB for `small`) once, then it is cached.

Transcribe only, no model at all:

```bash
LLM_PROVIDER=none python -m app
```

You still get the transcript, a summary built from the transcript itself (extraction, not writing) and transcript search for the chat. Nothing is generated, so nothing can be wrong.

---

## Which key to set

**None.** The default path is fully local and free: faster-whisper on your machine, and a local model through Ollama at `http://localhost:11434/v1`, which needs no key.

If you want better writing and you are willing to pay per token, set these in `.env`:

| Provider | `LLM_PROVIDER` | Keys to set |
|---|---|---|
| OpenAI | `openai` | `LLM_API_KEY=sk-...` (and `LLM_MODEL`, e.g. `gpt-4o-mini`) |
| OpenRouter | `openrouter` | `LLM_API_KEY=sk-or-...` |
| Groq | `groq` | `LLM_API_KEY=gsk_...` |
| Anthropic | `anthropic` | `LLM_API_KEY=sk-ant-...` **and** `LLM_MODEL` (set a model your account can use) |
| Any OpenAI-compatible server | `custom` | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` if the server wants one |

Most YouTube videos already carry captions. VidMind reads the video's own caption track when there is one in the spoken language (human subtitles first, then YouTube's automatic captions, never machine translations), so it skips the download and Whisper entirely and the video is ready in seconds. `USE_PLATFORM_CAPTIONS=false` turns this off.

Hosted transcription is also optional: `TRANSCRIBER=api` with `ASR_API_KEY` sends the audio to an OpenAI-compatible `/audio/transcriptions` endpoint (OpenAI, Groq, a whisper.cpp server). Long audio is cut into chunks with ffmpeg and the timestamps are re-offset, so a two-hour video still works.

Every setting is documented in [`.env.example`](.env.example).

---

## How it works

```
 link
   |
   v
 yt-dlp ──────────────► audio (+ video if the app has to play it itself)
   |                        |
   |                        v
   |                  faster-whisper (or a hosted ASR API)
   |                        |
   |                        v
   |                  transcript: segments with start/end (+ word times)
   |                        |
   |                        v
   |                  analysis ──┬─► summary markdown, timestamps on every bullet
   |                             ├─► mind map JSON, timestamps on every node
   |                             └─► retrieval index used by the chat
   v
 SQLite + files on disk
```

A video is one job. The job writes its progress to SQLite at every stage (`queued → fetching → transcribing → analyzing → ready`), and the page polls it. Jobs run on a small thread pool inside the web process, so there is no broker, no Redis and no separate worker to deploy.

**Long transcripts.** If the transcript is larger than `LLM_CONTEXT_CHARS`, the model first takes notes on each part, then summarises the notes. That is what keeps a two-hour talk inside a small context window.

**Small models produce bad maps.** Some local models return a flat chain with no timestamps. Every mind map is validated (at least three themes, real timestamps inside the video, not a single chain); when it fails, VidMind keeps the model's summary but falls back to the map built from the transcript itself, which is duller and correct.

---

## Choosing a model

Rough CPU numbers for a 20-minute video on a laptop. GPU is 10-30x faster.

| Model | Size | Feel |
|---|---|---|
| `qwen2.5:0.5b-instruct` | ~0.4 GB | Works, but the writing repeats itself and the map often fails the check. Only for testing. |
| `qwen2.5:3b-instruct` | ~2 GB | The default. Usable summaries and maps. |
| `qwen2.5:7b-instruct` | ~4.7 GB | Noticeably better prose. Comfortable on 16 GB of RAM. |
| `llama3.1:8b-instruct` | ~4.9 GB | Similar, different voice. |
| a hosted model | - | Best quality; costs money per video. |

Whisper: `tiny` for speed, `small` (default) for accuracy, `medium`/`large-v3` when you have a GPU.

---

## Configuration

The ones you are most likely to touch (the full list is in `.env.example`):

| Variable | Default | What it does |
|---|---|---|
| `VIDMIND_DATA_DIR` | `./data` | SQLite file and downloaded media |
| `VIDMIND_PORT` | `8000` | HTTP port |
| `MAX_VIDEO_MINUTES` | `240` | Refuse anything longer |
| `USE_PLATFORM_CAPTIONS` | `true` | Read the video's own captions when they exist instead of transcribing |
| `TRANSCRIBER` | `local` | `local` (faster-whisper) or `api` |
| `WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `WHISPER_DEVICE` | `auto` | `cpu` or `cuda` |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, `openrouter`, `groq`, `anthropic`, `custom`, `none` |
| `LLM_MODEL` | `qwen2.5:3b-instruct` | Any model your provider has |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `LLM_API_KEY` | empty | Only for hosted providers |
| `ALLOW_ANY_URL` | `false` | Accept any link yt-dlp understands, not only YouTube and Facebook |
| `STORE_VIDEO` | `false` | Keep the video file and play it inside VidMind instead of the embed |
| `YT_DLP_COOKIES_FILE` | empty | `cookies.txt` for videos that need a signed-in session |
| `YT_DLP_PROXY` | empty | Route yt-dlp through a proxy |

---

## API

Everything the UI does is a small JSON API, so you can drive it from a script.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/videos` | `{"url": "..."}` - start a job, returns the video |
| `POST` | `/api/playlists` | `{"url": "https://www.youtube.com/playlist?list=...", "limit": 25}` - queue every video of a playlist (up to 50); videos already mapped are reused |
| `GET` | `/api/videos` | Recent videos |
| `GET` | `/api/videos/{id}` | Status, progress, summary, mind map, player info |
| `GET` | `/api/videos/{id}/transcript` | Segments with timestamps |
| `GET` | `/api/videos/{id}/export?format=md` | Download notes (`md`, `json`) or the transcript as subtitles (`srt`, `vtt`) or text (`txt`) |
| `GET` | `/api/search?q=...` | Search every ready video at once: which videos say it, and the moments |
| `GET` | `/api/videos/{id}/search?q=...` | Moments in the transcript where every word of the query is said |
| `POST` | `/api/videos/{id}/chat` | `{"question": "..."}` - answer plus citations |
| `GET`/`DELETE` | `/api/videos/{id}/messages` | Chat history |
| `POST` | `/api/videos/{id}/retry` | Retry (reuses the transcript when it already exists) |
| `DELETE` | `/api/videos/{id}` | Delete the video and its files |
| `GET` | `/api/health` | Which transcriber and model are configured |

```bash
curl -s localhost:8000/api/videos -H 'content-type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}' | jq .id
```

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite is offline: no network, no model, no whisper. It covers URL parsing, timestamps, transcript chunking, retrieval, mind-map validation, the extractive analyser, the model path (with a stub client that returns canned replies and JSON), the chat and its citations, the SQLite layer, the whole job with fetch and transcribe stubbed, and the HTTP routes. GitHub Actions runs it on every push to `main` and on pull requests (`.github/workflows/tests.yml`).

`tests/fixtures/sample_transcript.json` is a small synthetic transcript so the analyser and the mind map can be exercised without downloading anything.

---

## Limitations

These are real. Read them before you are surprised.

**What will not work**

- **Private, members-only, age-restricted, paid or geo-blocked videos.** yt-dlp cannot download them without cookies. `YT_DLP_COOKIES_FILE` fixes some of these; nothing fixes all of them.
- **Live streams that have not ended**, and **premieres**. There is no audio file yet.
- **Videos with no speech.** Music, silence and sound effects transcribe to nothing and the job fails with a clear message.
- **YouTube bot checks.** On datacenter and cloud IPs, YouTube often answers `Sign in to confirm you're not a bot`. Run it at home, or export a `cookies.txt` from a browser where you are signed in and set `YT_DLP_COOKIES_FILE`. This is the most common failure by far.
- **Facebook.** Public video pages usually work; anything behind a login wall does not. Facebook's embed player cannot be seeked from outside, so clicking a timestamp reloads the player at that time instead of scrubbing it. YouTube seeks exactly, through the official player API.
- **Very long videos on a small machine.** A four-hour talk is hours of CPU transcription.
- **Non-English quality depends on whisper.** It handles most languages, but mixed-language videos confuse it. The summary is written in the language of the video.

**What is rough**

- Local models write worse prose than a hosted model. The 3B default is honest but plain; a 7B is the smallest that reads like a person wrote it.
- The map of a rambling conversation is a tree, not a diagram. No radial layout, no automatic grouping across the whole video.
- The chat answers from the retrieved moments, not from the whole transcript. If a question needs something said in a different place, the retrieval has to find it first.
- One process, one machine. No accounts, no sharing, no public gallery, no queue that survives a restart of the container (a job interrupted by a restart is marked failed and can be retried).

**What costs money**

- **Nothing, on the default path.** Local whisper, local model, local storage.
- A **hosted model** costs per token: a 30-minute video is roughly 8k input tokens plus 1k out, times the number of steps. A cheap model is fractions of a cent; a large one is a few cents.
- A **hosted transcription API** costs per minute of audio.
- **Disk and CPU** if you run it on a server, and **bandwidth** when yt-dlp downloads a video.

**Legal**

Downloading videos can break the terms of service of the platform, and the transcript of a video is the speaker's words. Use it for your own study, keep the source link, and do not republish other people's content.

---

## Project layout

```
app/
  main.py          FastAPI app, routes, static UI
  config.py        every setting, read from the environment
  db.py            SQLite: videos, messages, events
  pipeline.py      the job: fetch -> transcribe -> analyse
  ingest.py        yt-dlp wrapper, with readable errors
  transcribe.py    faster-whisper, or a hosted ASR API
  llm.py           OpenAI-compatible + Anthropic clients, JSON repair
  chat.py          retrieval, answer, citations
  retrieval.py     TF-IDF over segments, sentence timing
  analysis/
    analyzer.py    summary + mind map, with the model or without it
    prompts.py     the prompts, in one place
    mindmap.py     validation and normalisation of the tree
    extractive.py  the offline analyser
  static/          index.html, app.js, styles.css - no build step
scripts/
  local_llm_server.py   serve a .gguf through the OpenAI API, if you have no Ollama
tests/             offline test suite + fixture transcript
```

## License

MIT. See [LICENSE](LICENSE). Replace `YOUR NAME HERE` with your name before you publish.

VidMind is an independent reimplementation. It is not affiliated with YouTube, Facebook, or any transcript service.
