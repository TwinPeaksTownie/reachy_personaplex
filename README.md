# Reachy PersonaPlex

Reachy Mini app for full-duplex voice conversation with [PersonaPlex](https://github.com/TwinPeaksTownie/PersonaPlex) (Moshi-based AI backend).

## What This Is

A `reachy-mini-app` that connects Reachy Mini to a PersonaPlex server over WebSocket. The robot listens via its ReSpeaker mic array, streams Opus audio to the AI, plays back AI speech through its speakers, and moves its head/antennas reactively based on voice activity and sound direction (DOA).

## Architecture

```
Reachy Mini (Mac)                    PC (PersonaPlex Server)
┌──────────────────────┐             ┌──────────────────────┐
│ reachy-personaplex   │◄── WSS ───►│ Docker: port 8080    │
│   main.py            │   (Opus)   │   moshi/server.py    │
│   moves.py           │             │   /api/chat (WS)     │
│   doa_watcher.py     │             │   /api/voices (GET)  │
│   voice_reactor.py   │             └──────────────────────┘
│                      │
│ Web UI: port 8042    │
│   static/ (built)    │
└──────────────────────┘
```

## Install

```bash
pip install -e .
```

## Run

```bash
reachy-mini-daemon
```

The app registers as `reachy-personaplex` and is started by the daemon. Web UI at `http://localhost:8042`.

## Client UI (Development)

The `client/` directory contains the React/Vite frontend source. To rebuild:

```bash
cd client
npm install
npm run build
cp -r dist/* ../reachy_personaplex/static/
```

## Configuration

Edit `reachy_personaplex/personaplex_config.json` or use the web UI:

- `server_ip` — PersonaPlex server IP (default: `192.168.0.194`)
- `server_port` — Backend port (default: `8080`)
- `voice_prompt` — Voice file from `/api/voices` (e.g. `LAURA.pt`)
- `text_prompt` — System prompt for the AI persona

## Key Components

| File | Purpose |
|------|---------|
| `main.py` | App entry point, WebSocket client, API routes |
| `moves.py` | Movement manager (breathing, antenna wiggles, speech gestures) |
| `doa_watcher.py` | Direction of Arrival — turns head toward speaker |
| `voice_reactor.py` | Drives head movement from AI speech amplitude |
| `state_tracker.py` | State machine (idle/connecting/conversing/cleanup) |
| `daemon_client.py` | Interface to reachy-mini daemon (audio pipe, motor control) |
| `ogg_opus.py` | Ogg/Opus decoding for audio packets |
