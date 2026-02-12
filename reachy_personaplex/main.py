import json
import time
import os
import ssl
import threading
import asyncio
import logging
import websockets
import opuslib  # type: ignore
from typing import Any, Optional, Dict, cast
from urllib.parse import urlencode

import aiohttp
import numpy as np
import scipy.signal  # type: ignore
from fastapi import Request
from fastapi.responses import JSONResponse

from reachy_mini.reachy_mini import ReachyMini
from reachy_mini.apps.app import ReachyMiniApp

# Import movement system components
from .moves import MovementManager

from .voice_reactor import VoiceReactor

from .doa_watcher import DoAWatcher

from .ogg_opus import OggOpusDecoder

from .state_tracker import StateTracker
from .daemon_client import DaemonClient

logger = logging.getLogger(__name__)

# AGGRESSIVE DEBUG LOGGING
DEBUG_LOG = "/tmp/personaplex_debug.log"


def debug_log(msg: Any) -> None:
    try:
        str_msg = str(msg)
        # Force stdout print
        with open(DEBUG_LOG, "a") as f:
            f.write(f"{time.ctime()} - {str_msg}\n")
        logger.info(f"[PersonaPlex] {str_msg}")
    except Exception:
        pass


debug_log("--- MODULE LOAD START ---")

# Path to shared config file
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "personaplex_config.json")
_DEFAULT_IP = "192.168.0.194"
_DEFAULT_PORT = 8080

# Default persona config
_DEFAULT_VOICE = "LAURA.pt"
_DEFAULT_PROMPT = "You are Laura, Carson's test AI and voice assistant."


# --- Silence Uvicorn Noise ---
class NoMovementFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        # Filter out uvicorn access logs for state and movement
        if "/api/state/doa" in msg or "/api/move/set_target" in msg or "/state" in msg:
            return False
        return True


logging.getLogger("uvicorn.access").addFilter(NoMovementFilter())


def read_server_config() -> Dict[str, Any]:
    """Read full server config from JSON file, with env var overrides."""
    cfg: Dict[str, Any] = {
        "server_ip": _DEFAULT_IP,
        "server_port": _DEFAULT_PORT,
        "voice_prompt": _DEFAULT_VOICE,
        "text_prompt": _DEFAULT_PROMPT,
        "use_mcp": True,
        "use_ssl": True,
    }

    env_ip = os.environ.get("PC_BRAIN_IP")
    if env_ip:
        cfg["server_ip"] = env_ip.strip()
        debug_log(f"Using PC_BRAIN_IP env override: {env_ip}")

    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r") as f:
                file_cfg = json.load(f)
            cfg.update(file_cfg)
            debug_log(f"Config loaded: {cfg['server_ip']}:{cfg['server_port']}")
    except Exception as e:
        debug_log(f"Config read failed ({e}), using defaults")

    return cfg


def _write_server_config(cfg: Dict[str, Any]) -> None:
    """Persist config to disk."""
    try:
        with open(_CONFIG_PATH, "w") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        debug_log(f"Config saved: {cfg.get('server_ip')}:{cfg.get('server_port')}")
    except Exception as e:
        debug_log(f"Config write failed: {e}")


def _make_ssl_context() -> ssl.SSLContext:
    """Make a permissive SSL context for self-signed certificates."""
    return ssl._create_unverified_context()


class MCPSession:
    """Streamable HTTP client for the PersonaPlex MCP Gateway."""

    def __init__(self, base_url: str, use_ssl: bool = True):
        debug_log("MCPSession Init")
        self.base_url = base_url.rstrip("/")
        self.stream_url = f"{self.base_url}/mcp"
        self._ssl: Any = _make_ssl_context() if use_ssl else None
        self._request_id = 0

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    async def call_tool(self, name: str, arguments: Optional[Dict] = None) -> Dict:
        payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
            "id": self._next_id(),
        }
        debug_log(f"MCP call: {name}({arguments})")
        connector = aiohttp.TCPConnector(ssl=cast(Any, self._ssl))
        async with aiohttp.ClientSession(connector=connector) as session:
            async with session.post(
                self.stream_url,
                json=payload,
                headers={"Content-Type": "application/json"},
            ) as resp:
                async for line in resp.content:
                    line = line.strip()
                    if not line:
                        continue
                    result = json.loads(line)
                    debug_log(f"MCP response: {result}")
                    return result
        return {"error": "empty response"}

    async def start_voice_chat(self, persona_name: str, voice_pt_file: str) -> Dict:
        return await self.call_tool(
            "start_voice_chat",
            {"persona_name": persona_name, "voice_pt_file": voice_pt_file},
        )

    async def list_personas(self) -> Dict:
        return await self.call_tool("list_personas")

    async def get_model_status(self) -> Dict:
        return await self.call_tool("get_model_status")


class ReachyPersonaplex(ReachyMiniApp):
    # Web UI served by base class from static/ folder on port 8042.
    # Gear icon in daemon dashboard links here.

    custom_app_url: str | None = "http://0.0.0.0:8042"
    dont_start_webserver: bool = False
    request_media_backend: str | None = "no_media"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        debug_log("__init__ started")

        self.SAMPLE_RATE = 24000
        self.FRAME_SIZE = 480
        self.DECODE_FRAME_SIZE = 480

        # Base class init — creates self.settings_app (FastAPI) and mounts static/
        super().__init__(*args, **kwargs)

        try:
            self.decoder = opuslib.Decoder(self.SAMPLE_RATE, 1)
            # PersonaPlex native rate for Mimi is 24kHz mono
            self.encoder = opuslib.Encoder(24000, 1, opuslib.APPLICATION_VOIP)
            self.ogg_decoder = OggOpusDecoder()
        except Exception as e:
            debug_log(f"Codec init failed: {e}")

        # State machine
        self.state = StateTracker()
        self.state.register_callback(self._on_state_change)

        # Connection state
        self.reachy_mini: Optional[ReachyMini] = None
        self.ws_connection: Any = None
        self.stop_connection = False
        self._recording_task: Optional[asyncio.Task] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.last_transcription: str = ""

        # Movement components
        self.movement_manager: MovementManager | None = None
        self.voice_reactor: VoiceReactor | None = None
        self.doa_watcher: DoAWatcher | None = None
        self.daemon_client: DaemonClient | None = None

        # Config
        self.config = read_server_config()
        self.mcp: Optional[MCPSession] = None

        # Register API routes on the FastAPI app created by base class
        self._register_api_routes()

        debug_log("__init__ finished")

    # ── State machine callbacks ──

    def _on_state_change(self, new_state: str, old_state: str, meta: dict) -> None:
        """React to state transitions — manages breathing and speech offsets."""
        debug_log(f"State change: {old_state} → {new_state}")

        if new_state == StateTracker.CONVERSING:
            # Pause breathing, let VoiceReactor speech offsets drive motion
            if self.movement_manager:
                self.movement_manager.pause_breathing()
            debug_log("Breathing paused for conversation")

        elif new_state == StateTracker.CLEANUP:
            # Clear speech offsets, resume breathing
            if self.movement_manager:
                self.movement_manager.set_speech_offsets((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                self.movement_manager.resume_breathing()
            # Reset reactor state
            if self.voice_reactor:
                self.voice_reactor.reset()

            debug_log("Speech offsets cleared, breathing resumed")
            # Auto-transition CLEANUP → IDLE
            # This transition is now handled in the finally block of connect_to_personaplex
            # if self.loop:
            #     loop = self.loop
            #     loop.call_soon_threadsafe(
            #         lambda: loop.create_task(self._finish_cleanup())
            #     )

        elif new_state == StateTracker.IDLE:
            # Ensure breathing is running
            if self.movement_manager:
                self.movement_manager.resume_breathing()

    async def _finish_cleanup(self) -> None:
        """Brief pause then transition CLEANUP → IDLE."""
        await asyncio.sleep(0.5)
        self.state.transition(StateTracker.IDLE)
        debug_log("Cleanup complete → IDLE")

    # ── API Routes ──

    def _register_api_routes(self) -> None:
        """Add API endpoints that the static/ UI calls."""
        if self.settings_app is None:
            debug_log("WARNING: settings_app is None, cannot register API routes")
            return

        app = self.settings_app

        @app.get("/state")
        async def get_state() -> JSONResponse:
            return JSONResponse(
                {
                    "state": self.state.get_state(),
                    "latest_transcript": self.last_transcription,
                    "server_ip": self.config.get("server_ip", _DEFAULT_IP),
                    "server_port": self.config.get("server_port", _DEFAULT_PORT),
                    "voice_prompt": self.config.get("voice_prompt", _DEFAULT_VOICE),
                    "text_prompt": self.config.get("text_prompt", _DEFAULT_PROMPT),
                }
            )

        # Legacy compat
        @app.get("/status")
        async def get_status() -> JSONResponse:
            return JSONResponse(
                {
                    "personaplex_connected": self.state.is_conversing(),
                    "latest_transcript": self.last_transcription,
                    "server_ip": self.config.get("server_ip", _DEFAULT_IP),
                    "server_port": self.config.get("server_port", _DEFAULT_PORT),
                    "state": self.state.get_state(),
                }
            )

        @app.get("/api/personaplex-config")
        async def get_personaplex_config() -> JSONResponse:
            return JSONResponse(
                {
                    "server_ip": self.config.get("server_ip", _DEFAULT_IP),
                    "server_port": self.config.get("server_port", _DEFAULT_PORT),
                }
            )

        @app.post("/api/personaplex-config")
        async def set_personaplex_config(request: Request) -> JSONResponse:
            body = await request.json()
            ip = str(body.get("server_ip", "")).strip()
            port = int(body.get("server_port", 8080))
            if not ip:
                return JSONResponse({"error": "server_ip is required"}, status_code=400)
            self.config["server_ip"] = ip
            self.config["server_port"] = port
            return JSONResponse({"server_ip": ip, "server_port": port})

        @app.post("/personaplex/connect")
        async def personaplex_connect(request: Request) -> JSONResponse:
            debug_log("!!! [DEBUG] /personaplex/connect CALLED !!!")
            current = self.state.get_state()
            debug_log(f"!!! [DEBUG] Current State: {current}")
            if current not in (StateTracker.IDLE,):
                debug_log(f"!!! [DEBUG] Connection blocked: State is {current}")
                return JSONResponse(
                    {
                        "status": "error",
                        "error": f"Cannot connect from state: {current}",
                    },
                    status_code=409,
                )

            body = await request.json()
            ip = str(body.get("ip", self.config["server_ip"])).strip()
            port = int(body.get("port", self.config["server_port"]))
            voice = str(
                body.get("voice", self.config.get("voice_prompt", _DEFAULT_VOICE))
            )
            prompt = str(
                body.get("prompt", self.config.get("text_prompt", _DEFAULT_PROMPT))
            )

            # Update and persist config
            self.config["server_ip"] = ip
            self.config["server_port"] = port
            self.config["voice_prompt"] = voice
            self.config["text_prompt"] = prompt
            _write_server_config(self.config)

            # Transition IDLE → CONNECTING
            if not self.state.transition(StateTracker.CONNECTING):
                debug_log("!!! [DEBUG] State transition to CONNECTING failed")
                return JSONResponse(
                    {"status": "error", "error": "transition failed"}, status_code=500
                )

            # Kick off WebSocket connection on the async loop (Thread-Safe)
            if self.loop and self.reachy_mini:
                debug_log(
                    "!!! [DEBUG] Scheduling connect_to_personaplex task (Thread-Safe)"
                )
                self.stop_connection = False
                asyncio.run_coroutine_threadsafe(
                    self.connect_to_personaplex(self.reachy_mini), self.loop
                )
                debug_log(f"Connect triggered: {ip}:{port} voice={voice}")
                return JSONResponse({"status": "connecting"})
            else:
                # Not ready — revert to idle
                debug_log("!!! [DEBUG] Loop or ReachyMini not ready")
                self.state.force_state(StateTracker.IDLE)
                debug_log("Connect requested but loop/reachy_mini not ready")
                return JSONResponse(
                    {"status": "error", "error": "not ready"}, status_code=503
                )

        @app.post("/personaplex/disconnect")
        async def personaplex_disconnect() -> JSONResponse:
            self.stop_connection = True
            if self.ws_connection:
                try:
                    await self.ws_connection.close()
                except Exception:
                    pass
                self.ws_connection = None
            # Transition → CLEANUP (which auto-transitions to IDLE)
            if self.state.get_state() in (
                StateTracker.CONVERSING,
                StateTracker.CONNECTING,
            ):
                if self.state.get_state() == StateTracker.CONNECTING:
                    # CONNECTING can go directly to IDLE
                    self.state.transition(StateTracker.IDLE)
                else:
                    self.state.transition(StateTracker.CLEANUP)
            debug_log("Disconnected by user")
            return JSONResponse({"status": "disconnected"})

        @app.post("/personaplex/config")
        async def update_config(request: Request) -> JSONResponse:
            """Update config without connecting."""
            body = await request.json()
            if "ip" in body:
                self.config["server_ip"] = str(body["ip"]).strip()
            if "port" in body:
                self.config["server_port"] = int(body["port"])
            if "voice" in body:
                self.config["voice_prompt"] = str(body["voice"])
            if "prompt" in body:
                self.config["text_prompt"] = str(body["prompt"])
            _write_server_config(self.config)
            return JSONResponse({"status": "saved"})

        @app.get("/personaplex/voices")
        async def get_voices(ip: str = "", port: int = 0) -> JSONResponse:
            target_ip = ip or self.config.get("server_ip", _DEFAULT_IP)
            target_port = port or self.config.get("server_port", _DEFAULT_PORT)
            use_ssl = self.config.get("use_ssl", True)
            try:
                ssl_ctx: Any = _make_ssl_context() if use_ssl else None
                connector = aiohttp.TCPConnector(ssl=ssl_ctx)
                scheme = "https" if use_ssl else "http"
                url = f"{scheme}://{target_ip}:{target_port}/api/voices"
                async with aiohttp.ClientSession(connector=connector) as session:
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        data = await resp.json()
                        # Server might return [ "voice.pt", ... ] or { "voices": [ ... ] }
                        voices = (
                            data if isinstance(data, list) else data.get("voices", [])
                        )
                        return JSONResponse({"voices": voices})
            except Exception as e:
                debug_log(f"Voice fetch failed: {e}")
                return JSONResponse({"voices": ["LAURA.pt", "CLAUDE.pt", "Laura.wav"]})

        @app.get("/personaplex/health")
        async def health_check(ip: str = "", port: int = 0) -> JSONResponse:
            target_ip = ip or self.config.get("server_ip", _DEFAULT_IP)
            target_port = port or self.config.get("server_port", _DEFAULT_PORT)
            use_ssl = self.config.get("use_ssl", True)
            try:
                ssl_ctx: Any = _make_ssl_context() if use_ssl else None
                connector = aiohttp.TCPConnector(ssl=ssl_ctx)
                scheme = "https" if use_ssl else "http"
                url = f"{scheme}://{target_ip}:{target_port}/health"
                async with aiohttp.ClientSession(connector=connector) as session:
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        if resp.status == 200:
                            return JSONResponse({"status": "ok"})
                        return JSONResponse(
                            {"status": "error", "error": f"HTTP {resp.status}"}
                        )
            except Exception as e:
                return JSONResponse({"status": "error", "error": str(e)})

        @app.post("/settings/antennas")
        async def set_antennas(request: Request) -> JSONResponse:
            body = await request.json()
            enabled = body.get("enabled", True)
            if self.movement_manager:
                self.movement_manager.antennas_enabled = enabled
            debug_log(f"Antennas: {enabled}")
            return JSONResponse({"antennas": enabled})

        # Removed set_head_tracking as it relied on visual tracker.
        # Could add set_audio_attention later.

        debug_log("API routes registered on settings_app")

    def _gateway_base_url(self) -> str:
        ip = self.config["server_ip"]
        port = self.config["server_port"]
        scheme = "https" if self.config.get("use_ssl", True) else "http"
        return f"{scheme}://{ip}:{port}"

    async def _init_mcp_session(self) -> Optional[str]:
        base = self._gateway_base_url()
        use_ssl = self.config.get("use_ssl", True)
        self.mcp = MCPSession(base, use_ssl=use_ssl)

        try:
            status = await self.mcp.get_model_status()
            debug_log(f"Model status: {status}")
        except Exception:
            pass

        try:
            result = await self.mcp.start_voice_chat(
                persona_name=self.config.get("text_prompt", _DEFAULT_PROMPT),
                voice_pt_file=self.config.get("voice_prompt", _DEFAULT_VOICE),
            )
            if "result" in result:
                inner = result["result"]
                if isinstance(inner, dict) and "ws_url" in inner:
                    debug_log(f"MCP provided ws_url: {inner['ws_url']}")
                    return inner["ws_url"]
        except Exception as e:
            debug_log(f"MCP start_voice_chat failed: {e}, falling back to direct WS")

        return None

    def _build_ws_url(self) -> str:
        ip = self.config["server_ip"]
        port = self.config["server_port"]

        # The server requires the system prompt to be wrapped in <system> tags
        raw_prompt = self.config.get("text_prompt", _DEFAULT_PROMPT)
        if not raw_prompt.strip().startswith("<system>"):
            wrapped_prompt = f"<system>{raw_prompt}</system>"
        else:
            wrapped_prompt = raw_prompt

        params = urlencode(
            {
                "voice_prompt": self.config.get("voice_prompt", _DEFAULT_VOICE),
                "text_prompt": wrapped_prompt,
            }
        )
        scheme = "wss" if self.config.get("use_ssl", True) else "ws"
        return f"{scheme}://{ip}:{port}/api/chat?{params}"

    async def _handle_server_message(self, message: Any) -> None:
        """Process incoming WebSocket messages from the PersonaPlex server."""
        if not isinstance(message, bytes) or len(message) < 2:
            return

        prefix = message[0]
        payload = message[1:]

        if prefix == 0x01:
            # ── Try Ogg Decoding first, fallback to Raw Opus ──
            if payload.startswith(b"OggS"):
                opus_packets = self.ogg_decoder.decode_page(payload)
            else:
                # Raw Opus payload (standard for modern PersonaPlex)
                opus_packets = [payload]

            for opus_pkt in opus_packets:
                try:
                    debug_log(f"Decoding Opus packet (len={len(opus_pkt)})")
                    pcm_data = self.decoder.decode(opus_pkt, self.DECODE_FRAME_SIZE)
                    # Feed reactor for movement
                    if self.voice_reactor:
                        self.voice_reactor.feed_pcm(pcm_data)

                    pcm_int16 = np.frombuffer(pcm_data, dtype=np.int16)

                    # Push audio to Reachy Mini speakers
                    if self.daemon_client:
                        audio_float32 = pcm_int16.astype(np.float32) / 32768.0

                        # ── Resample AI 24kHz -> Robot 16kHz ──
                        target_sr = (
                            self.daemon_client.audio.get_output_audio_samplerate()
                        )
                        if self.SAMPLE_RATE != target_sr:
                            debug_log(
                                f"Resampling AI audio: {self.SAMPLE_RATE} -> {target_sr}"
                            )
                            # Use resample_poly for better quality (24k->16k = 2:3)
                            audio_float32 = scipy.signal.resample_poly(
                                audio_float32, 2, 3
                            )

                        self.daemon_client.audio.push_audio_sample(audio_float32)
                except Exception as e:
                    debug_log(f"Decode/Push error: {e}")
                    # Don't let one bad packet kill the loop
                    pass

        elif prefix == 0x02:
            try:
                text = payload.decode("utf-8")
                self.last_transcription = text
                debug_log(f"Transcription: {text}")
            except UnicodeDecodeError:
                debug_log("Transcription decode error")

    async def connect_to_personaplex(self, reachy_mini: ReachyMini) -> None:
        """Connect to the PersonaPlex server and handle audio streaming."""
        debug_log("Starting PersonaPlex connection loop...")
        ssl_ctx = _make_ssl_context() if self.config.get("use_ssl", True) else None

        try:
            ws_url: Optional[str] = None
            if self.config.get("use_mcp", False):
                debug_log("Attempting MCP init...")
                ws_url = await self._init_mcp_session()

            if not ws_url:
                ws_url = self._build_ws_url()

            debug_log(f"WebSocket connecting to {ws_url}")
            async with websockets.connect(
                ws_url,
                ssl=ssl_ctx,
                ping_interval=None,
                open_timeout=60.0,
                ping_timeout=None,
            ) as ws:
                self.ws_connection = ws

                # Wait for handshake (0x00 byte)
                debug_log("Connected. Waiting for server handshake (0x00)...")
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=300.0)
                    if isinstance(msg, bytes) and len(msg) > 0 and msg[0] == 0x00:
                        debug_log("Handshake received! Starting audio stream.")
                    else:
                        debug_log(f"Invalid handshake received: {msg!r}")
                        return
                except asyncio.TimeoutError:
                    debug_log("Handshake timeout (300s).")
                    return

                debug_log("\n" + "=" * 50)
                debug_log("CONVERSATION START")
                debug_log("=" * 50 + "\n")

                self.state.transition(StateTracker.CONVERSING)

                # Reset session counters
                self._opus_send_count = 0

                if self.daemon_client:
                    # --- FIXED DRAIN LOGIC ---
                    debug_log("Draining stale audio (limited)...")
                    # Only try to drain for a max of 50 iterations to prevent freezing
                    # and allow the loop to breathe with sleep(0)
                    for _ in range(50):
                        sample = self.daemon_client.audio.get_audio_sample()
                        if sample is None:
                            break
                        # Yield control back to event loop briefly to keep WebSocket alive
                        await asyncio.sleep(0)

                    debug_log("Drain complete. Starting recording task.")

                    # Start robot mic capture
                    self._recording_task = asyncio.create_task(
                        self._audio_recording_loop(ws)
                    )

                async for message in ws:
                    if self.stop_connection:
                        break
                    await self._handle_server_message(message)

        except Exception as e:
            debug_log(f"WebSocket connection error: {e}")
        finally:
            debug_log("Cleaning up connection...")
            if self._recording_task:
                self._recording_task.cancel()
                self._recording_task = None
            self.ws_connection = None

            current = self.state.get_state()
            if current == StateTracker.CONVERSING:
                self.state.transition(StateTracker.CLEANUP)
                await self._finish_cleanup()
            elif current == StateTracker.CONNECTING:
                self.state.transition(StateTracker.IDLE)

    async def _audio_recording_loop(self, ws: Any) -> None:
        """Capture robot mic audio via Network Pipe and stream to AI."""
        try:
            debug_log("Starting robot mic recording loop (Network Pipe)")
            if not self.daemon_client:
                return

            input_sr = self.daemon_client.audio.get_input_audio_samplerate()
            target_sr = 24000

            # 20ms frame at 24kHz = 480 samples
            frame_size = 480
            pcm_buffer = np.array([], dtype=np.float32)

            while not self.stop_connection:
                samples = self.daemon_client.audio.get_audio_sample()
                if samples is not None:
                    # self._mic_count = getattr(self, "_mic_count", 0) + 1
                    # if self._mic_count % 100 == 1:
                    #     print(
                    #         f"|APP| Got mic sample {self._mic_count} from Daemon Pipe"
                    #     )

                    if isinstance(samples, bytes):
                        # Convert float32 bytes back to numpy
                        samples = np.frombuffer(samples, dtype=np.float32)

                    if len(samples.shape) > 1:
                        samples = samples[:, 0]

                    # ── Resample Robot 16kHz -> AI 24kHz ──
                    if input_sr != target_sr:
                        # Use resample_poly for stable 16k -> 24k conversion (3:2 ratio)
                        samples = scipy.signal.resample_poly(samples, 3, 2)

                    pcm_buffer = np.concatenate([pcm_buffer, samples])
                    # debug_log(f"Mic buffer size: {len(pcm_buffer)}")

                # # Monitoring Mic
                # if len(pcm_buffer) > 0:
                #     peak = np.max(np.abs(pcm_buffer))
                #     self._mic_log_count = getattr(self, "_mic_log_count", 0) + 1
                #     if self._mic_log_count % 100 == 1:
                #         meter = "#" * int(peak * 50)
                #         print(f"|AUDIO| Robot -> AI [Vol: {peak:5.2f}] {meter}")

                # ── Process buffer in 20ms frames ──
                while len(pcm_buffer) >= frame_size:
                    frame = pcm_buffer[:frame_size]
                    pcm_buffer = pcm_buffer[frame_size:]

                    # Convert float32 to int16 for Opus encoder (with clipping to avoid wrap-around)
                    int16_frame = (
                        (np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    )

                    try:
                        # Opus requires exactly target_sr/1000 * {2.5, 5, 10, 20, 40, 60} ms frames
                        # 480 samples at 24kHz is exactly 20ms.
                        raw_opus = self.encoder.encode(int16_frame, frame_size)

                        if raw_opus and len(raw_opus) > 0:
                            # Send RAW Opus directly (prefix 0x01) as requested by guidance
                            await ws.send(b"\x01" + raw_opus)

                            self._opus_send_count = (
                                getattr(self, "_opus_send_count", 0) + 1
                            )
                            if self._opus_send_count % 100 == 0:
                                debug_log(
                                    f"Sent 100 Opus packets to AI (Total: {self._opus_send_count})"
                                )
                    except Exception as e:
                        debug_log(f"Opus encoding/send error: {e}")

                await asyncio.sleep(0.005)

        except asyncio.CancelledError:
            debug_log("Robot mic recording loop cancelled")
        except Exception as e:
            debug_log(f"Robot mic recording loop error: {e}")
        finally:
            debug_log("Robot mic recording loop finished")

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        debug_log("run() method started — BOOT state")

        self.reachy_mini = reachy_mini
        self.stop_connection = False

        # Initialize the shared event loop for the async client
        def run_async_loop():
            # Create a new event loop for this thread
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            debug_log("Background asyncio loop starting (run_forever)")
            try:
                self.loop.run_forever()
            finally:
                debug_log("Background asyncio loop stopping (run_forever finished)")
                self.loop.close()

        io_thread = threading.Thread(target=run_async_loop, daemon=True)
        io_thread.start()

        # ── BOOT → IDLE ──
        self.state.transition(StateTracker.IDLE)

        # ── DAEMON CLIENT INITIALIZATION ──
        # Use DaemonClient for all movement and network-based audio streaming
        try:
            debug_log("Initializing DaemonClient with Network Audio Pipe")
            self.daemon_client = DaemonClient()
            self.daemon_client.audio.start()
        except Exception as e:
            debug_log(f"DaemonClient/Audio init failed: {e}")

        # ── MOVEMENT SYSTEM INITIALIZATION ──
        self.movement_manager = MovementManager(
            current_robot=reachy_mini, daemon_client=self.daemon_client
        )
        self.movement_manager.antennas_enabled = True
        self.movement_manager.start()

        self.voice_reactor = VoiceReactor(movement_manager=self.movement_manager)
        self.voice_reactor.start()

        # Determine daemon URL for DOA polling
        daemon_url = "http://localhost:8000"
        if self.daemon_client:
            daemon_url = self.daemon_client.daemon_url

        self.doa_watcher = DoAWatcher(
            movement_manager=self.movement_manager, daemon_url=daemon_url
        )
        self.doa_watcher.start()

        debug_log(f"Hardware initialized — IDLE, DOA active on {daemon_url}")

        # Main loop: just wait for stop signal
        try:
            while not stop_event.is_set():
                time.sleep(0.5)
        finally:
            self.stop_connection = True
            if self.daemon_client:
                self.daemon_client.audio.stop()
            if self.movement_manager:
                self.movement_manager.stop()
            if self.voice_reactor:
                self.voice_reactor.stop()
            if self.doa_watcher:
                self.doa_watcher.stop()
            if self.loop:
                # Stop the background loop thread-safely
                self.loop.call_soon_threadsafe(self.loop.stop)
            io_thread.join(timeout=2.0)
            debug_log("Cleanup complete")


def main() -> None:
    debug_log("main() entry point called")
    try:
        app = ReachyPersonaplex()
        app.wrapped_run()
    except Exception as e:
        debug_log(f"Crash: {e}")
        raise


if __name__ == "__main__":
    main()
