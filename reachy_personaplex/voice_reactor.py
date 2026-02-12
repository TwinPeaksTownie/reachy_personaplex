"""
Refactored HeadWobbler -> VoiceReactor.

Processes audio input to generate detailed head/antenna movements (nods, bobs, antenna flicks)
and feeds them to the MovementManager as offsets.
"""

import time
import queue
import base64
import logging
import threading
from typing import Tuple, Any, Optional
import numpy as np
from numpy.typing import NDArray

from .audio.speech_tapper import VocalReactorRT

SAMPLE_RATE = 24000
MOVEMENT_LATENCY_S = 0.04  # 40ms cushion for jitter
logger = logging.getLogger(__name__)


def debug_log(msg: Any) -> None:
    try:
        str_msg = str(msg)
        with open("/tmp/personaplex_debug.log", "a") as f:
            f.write(f"{time.ctime()} - [VOICE] {str_msg}\n")
    except Exception:
        pass


class VoiceReactor:
    """
    Analyzes audio to generate expressive movement offsets.
    Feeds specific (x,y,z,r,p,y) and antenna offsets to MovementManager.
    """

    def __init__(self, movement_manager: Any) -> None:
        """
        Initialize the VoiceReactor.

        Args:
            movement_manager: The MovementManager instance to feed offsets to.
        """
        self.movement_manager = movement_manager

        self._base_ts: Optional[float] = None
        self._hops_done: int = 0

        # Queue for incoming audio chunks (PCM)
        self.audio_queue: "queue.Queue[Tuple[int, int, NDArray[np.int16]]]" = (
            queue.Queue()
        )

        # Core logic from original HeadWobbler
        self.sway = VocalReactorRT()
        self._last_audio_log = 0.0

        # Synchronization
        self._state_lock = threading.Lock()
        self._sway_lock = threading.Lock()
        self._generation = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def feed_b64(self, delta_b64: str) -> None:
        """Thread-safe: decode B64 and push audio into queue."""
        try:
            buf = np.frombuffer(base64.b64decode(delta_b64), dtype=np.int16).reshape(
                1, -1
            )
            with self._state_lock:
                generation = self._generation
            self.audio_queue.put((generation, SAMPLE_RATE, buf))
        except Exception as e:
            logger.error(f"VoiceReactor feed error: {e}")

    def feed_pcm(self, pcm_bytes: bytes) -> None:
        """Thread-safe: push raw PCM bytes into queue."""
        # Log audio receipt periodically
        now = time.time()
        if now - self._last_audio_log > 5.0:
            logger.info(f"VoiceReactor: Received PCM data ({len(pcm_bytes)} bytes)")
            self._last_audio_log = now

        try:
            # Apply 2.5x volume boost for better movement sensitivity
            pcm_float = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
            pcm_float *= 2.5
            buf = np.clip(pcm_float, -32768, 32767).astype(np.int16).reshape(1, -1)
            debug_log(f"Received {len(pcm_bytes)} bytes of PCM")
            with self._state_lock:
                generation = self._generation
            self.audio_queue.put((generation, SAMPLE_RATE, buf))
        except Exception as e:
            logger.error(f"VoiceReactor feed_pcm error: {e}")

    def start(self) -> None:
        """Start the processing loop."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._working_loop, daemon=True)
        self._thread.start()
        logger.info("VoiceReactor started")

    def stop(self) -> None:
        """Stop the processing loop."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        logger.info("VoiceReactor stopped")

    def reset(self) -> None:
        """Reset internal state (e.g. on new conversation start)."""
        with self._state_lock:
            self._generation += 1
            self._base_ts = None
            self._hops_done = 0

        # Drain queue
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        with self._sway_lock:
            self.sway.reset()

        # Reset offsets on manager
        self.movement_manager.set_speech_offsets((0.0,) * 6, (0.0, 0.0))

    def _working_loop(self) -> None:
        """
        Process audio chunks, calculate offsets, and push to MovementManager.
        This is a producer loop.
        """
        # Hardcoded from original to ensure compatibility
        HOP_MS = 10.0  # Standard for VocalReactor checks
        hop_dt = HOP_MS / 1000.0

        while not self._stop_event.is_set():
            try:
                # Wait for audio
                chunk_generation, sr, chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Check generation (in case of reset)
            with self._state_lock:
                current_generation = self._generation

            if chunk_generation != current_generation:
                continue

            # Process Audio
            pcm = np.asarray(chunk).squeeze(0)
            with self._sway_lock:
                # VocalReactorRT analyzes pitch/volume to generate sway
                results = self.sway.feed(pcm, sr)

            # Timing logic from original HeadWobbler
            if self._base_ts is None:
                with self._state_lock:
                    if self._base_ts is None:
                        self._base_ts = time.time()

            # Iterate through 10ms hops in this chunk
            i = 0
            while i < len(results):
                with self._state_lock:
                    if self._generation != current_generation:
                        break
                    base_ts = self._base_ts
                    hops_done = self._hops_done

                if base_ts is None:
                    # Should be set above, but safety check
                    base_ts = time.time()
                    with self._state_lock:
                        self._base_ts = base_ts

                # Expected time for this frame
                target_time = base_ts + MOVEMENT_LATENCY_S + hops_done * hop_dt
                now = time.time()

                # Lag compensation (skip frames if too far behind)
                if now - target_time >= hop_dt * 2:
                    lag_hops = int((now - target_time) / hop_dt)
                    drop = min(lag_hops, len(results) - i - 1)
                    if drop > 0:
                        with self._state_lock:
                            self._hops_done += drop
                            hops_done = self._hops_done
                        i += drop
                        continue

                # Wait if we are ahead (real-time playback)
                if target_time > now:
                    time.sleep(target_time - now)

                # Re-check generation after sleep
                with self._state_lock:
                    if self._generation != current_generation:
                        break

                # Get calculated offsets
                r = results[i]

                # Format for MovementManager
                # (x, y, z, roll, pitch, yaw) in meters/radians
                offsets = (
                    r["x_mm"] / 1000.0,
                    r["y_mm"] / 1000.0,
                    r["z_mm"] / 1000.0,
                    r["roll_rad"],
                    r["pitch_rad"],
                    r["yaw_rad"],
                )
                antennas = (r["ant_l"], r["ant_r"])

                # PUSH to MovementManager
                debug_log(f"Pulsing offsets: {offsets}")
                self.movement_manager.set_speech_offsets(offsets, antennas)

                # Advance state
                with self._state_lock:
                    self._hops_done += 1
                i += 1
