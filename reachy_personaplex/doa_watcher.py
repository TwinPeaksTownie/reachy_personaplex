"""
Direction of Arrival (DOA) Watcher.
"""

import logging
import threading
import time
import requests
import numpy as np
from typing import Optional, Any

# Configure logging
logger = logging.getLogger(__name__)


class DoAWatcher:
    """Watches for sound direction and updates MovementManager attention offsets."""

    def __init__(
        self,
        movement_manager: Any,
        daemon_url: str = "http://localhost:8000",
        threshold: float = 0.02,
        smoothing: float = 0.15,
    ):
        self.daemon_url = daemon_url.rstrip("/")
        self.movement_manager = movement_manager
        self.threshold = threshold
        self.smoothing = smoothing
        self.session = requests.Session()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # State
        self.current_yaw_offset = 0.0
        self.target_yaw_offset = 0.0
        self.last_doa_angle = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._working_loop, daemon=True)
        self._thread.start()
        logger.info("DoAWatcher started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        logger.info("DoAWatcher stopped")

    def _working_loop(self) -> None:
        """Main polling loop."""
        while not self._stop_event.is_set():
            try:
                self._process_doa()
            except Exception:
                pass
            time.sleep(0.1)

    def _process_doa(self) -> None:
        try:
            response = self.session.get(f"{self.daemon_url}/api/state/doa", timeout=0.2)
            if response.status_code != 200:
                return
            doa_data = response.json()
        except Exception:
            return

        if not doa_data:
            return

        angle_rad = doa_data.get("angle", 0.0)
        voice_detected = doa_data.get("speech_detected", False)

        if not voice_detected:
            # Decay toward center when no speech
            self.target_yaw_offset *= 0.95
        else:
            # ReSpeaker coordinate system: 0=left, π/2=front, π=right
            # Yaw offset: 0=front, positive=left, negative=right
            yaw = (np.pi / 2.0) - angle_rad

            # Only update if the angle changed enough (ignore jitter)
            if abs(yaw - self.last_doa_angle) > self.threshold:
                self.target_yaw_offset = np.clip(yaw, -1.4, 1.4)
                self.last_doa_angle = yaw

        # Smooth interpolation
        diff = self.target_yaw_offset - self.current_yaw_offset
        self.current_yaw_offset += diff * self.smoothing

        if hasattr(self.movement_manager, "set_face_tracking_offsets"):
            self.movement_manager.set_face_tracking_offsets(
                (0.0, 0.0, 0.0, 0.0, 0.0, self.current_yaw_offset)
            )
