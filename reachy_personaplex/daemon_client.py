"""Daemon API client wrapper.

Provides simplified interface to daemon REST API for robot control.
Mimics ReachyMini interface for compatibility with existing code.
"""

import asyncio
import logging
import queue
import threading
from typing import Any, Optional, Tuple

import numpy as np
import requests  # type: ignore
import websockets
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation as R  # type: ignore

logger = logging.getLogger(__name__)
fh = logging.FileHandler("/tmp/daemon_client_audio.log")
fh.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(fh)
logger.setLevel(logging.DEBUG)


class DaemonAudioStream:
    """Handles audio streaming to/from the daemon via WebSocket.

    Provides a thread-safe interface compatible with ReachyMini's media manager.
    """

    def __init__(self, daemon_url: str = "http://localhost:8000"):
        self.ws_url = (
            daemon_url.replace("http://", "ws://").rstrip("/")
            + "/api/media/audio/stream"
        )
        self.send_queue: "queue.Queue[bytes]" = queue.Queue()
        self.recv_queue: "queue.Queue[NDArray[np.float32]]" = queue.Queue()
        self.stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> None:
        """Start the audio streaming thread."""
        if self._thread and self._thread.is_alive():
            return
        self.stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the audio streaming thread."""
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as e:
            logger.error(f"DaemonAudioStream loop error: {e}")
        finally:
            self._loop.close()

    async def _main(self) -> None:
        logger.info(f"Connecting to daemon audio stream: {self.ws_url}")
        try:
            async with websockets.connect(self.ws_url) as ws:
                logger.info("Daemon audio stream connected")

                send_count = 0

                async def sender():
                    nonlocal send_count
                    while not self.stop_event.is_set():
                        try:
                            data = await asyncio.to_thread(
                                self.send_queue.get, timeout=0.1
                            )
                            send_count += 1
                            if send_count % 100 == 0:
                                logger.debug(
                                    f"Sent 100 audio packets to daemon (Total: {send_count})"
                                )
                            await ws.send(data)
                        except queue.Empty:
                            continue
                        except Exception as e:
                            logger.error(f"Audio sender error: {e}")
                            break

                recv_count = 0

                async def receiver():
                    nonlocal recv_count
                    while not self.stop_event.is_set():
                        try:
                            data = await ws.recv()
                            if isinstance(data, bytes):
                                recv_count += 1
                                if recv_count % 100 == 1:
                                    print(
                                        f"|PIPE| Received packet {recv_count} from Daemon (size: {len(data)})"
                                    )
                                samples = np.frombuffer(data, dtype=np.float32)
                                self.recv_queue.put(samples)
                        except Exception as e:
                            print(f"|PIPE| Receiver error: {e}")
                            break

                await asyncio.gather(sender(), receiver())
        except Exception as e:
            logger.error(f"Failed to connect to daemon audio: {e}")

    def push_audio_sample(self, samples: NDArray[np.float32]) -> None:
        """Push samples to the daemon speaker."""
        if not self.stop_event.is_set():
            self.send_queue.put(samples.tobytes())
            self._spk_send_count = getattr(self, "_spk_send_count", 0) + 1
            if self._spk_send_count % 100 == 0:
                logger.debug(
                    f"Pushed 100 audio chunks to Daemon Speaker queue (Total: {self._spk_send_count})"
                )

    def get_audio_sample(self) -> Optional[NDArray[np.float32]]:
        """Get samples from the daemon microphone."""
        try:
            return self.recv_queue.get_nowait()
        except queue.Empty:
            return None

    def get_input_audio_samplerate(self) -> int:
        return 16000

    def get_output_audio_samplerate(self) -> int:
        return 16000


class DaemonClient:
    """Client for Reachy Mini daemon REST API.

    Provides interface compatible with ReachyMini for movement control.
    """

    def __init__(self, daemon_url: str = "http://localhost:8000"):
        """Initialize daemon client.
        Args:
            daemon_url: Base URL of daemon API (default: http://localhost:8000)
        """
        self.daemon_url = daemon_url.rstrip("/")
        self.session = requests.Session()
        self._check_connection()
        self.audio = DaemonAudioStream(self.daemon_url)

    def _check_connection(self) -> None:
        """Verify daemon is accessible."""
        try:
            response = self.session.get(
                f"{self.daemon_url}/api/daemon/status", timeout=2
            )
            response.raise_for_status()
            logger.info(f"Connected to daemon at {self.daemon_url}")
        except requests.RequestException as e:
            logger.error(f"Failed to connect to daemon at {self.daemon_url}: {e}")
            raise ConnectionError(f"Daemon not accessible at {self.daemon_url}") from e

    def set_target(
        self,
        head: NDArray[np.float32] | None = None,
        antennas: Tuple[float, float] | None = None,
        body_yaw: float | None = None,
    ) -> None:
        """Send target positions to robot via daemon API.

        Args:
            head: 4x4 transformation matrix for head pose (meters)
            antennas: Tuple of (left, right) antenna positions (radians)
            body_yaw: Body yaw angle (radians)
        """
        # Build request payload
        payload: dict[str, Any] = {}

        if head is not None:
            # Convert 4x4 matrix to XYZRPYPose format
            x, y, z = head[0, 3], head[1, 3], head[2, 3]
            roll, pitch, yaw = R.from_matrix(head[:3, :3]).as_euler("xyz")

            payload["target_head_pose"] = {
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "roll": float(roll),
                "pitch": float(pitch),
                "yaw": float(yaw),
            }

        if antennas is not None:
            payload["target_antennas"] = [float(antennas[0]), float(antennas[1])]

        if body_yaw is not None:
            payload["target_body_yaw"] = float(body_yaw)

        try:
            response = self.session.post(
                f"{self.daemon_url}/api/move/set_target",
                json=payload,
                timeout=0.1,  # Fast timeout for 100Hz loop
            )
            response.raise_for_status()
        except requests.Timeout:
            # Timeout is acceptable for high-frequency commands
            pass
        except requests.RequestException as e:
            logger.error(f"Failed to send set_target: {e}")
            raise

    def get_current_joint_positions(self) -> Tuple[list[float], list[float]]:
        """Get current joint positions from daemon.

        Returns:
            Tuple of (head_joints, antenna_joints)
            - head_joints: [body_yaw, stewart_1, stewart_2, ..., stewart_6] in radians
            - antenna_joints: [left_antenna, right_antenna] in radians

        Note: This matches ReachyMini SDK format for compatibility.
        """
        try:
            # Get body yaw
            body_yaw_response = self.session.get(
                f"{self.daemon_url}/api/state/present_body_yaw",
                timeout=0.5,
            )
            body_yaw_response.raise_for_status()
            body_yaw = float(body_yaw_response.text)  # Returns single float

            # Get antenna positions
            antenna_response = self.session.get(
                f"{self.daemon_url}/api/state/present_antenna_joint_positions",
                timeout=0.5,
            )
            antenna_response.raise_for_status()
            antenna_joints = antenna_response.json()  # Returns [left, right]

            # Reconstruct head_joints format: [body_yaw, stewart_1, ..., stewart_6]
            head_joints = [body_yaw] + [0.0] * 6

            return (head_joints, antenna_joints)

        except requests.RequestException as e:
            logger.error(f"Failed to get joint positions: {e}")
            raise

    def get_current_head_pose(self) -> NDArray[np.float32]:
        """Get current head pose from daemon.

        Returns:
            4x4 transformation matrix (meters)
        """
        try:
            response = self.session.get(
                f"{self.daemon_url}/api/state/present_head_pose",
                params={"use_pose_matrix": False},  # Get XYZRPYPose format
                timeout=0.5,
            )
            response.raise_for_status()
            pose_data = response.json()

            # Convert XYZRPYPose to 4x4 matrix
            rotation = R.from_euler(
                "xyz", [pose_data["roll"], pose_data["pitch"], pose_data["yaw"]]
            )
            pose_matrix = np.eye(4, dtype=np.float32)
            pose_matrix[:3, 3] = [pose_data["x"], pose_data["y"], pose_data["z"]]
            pose_matrix[:3, :3] = rotation.as_matrix()

            return pose_matrix

        except requests.RequestException as e:
            logger.error(f"Failed to get head pose: {e}")
            raise

    def get_status(self) -> dict:
        """Get daemon status.

        Returns:
            Status dictionary from daemon
        """
        try:
            response = self.session.get(
                f"{self.daemon_url}/api/daemon/status", timeout=2
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Failed to get daemon status: {e}")
            raise

    def look_at_image(self, u: int, v: int) -> NDArray[np.float32]:
        """Calculate head pose to look at pixel position in camera image."""
        try:
            response = requests.get(
                f"{self.daemon_url}/api/kinematics/look_at_image",
                params={"u": u, "v": v, "use_pose_matrix": False},
                timeout=0.05,
            )
            response.raise_for_status()
            pose_data = response.json()

            # Convert XYZRPYPose to 4x4 matrix
            rotation = R.from_euler(
                "xyz", [pose_data["roll"], pose_data["pitch"], pose_data["yaw"]]
            )
            pose_matrix = np.eye(4, dtype=np.float32)
            pose_matrix[:3, 3] = [pose_data["x"], pose_data["y"], pose_data["z"]]
            pose_matrix[:3, :3] = rotation.as_matrix()

            return pose_matrix

        except requests.RequestException as e:
            logger.error(f"Failed to call look_at_image: {e}")
            raise

    def disconnect(self) -> None:
        """Disconnect from daemon."""
        self.audio.stop()
        logger.info("Daemon client disconnected")
