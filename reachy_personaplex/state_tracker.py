"""5-state lifecycle tracker for Reachy PersonaPlex app.

States: BOOT → IDLE ⇄ CONNECTING → CONVERSING → CLEANUP → IDLE

Legacy Pi500 states (LISTENING, THINKING, SPEAKING, etc.) are kept as
aliases so existing code that checks them still works.
"""

import threading
import logging
from typing import Callable, Optional, List

logger = logging.getLogger(__name__)

# Callback signature: (new_state, old_state, metadata)
StateCallback = Callable[[str, str, dict], None]


class StateTracker:
    """Track the 5-stage PersonaPlex lifecycle."""

    # ── Primary states ──
    BOOT = "boot"
    IDLE = "idle"
    CONNECTING = "connecting"
    CONVERSING = "conversing"
    CLEANUP = "cleanup"

    PRIMARY_STATES = {BOOT, IDLE, CONNECTING, CONVERSING, CLEANUP}

    # ── Legacy aliases (map to primary states) ──
    SLEEP = "idle"
    LISTENING = "conversing"
    THINKING = "conversing"
    SPEAKING = "conversing"
    ERROR = "idle"
    CODE = "idle"
    EXECUTION = "idle"
    BLUETOOTH_READY = "idle"
    BLUETOOTH_PLAYING = "conversing"

    # Accept both primary and legacy names in update_state()
    _LEGACY_MAP = {
        "sleep": IDLE,
        "listening": CONVERSING,
        "thinking": CONVERSING,
        "speaking": CONVERSING,
        "error": IDLE,
        "code": IDLE,
        "execution": IDLE,
        "bluetooth_ready": IDLE,
        "bluetooth_playing": CONVERSING,
    }

    # Valid transitions: from → set of allowed destinations
    _TRANSITIONS = {
        BOOT: {IDLE},
        IDLE: {CONNECTING},
        CONNECTING: {CONVERSING, IDLE},  # success or failure
        CONVERSING: {CLEANUP},
        CLEANUP: {IDLE},
    }

    def __init__(self) -> None:
        self.current_state = self.BOOT
        self._state_lock = threading.Lock()
        self._callbacks: List[StateCallback] = []
        logger.info("StateTracker initialized (BOOT)")

    # ── State transitions ──

    def transition(self, target: str, **metadata: object) -> bool:
        """Transition to a new primary state.

        Returns True if transition was valid and executed, False otherwise.
        Legacy state names are mapped to their primary equivalent.
        """
        resolved = self._LEGACY_MAP.get(target, target)
        if resolved not in self.PRIMARY_STATES:
            logger.warning(f"Unknown state '{target}', ignoring")
            return False

        with self._state_lock:
            old = self.current_state
            allowed = self._TRANSITIONS.get(old, set())
            if resolved not in allowed:
                logger.warning(
                    f"Invalid transition {old} → {resolved} "
                    f"(allowed: {allowed})"
                )
                return False

            self.current_state = resolved
            logger.info(f"State: {old} → {resolved}")

        # Fire callbacks outside the lock
        meta = dict(metadata)
        for cb in self._callbacks:
            try:
                cb(resolved, old, meta)
            except Exception as e:
                logger.error(f"State callback error: {e}")

        return True

    def force_state(self, target: str) -> None:
        """Force a state without transition validation (for error recovery)."""
        resolved = self._LEGACY_MAP.get(target, target)
        if resolved not in self.PRIMARY_STATES:
            return
        with self._state_lock:
            old = self.current_state
            self.current_state = resolved
            logger.info(f"State FORCED: {old} → {resolved}")

        for cb in self._callbacks:
            try:
                cb(resolved, old, {})
            except Exception as e:
                logger.error(f"State callback error: {e}")

    # ── Legacy compat: update_state() still works ──

    def update_state(
        self, state: str, mood: Optional[str] = None, text: Optional[str] = None
    ) -> None:
        """Legacy API — maps old state names and attempts transition."""
        resolved = self._LEGACY_MAP.get(state, state)
        if resolved == self.get_state():
            return  # no-op if already there
        if not self.transition(resolved, mood=mood, text=text):
            # If strict transition fails, force it (legacy code expects this)
            self.force_state(resolved)

    # ── Queries ──

    def get_state(self) -> str:
        with self._state_lock:
            return self.current_state

    def register_callback(self, callback: StateCallback) -> None:
        self._callbacks.append(callback)

    # ── Convenience checks ──

    def is_idle(self) -> bool:
        return self.get_state() == self.IDLE

    def is_connecting(self) -> bool:
        return self.get_state() == self.CONNECTING

    def is_conversing(self) -> bool:
        return self.get_state() == self.CONVERSING

    # Legacy convenience — all map to CONVERSING
    def is_listening(self) -> bool:
        return self.is_conversing()

    def is_speaking(self) -> bool:
        return self.is_conversing()

    def is_thinking(self) -> bool:
        return self.is_conversing()

    def cleanup(self) -> None:
        logger.info("StateTracker cleanup complete")
