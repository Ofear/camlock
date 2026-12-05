"""
State machine for CamLock daemon.

Manages the core lock/unlock logic with states:
- MONITORING: Watching for user presence
- COUNTING_DOWN: User absent, counting to lock
- LOCKED: Screen locked, checking for return
- UNLOCKING: User detected, verifying liveness
- PAUSED: Monitoring temporarily disabled
"""

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

from camlock.config import get_config
from camlock.face import CameraCapture, FaceManager
from camlock.liveness import LivenessDetector, LivenessState
from camlock.screen import ScreenController

logger = logging.getLogger(__name__)


class State(Enum):
    """CamLock daemon states."""
    INITIALIZING = auto()
    MONITORING = auto()      # Normal operation, user present
    COUNTING_DOWN = auto()   # User absent, counting to lock
    LOCKED = auto()          # Screen locked, waiting for user
    UNLOCKING = auto()       # User detected, verifying liveness
    PAUSED = auto()          # Monitoring paused
    ERROR = auto()           # Error state


@dataclass
class StateInfo:
    """Information about current state."""
    state: State
    message: str
    countdown_remaining: float | None = None
    face_detected: bool = False
    verified: bool = False
    error: str | None = None


class CamLockStateMachine:
    """
    Core state machine for presence detection and screen locking.
    
    State transitions:
    
    MONITORING --[no face for lock_timeout]--> LOCKED
    MONITORING --[pause command]--> PAUSED
    
    LOCKED --[face + liveness]--> MONITORING
    LOCKED --[pause command]--> PAUSED
    
    PAUSED --[resume command]--> MONITORING
    
    ERROR --[recovery]--> MONITORING
    """

    def __init__(
        self,
        on_state_change: Callable[[StateInfo], None] | None = None,
        on_lock: Callable[[], None] | None = None,
        on_unlock: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ):
        """
        Initialize the state machine.
        
        Args:
            on_state_change: Callback when state changes
            on_lock: Callback when screen locks
            on_unlock: Callback when screen unlocks
            on_error: Callback on error
        """
        self._config = get_config()
        
        # Callbacks
        self._on_state_change = on_state_change
        self._on_lock = on_lock
        self._on_unlock = on_unlock
        self._on_error = on_error
        
        # Configuration
        self._lock_timeout = self._config.get(
            "detection", "lock_timeout_seconds", default=30
        )
        self._unlock_interval = self._config.get(
            "detection", "unlock_check_interval_seconds", default=5
        )
        self._monitor_interval = self._config.get(
            "detection", "monitor_interval_ms", default=500
        ) / 1000.0  # Convert to seconds
        
        # Components
        self._camera: CameraCapture | None = None
        self._face_manager: FaceManager | None = None
        self._liveness: LivenessDetector | None = None
        self._screen: ScreenController | None = None
        
        # State
        self._state = State.INITIALIZING
        self._last_face_seen: float | None = None
        self._lock_time: float | None = None
        self._last_unlock_check: float | None = None
        
        # Thread control
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> State:
        """Get current state."""
        return self._state

    @property
    def is_running(self) -> bool:
        """Check if daemon is running."""
        return self._running

    @property
    def is_enrolled(self) -> bool:
        """Check if a face is enrolled."""
        return self._face_manager is not None and self._face_manager.is_enrolled

    def _set_state(self, new_state: State, message: str = "", **kwargs) -> None:
        """Update state and notify callbacks."""
        old_state = self._state
        self._state = new_state
        
        if old_state != new_state:
            logger.info(f"State: {old_state.name} -> {new_state.name}: {message}")
        
        if self._on_state_change:
            info = StateInfo(
                state=new_state,
                message=message,
                **kwargs
            )
            try:
                self._on_state_change(info)
            except Exception as e:
                logger.warning(f"State change callback error: {e}")

    def _initialize_components(self) -> bool:
        """Initialize camera, face manager, etc."""
        try:
            # Initialize camera
            self._camera = CameraCapture()
            if not self._camera.open():
                raise RuntimeError("Failed to open camera")
            
            # Initialize face manager
            self._face_manager = FaceManager()
            
            # Initialize liveness detector
            self._liveness = LivenessDetector()
            
            # Initialize screen controller
            self._screen = ScreenController()
            
            logger.info("All components initialized")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            self._set_state(State.ERROR, f"Initialization failed: {e}")
            if self._on_error:
                self._on_error(str(e))
            return False

    def start(self) -> bool:
        """
        Start the state machine daemon.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._running:
            logger.warning("Daemon already running")
            return False
        
        logger.info("Starting CamLock daemon...")
        
        if not self._initialize_components():
            return False
        
        if not self.is_enrolled:
            logger.warning("No face enrolled - monitoring will not detect user identity")
        
        self._running = True
        self._last_face_seen = time.time()
        self._set_state(State.MONITORING, "Daemon started")
        
        # Start the main loop in a thread
        self._thread = threading.Thread(target=self._main_loop, daemon=True)
        self._thread.start()
        
        return True

    def stop(self) -> None:
        """Stop the daemon."""
        logger.info("Stopping CamLock daemon...")
        self._running = False
        
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        
        if self._camera:
            self._camera.close()
            self._camera = None
        
        self._set_state(State.INITIALIZING, "Daemon stopped")

    def pause(self) -> None:
        """Pause monitoring."""
        if self._state != State.PAUSED:
            logger.info("Pausing monitoring")
            if self._camera:
                self._camera.close()
            self._set_state(State.PAUSED, "Monitoring paused")

    def resume(self) -> None:
        """Resume monitoring."""
        if self._state == State.PAUSED:
            logger.info("Resuming monitoring")
            if self._camera:
                self._camera.open()
            self._last_face_seen = time.time()
            self._set_state(State.MONITORING, "Monitoring resumed")

    def toggle_pause(self) -> None:
        """Toggle pause state."""
        if self._state == State.PAUSED:
            self.resume()
        else:
            self.pause()

    def _main_loop(self) -> None:
        """Main daemon loop."""
        logger.info("Main loop started")
        
        while self._running:
            try:
                if self._state == State.PAUSED:
                    time.sleep(0.5)
                    continue
                
                if self._state == State.MONITORING:
                    self._handle_monitoring()
                elif self._state == State.COUNTING_DOWN:
                    self._handle_counting_down()
                elif self._state == State.LOCKED:
                    self._handle_locked()
                elif self._state == State.UNLOCKING:
                    self._handle_unlocking()
                elif self._state == State.ERROR:
                    time.sleep(5.0)  # Wait before retry
                    self._try_recover()
                
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                self._set_state(State.ERROR, str(e))
                if self._on_error:
                    self._on_error(str(e))
        
        logger.info("Main loop ended")

    def _handle_monitoring(self) -> None:
        """Handle MONITORING state - check for user presence."""
        frame = self._camera.read() if self._camera else None
        
        if frame is None:
            logger.warning("Camera read failed")
            time.sleep(1.0)
            return
        
        # Check for face
        face_detected = False
        verified = False
        
        if self._face_manager:
            if self.is_enrolled:
                # If enrolled, verify identity
                verified, _ = self._face_manager.verify(frame)
                face_detected = verified
            else:
                # If not enrolled, just detect any face
                face_detected = self._face_manager.detect_face(frame)
                verified = face_detected  # Treat detection as verification if not enrolled
        
        if face_detected:
            self._last_face_seen = time.time()
            self._set_state(
                State.MONITORING, 
                "User present",
                face_detected=True,
                verified=verified
            )
        else:
            # Calculate time since last face seen
            elapsed = time.time() - (self._last_face_seen or time.time())
            remaining = self._lock_timeout - elapsed
            
            if remaining <= 0:
                # Time to lock
                self._do_lock()
            else:
                self._set_state(
                    State.COUNTING_DOWN,
                    f"No face detected, locking in {remaining:.0f}s",
                    countdown_remaining=remaining,
                    face_detected=False
                )
        
        time.sleep(self._monitor_interval)

    def _handle_counting_down(self) -> None:
        """Handle COUNTING_DOWN state - counting to lock."""
        frame = self._camera.read() if self._camera else None
        
        if frame is None:
            time.sleep(0.5)
            return
        
        # Check for face
        face_detected = False
        if self._face_manager:
            if self.is_enrolled:
                face_detected, _ = self._face_manager.verify(frame)
            else:
                face_detected = self._face_manager.detect_face(frame)
        
        if face_detected:
            # User returned, go back to monitoring
            self._last_face_seen = time.time()
            self._set_state(State.MONITORING, "User returned", face_detected=True)
        else:
            # Check if timeout reached
            elapsed = time.time() - (self._last_face_seen or time.time())
            remaining = self._lock_timeout - elapsed
            
            if remaining <= 0:
                self._do_lock()
            else:
                self._set_state(
                    State.COUNTING_DOWN,
                    f"Locking in {remaining:.0f}s",
                    countdown_remaining=remaining
                )
        
        time.sleep(self._monitor_interval)

    def _handle_locked(self) -> None:
        """Handle LOCKED state - check for user return."""
        # Check less frequently when locked
        now = time.time()
        if self._last_unlock_check and (now - self._last_unlock_check) < self._unlock_interval:
            time.sleep(0.5)
            return
        
        self._last_unlock_check = now
        
        frame = self._camera.read() if self._camera else None
        
        if frame is None:
            logger.debug("Camera not available while locked")
            return
        
        # Check for enrolled user's face
        if self._face_manager and self.is_enrolled:
            verified, distance = self._face_manager.verify(frame)
            
            if verified:
                logger.info(f"User face detected (distance: {distance:.3f})")
                # Start liveness verification
                self._liveness.start()
                self._set_state(State.UNLOCKING, "Verifying liveness...")
        else:
            # If not enrolled, check for any face
            if self._face_manager and self._face_manager.detect_face(frame):
                self._set_state(State.UNLOCKING, "Face detected, verifying...")

    def _handle_unlocking(self) -> None:
        """Handle UNLOCKING state - verify liveness before unlock."""
        frame = self._camera.read() if self._camera else None
        
        if frame is None:
            self._set_state(State.LOCKED, "Camera error during unlock")
            return
        
        # Process liveness
        result = self._liveness.process_frame(frame)
        
        if result.verified:
            # Liveness confirmed, unlock
            self._do_unlock()
        elif result.state == LivenessState.TIMEOUT:
            # Liveness check timed out
            logger.warning("Liveness check timed out")
            self._set_state(State.LOCKED, "Liveness check failed")
        else:
            # Still checking
            self._set_state(
                State.UNLOCKING,
                result.message,
                face_detected=True
            )
        
        time.sleep(0.1)  # Fast polling during liveness check

    def _do_lock(self) -> None:
        """Execute screen lock."""
        logger.info("Locking screen...")
        
        if self._screen and self._screen.lock():
            self._lock_time = time.time()
            self._last_unlock_check = None
            self._set_state(State.LOCKED, "Screen locked")
            
            if self._on_lock:
                try:
                    self._on_lock()
                except Exception as e:
                    logger.warning(f"Lock callback error: {e}")
        else:
            logger.error("Failed to lock screen")
            self._set_state(State.ERROR, "Failed to lock screen")

    def _do_unlock(self) -> None:
        """Execute screen unlock."""
        logger.info("Unlocking screen...")
        
        if self._screen and self._screen.unlock():
            self._last_face_seen = time.time()
            self._set_state(State.MONITORING, "Screen unlocked")
            
            if self._on_unlock:
                try:
                    self._on_unlock()
                except Exception as e:
                    logger.warning(f"Unlock callback error: {e}")
        else:
            logger.warning("Unlock attempt failed, staying locked")
            self._set_state(State.LOCKED, "Unlock failed, please use password")

    def _try_recover(self) -> None:
        """Try to recover from error state."""
        logger.info("Attempting recovery...")
        
        # Try to reinitialize camera
        if self._camera:
            self._camera.close()
            if self._camera.open():
                self._last_face_seen = time.time()
                self._set_state(State.MONITORING, "Recovered from error")
                return
        
        logger.warning("Recovery failed")

    def get_info(self) -> StateInfo:
        """Get current state information."""
        countdown = None
        if self._state in (State.MONITORING, State.COUNTING_DOWN) and self._last_face_seen:
            elapsed = time.time() - self._last_face_seen
            countdown = max(0, self._lock_timeout - elapsed)
        
        return StateInfo(
            state=self._state,
            message=self._state.name,
            countdown_remaining=countdown,
            face_detected=self._state not in (State.LOCKED, State.ERROR),
            verified=self._state == State.MONITORING,
        )
