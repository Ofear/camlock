"""
Desktop notifications for CamLock.

Uses desktop-notifier for cross-platform notifications.
"""

import asyncio
import logging
from typing import Optional

from desktop_notifier import DesktopNotifier, Urgency

from camlock.config import get_config

logger = logging.getLogger(__name__)


class NotificationManager:
    """
    Manages desktop notifications for CamLock events.
    """
    
    APP_NAME = "CamLock"
    
    def __init__(self):
        self._config = get_config()
        self._notifier = DesktopNotifier(
            app_name=self.APP_NAME,
            notification_limit=5,
        )
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Get or create an event loop."""
        if self._loop is None or self._loop.is_closed():
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = asyncio.new_event_loop()
        return self._loop

    def _should_notify(self, event_type: str) -> bool:
        """Check if notifications are enabled for an event type."""
        if not self._config.get("notifications", "enabled", default=True):
            return False
        
        if event_type == "lock":
            return self._config.get("notifications", "on_lock", default=True)
        elif event_type == "unlock":
            return self._config.get("notifications", "on_unlock", default=True)
        elif event_type == "error":
            return self._config.get("notifications", "on_error", default=True)
        
        return True

    async def _send_async(
        self,
        title: str,
        message: str,
        urgency: Urgency = Urgency.Normal,
    ) -> None:
        """Send notification asynchronously."""
        try:
            await self._notifier.send(
                title=title,
                message=message,
                urgency=urgency,
            )
        except Exception as e:
            logger.warning(f"Failed to send notification: {e}")

    def notify(
        self,
        title: str,
        message: str,
        urgency: Urgency = Urgency.Normal,
    ) -> None:
        """
        Send a desktop notification.
        
        Args:
            title: Notification title
            message: Notification body
            urgency: Notification urgency level
        """
        loop = self._get_loop()
        try:
            if loop.is_running():
                asyncio.ensure_future(self._send_async(title, message, urgency))
            else:
                loop.run_until_complete(self._send_async(title, message, urgency))
        except Exception as e:
            logger.warning(f"Notification error: {e}")

    def notify_lock(self) -> None:
        """Notify that screen has been locked."""
        if self._should_notify("lock"):
            self.notify(
                "Screen Locked",
                "CamLock has locked your screen due to absence.",
                Urgency.Normal,
            )

    def notify_unlock(self) -> None:
        """Notify that screen has been unlocked."""
        if self._should_notify("unlock"):
            self.notify(
                "Welcome Back",
                "CamLock has unlocked your screen.",
                Urgency.Low,
            )

    def notify_error(self, error_message: str) -> None:
        """Notify about an error."""
        if self._should_notify("error"):
            self.notify(
                "CamLock Error",
                error_message,
                Urgency.Critical,
            )

    def notify_paused(self) -> None:
        """Notify that monitoring has been paused."""
        self.notify(
            "Monitoring Paused",
            "CamLock monitoring has been paused.",
            Urgency.Low,
        )

    def notify_resumed(self) -> None:
        """Notify that monitoring has been resumed."""
        self.notify(
            "Monitoring Resumed",
            "CamLock is now monitoring for your presence.",
            Urgency.Low,
        )

    def notify_enrollment_required(self) -> None:
        """Notify that face enrollment is required."""
        self.notify(
            "Face Enrollment Required",
            "Please enroll your face to enable face recognition.",
            Urgency.Normal,
        )


# Global notification manager instance
_notification_manager: Optional[NotificationManager] = None


def get_notification_manager() -> NotificationManager:
    """Get the global notification manager instance."""
    global _notification_manager
    if _notification_manager is None:
        _notification_manager = NotificationManager()
    return _notification_manager
