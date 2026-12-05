"""Tests for the notify UI module."""

import asyncio
from unittest.mock import MagicMock, patch, AsyncMock

import pytest


class TestNotificationManager:
    """Tests for NotificationManager class."""

    @pytest.fixture
    def mock_config(self):
        """Create mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: {
            ("notifications", "enabled"): True,
            ("notifications", "on_lock"): True,
            ("notifications", "on_unlock"): True,
            ("notifications", "on_error"): True,
        }.get(args, default)
        return config

    @pytest.fixture
    def notification_manager(self, mock_config):
        """Create NotificationManager instance."""
        with patch("camlock.ui.notify.get_config", return_value=mock_config):
            with patch("camlock.ui.notify.DesktopNotifier") as mock_notifier:
                mock_notifier_instance = MagicMock()
                mock_notifier.return_value = mock_notifier_instance
                
                from camlock.ui.notify import NotificationManager
                return NotificationManager()

    def test_initialization(self, notification_manager):
        """Test NotificationManager initialization."""
        assert notification_manager._notifier is not None
        assert notification_manager.APP_NAME == "CamLock"

    def test_should_notify_enabled(self, notification_manager):
        """Test _should_notify when enabled."""
        assert notification_manager._should_notify("lock") is True
        assert notification_manager._should_notify("unlock") is True
        assert notification_manager._should_notify("error") is True

    def test_should_notify_disabled_globally(self, notification_manager, mock_config):
        """Test _should_notify when globally disabled."""
        mock_config.get.side_effect = lambda *args, default=None: {
            ("notifications", "enabled"): False,
        }.get(args, default)
        
        assert notification_manager._should_notify("lock") is False

    def test_should_notify_disabled_per_event(self, notification_manager, mock_config):
        """Test _should_notify when specific event disabled."""
        mock_config.get.side_effect = lambda *args, default=None: {
            ("notifications", "enabled"): True,
            ("notifications", "on_lock"): False,
        }.get(args, default)
        
        assert notification_manager._should_notify("lock") is False

    def test_should_notify_unknown_event(self, notification_manager):
        """Test _should_notify with unknown event type."""
        assert notification_manager._should_notify("unknown") is True

    def test_get_loop_creates_new(self, notification_manager):
        """Test _get_loop creates new loop."""
        notification_manager._loop = None
        
        with patch("asyncio.get_running_loop", side_effect=RuntimeError()):
            with patch("asyncio.new_event_loop") as mock_new_loop:
                mock_loop = MagicMock()
                mock_loop.is_closed.return_value = False
                mock_new_loop.return_value = mock_loop
                
                result = notification_manager._get_loop()
                
                mock_new_loop.assert_called_once()

    def test_get_loop_reuses_existing(self, notification_manager):
        """Test _get_loop reuses existing loop."""
        mock_loop = MagicMock()
        mock_loop.is_closed.return_value = False
        notification_manager._loop = mock_loop
        
        result = notification_manager._get_loop()
        
        assert result is mock_loop

    def test_notify(self, notification_manager):
        """Test notify method."""
        from desktop_notifier import Urgency
        
        with patch.object(notification_manager, "_get_loop") as mock_get_loop:
            mock_loop = MagicMock()
            mock_loop.is_running.return_value = False
            mock_get_loop.return_value = mock_loop
            
            notification_manager.notify("Title", "Message", Urgency.Normal)
            
            mock_loop.run_until_complete.assert_called_once()

    def test_notify_running_loop(self, notification_manager):
        """Test notify with already running loop."""
        from desktop_notifier import Urgency
        
        with patch.object(notification_manager, "_get_loop") as mock_get_loop:
            mock_loop = MagicMock()
            mock_loop.is_running.return_value = True
            mock_get_loop.return_value = mock_loop
            
            with patch("asyncio.ensure_future") as mock_ensure:
                notification_manager.notify("Title", "Message", Urgency.Normal)
                
                mock_ensure.assert_called_once()

    def test_notify_exception(self, notification_manager):
        """Test notify handles exceptions."""
        from desktop_notifier import Urgency
        
        with patch.object(notification_manager, "_get_loop") as mock_get_loop:
            mock_get_loop.side_effect = Exception("Loop error")
            
            # Should not raise
            notification_manager.notify("Title", "Message", Urgency.Normal)

    def test_send_async(self, notification_manager):
        """Test _send_async method."""
        async def test():
            notification_manager._notifier.send = AsyncMock()
            
            from desktop_notifier import Urgency
            await notification_manager._send_async("Title", "Message", Urgency.Normal)
            
            notification_manager._notifier.send.assert_called_once()
        
        asyncio.run(test())

    def test_send_async_exception(self, notification_manager):
        """Test _send_async handles exceptions."""
        async def test():
            notification_manager._notifier.send = AsyncMock(side_effect=Exception("Send error"))
            
            from desktop_notifier import Urgency
            # Should not raise
            await notification_manager._send_async("Title", "Message", Urgency.Normal)
        
        asyncio.run(test())

    def test_notify_lock(self, notification_manager):
        """Test notify_lock method."""
        with patch.object(notification_manager, "_should_notify", return_value=True):
            with patch.object(notification_manager, "notify") as mock_notify:
                notification_manager.notify_lock()
                mock_notify.assert_called_once()

    def test_notify_lock_disabled(self, notification_manager):
        """Test notify_lock when disabled."""
        with patch.object(notification_manager, "_should_notify", return_value=False):
            with patch.object(notification_manager, "notify") as mock_notify:
                notification_manager.notify_lock()
                mock_notify.assert_not_called()

    def test_notify_unlock(self, notification_manager):
        """Test notify_unlock method."""
        with patch.object(notification_manager, "_should_notify", return_value=True):
            with patch.object(notification_manager, "notify") as mock_notify:
                notification_manager.notify_unlock()
                mock_notify.assert_called_once()

    def test_notify_error(self, notification_manager):
        """Test notify_error method."""
        with patch.object(notification_manager, "_should_notify", return_value=True):
            with patch.object(notification_manager, "notify") as mock_notify:
                notification_manager.notify_error("Test error")
                mock_notify.assert_called_once()

    def test_notify_paused(self, notification_manager):
        """Test notify_paused method."""
        with patch.object(notification_manager, "notify") as mock_notify:
            notification_manager.notify_paused()
            mock_notify.assert_called_once()

    def test_notify_resumed(self, notification_manager):
        """Test notify_resumed method."""
        with patch.object(notification_manager, "notify") as mock_notify:
            notification_manager.notify_resumed()
            mock_notify.assert_called_once()

    def test_notify_enrollment_required(self, notification_manager):
        """Test notify_enrollment_required method."""
        with patch.object(notification_manager, "notify") as mock_notify:
            notification_manager.notify_enrollment_required()
            mock_notify.assert_called_once()


class TestGetNotificationManager:
    """Tests for get_notification_manager function."""

    def test_returns_singleton(self):
        """Test get_notification_manager returns same instance."""
        import camlock.ui.notify
        camlock.ui.notify._notification_manager = None
        
        with patch("camlock.ui.notify.get_config") as mock_config:
            with patch("camlock.ui.notify.DesktopNotifier"):
                mock_config.return_value = MagicMock()
                mock_config.return_value.get.return_value = True
                
                from camlock.ui.notify import get_notification_manager
                
                mgr1 = get_notification_manager()
                mgr2 = get_notification_manager()
                
                assert mgr1 is mgr2
