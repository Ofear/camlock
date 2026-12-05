"""
Settings dialog for CamLock.

Allows configuration of:
- Detection timeouts
- Liveness settings
- Notification preferences
- Keyboard shortcuts
"""

import logging

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from camlock.config import get_config

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Settings configuration dialog."""
    
    settings_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._config = get_config()
        
        self.setWindowTitle("CamLock Settings")
        self.setMinimumWidth(450)
        self.setMinimumHeight(400)
        
        self._setup_ui()
        self._load_settings()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        
        # Tab widget for categories
        tabs = QTabWidget()
        
        # Detection tab
        detection_tab = self._create_detection_tab()
        tabs.addTab(detection_tab, "Detection")
        
        # Liveness tab
        liveness_tab = self._create_liveness_tab()
        tabs.addTab(liveness_tab, "Liveness")
        
        # Notifications tab
        notifications_tab = self._create_notifications_tab()
        tabs.addTab(notifications_tab, "Notifications")
        
        # Camera tab
        camera_tab = self._create_camera_tab()
        tabs.addTab(camera_tab, "Camera")
        
        layout.addWidget(tabs)
        
        # Button box
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel |
            QDialogButtonBox.StandardButton.Apply
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        button_box.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(
            self._on_apply
        )
        
        layout.addWidget(button_box)

    def _create_detection_tab(self) -> QWidget:
        """Create the detection settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Timing group
        timing_group = QGroupBox("Timing")
        timing_layout = QFormLayout(timing_group)
        
        # Lock timeout
        self._lock_timeout = QSpinBox()
        self._lock_timeout.setRange(5, 300)
        self._lock_timeout.setSuffix(" seconds")
        self._lock_timeout.setToolTip("Time without face detection before locking")
        timing_layout.addRow("Lock after:", self._lock_timeout)
        
        # Unlock check interval
        self._unlock_interval = QSpinBox()
        self._unlock_interval.setRange(1, 30)
        self._unlock_interval.setSuffix(" seconds")
        self._unlock_interval.setToolTip("How often to check for face when locked")
        timing_layout.addRow("Check every:", self._unlock_interval)
        
        # Monitor interval
        self._monitor_interval = QSpinBox()
        self._monitor_interval.setRange(100, 2000)
        self._monitor_interval.setSuffix(" ms")
        self._monitor_interval.setToolTip("Detection frequency when monitoring")
        timing_layout.addRow("Monitor interval:", self._monitor_interval)
        
        layout.addWidget(timing_group)
        
        # DeepFace group
        deepface_group = QGroupBox("Face Recognition")
        deepface_layout = QFormLayout(deepface_group)
        
        # Model selection
        self._model = QComboBox()
        self._model.addItems(["ArcFace", "Facenet", "Facenet512", "VGG-Face", "OpenFace"])
        self._model.setToolTip("Face recognition model (ArcFace recommended)")
        deepface_layout.addRow("Model:", self._model)
        
        # Detector selection
        self._detector = QComboBox()
        self._detector.addItems(["opencv", "retinaface", "mtcnn", "ssd"])
        self._detector.setToolTip("Face detector (opencv is fastest)")
        deepface_layout.addRow("Detector:", self._detector)
        
        layout.addWidget(deepface_group)
        
        # Behavior group
        behavior_group = QGroupBox("Behavior")
        behavior_layout = QFormLayout(behavior_group)
        
        self._lock_on_suspend = QCheckBox("Lock screen on suspend")
        behavior_layout.addRow(self._lock_on_suspend)
        
        self._use_howdy = QCheckBox("Use howdy for authentication")
        self._use_howdy.setToolTip("Use howdy PAM module for secure unlock")
        behavior_layout.addRow(self._use_howdy)
        
        self._fallback_loginctl = QCheckBox("Fallback to loginctl")
        self._fallback_loginctl.setToolTip("Use loginctl unlock if howdy fails")
        behavior_layout.addRow(self._fallback_loginctl)
        
        layout.addWidget(behavior_group)
        
        layout.addStretch()
        return widget

    def _create_liveness_tab(self) -> QWidget:
        """Create the liveness settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Liveness group
        liveness_group = QGroupBox("Liveness Detection")
        liveness_layout = QFormLayout(liveness_group)
        
        self._liveness_enabled = QCheckBox("Enable liveness detection")
        self._liveness_enabled.setToolTip("Require proof of life (blink) before unlock")
        liveness_layout.addRow(self._liveness_enabled)
        
        self._require_blink = QCheckBox("Require blink")
        self._require_blink.setToolTip("User must blink to verify liveness")
        liveness_layout.addRow(self._require_blink)
        
        self._liveness_timeout = QSpinBox()
        self._liveness_timeout.setRange(1, 10)
        self._liveness_timeout.setSuffix(" seconds")
        self._liveness_timeout.setToolTip("Max time to wait for liveness verification")
        liveness_layout.addRow("Timeout:", self._liveness_timeout)
        
        layout.addWidget(liveness_group)
        
        # Info label
        info_label = QLabel(
            "Liveness detection helps prevent photo-based spoofing attacks.\n"
            "When enabled, you'll need to blink to unlock the screen."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(info_label)
        
        layout.addStretch()
        return widget

    def _create_notifications_tab(self) -> QWidget:
        """Create the notifications settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Notifications group
        notif_group = QGroupBox("Desktop Notifications")
        notif_layout = QFormLayout(notif_group)
        
        self._notif_enabled = QCheckBox("Enable notifications")
        notif_layout.addRow(self._notif_enabled)
        
        self._notif_on_lock = QCheckBox("Notify on screen lock")
        notif_layout.addRow(self._notif_on_lock)
        
        self._notif_on_unlock = QCheckBox("Notify on screen unlock")
        notif_layout.addRow(self._notif_on_unlock)
        
        self._notif_on_error = QCheckBox("Notify on errors")
        notif_layout.addRow(self._notif_on_error)
        
        layout.addWidget(notif_group)
        
        # Shortcuts group
        shortcuts_group = QGroupBox("Keyboard Shortcuts")
        shortcuts_layout = QFormLayout(shortcuts_group)
        
        self._pause_shortcut = QLineEdit()
        self._pause_shortcut.setPlaceholderText("e.g., Super+Shift+L")
        self._pause_shortcut.setToolTip("Global shortcut to pause/resume monitoring")
        shortcuts_layout.addRow("Pause/Resume:", self._pause_shortcut)
        
        layout.addWidget(shortcuts_group)
        
        layout.addStretch()
        return widget

    def _create_camera_tab(self) -> QWidget:
        """Create the camera settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Camera group
        camera_group = QGroupBox("Camera Settings")
        camera_layout = QFormLayout(camera_group)
        
        self._camera_device = QSpinBox()
        self._camera_device.setRange(0, 10)
        self._camera_device.setToolTip("Camera device index (usually 0)")
        camera_layout.addRow("Device index:", self._camera_device)
        
        self._camera_width = QSpinBox()
        self._camera_width.setRange(320, 1920)
        self._camera_width.setSuffix(" px")
        camera_layout.addRow("Width:", self._camera_width)
        
        self._camera_height = QSpinBox()
        self._camera_height.setRange(240, 1080)
        self._camera_height.setSuffix(" px")
        camera_layout.addRow("Height:", self._camera_height)
        
        layout.addWidget(camera_group)
        
        # Info
        info_label = QLabel(
            "Lower resolution = faster processing but may reduce accuracy.\n"
            "640x480 is recommended for most use cases."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(info_label)
        
        layout.addStretch()
        return widget

    def _load_settings(self) -> None:
        """Load current settings into the UI."""
        # Detection
        self._lock_timeout.setValue(
            self._config.get("detection", "lock_timeout_seconds", default=30)
        )
        self._unlock_interval.setValue(
            self._config.get("detection", "unlock_check_interval_seconds", default=5)
        )
        self._monitor_interval.setValue(
            self._config.get("detection", "monitor_interval_ms", default=500)
        )
        
        # DeepFace
        model = self._config.get("deepface", "model", default="ArcFace")
        idx = self._model.findText(model)
        if idx >= 0:
            self._model.setCurrentIndex(idx)
        
        detector = self._config.get("deepface", "detector", default="opencv")
        idx = self._detector.findText(detector)
        if idx >= 0:
            self._detector.setCurrentIndex(idx)
        
        # Behavior
        self._lock_on_suspend.setChecked(
            self._config.get("behavior", "lock_on_suspend", default=True)
        )
        self._use_howdy.setChecked(
            self._config.get("behavior", "use_howdy", default=True)
        )
        self._fallback_loginctl.setChecked(
            self._config.get("behavior", "fallback_loginctl", default=True)
        )
        
        # Liveness
        self._liveness_enabled.setChecked(
            self._config.get("liveness", "enabled", default=True)
        )
        self._require_blink.setChecked(
            self._config.get("liveness", "require_blink", default=True)
        )
        self._liveness_timeout.setValue(
            self._config.get("liveness", "timeout_seconds", default=3)
        )
        
        # Notifications
        self._notif_enabled.setChecked(
            self._config.get("notifications", "enabled", default=True)
        )
        self._notif_on_lock.setChecked(
            self._config.get("notifications", "on_lock", default=True)
        )
        self._notif_on_unlock.setChecked(
            self._config.get("notifications", "on_unlock", default=True)
        )
        self._notif_on_error.setChecked(
            self._config.get("notifications", "on_error", default=True)
        )
        
        # Shortcuts
        self._pause_shortcut.setText(
            self._config.get("shortcuts", "pause_resume", default="Super+Shift+L")
        )
        
        # Camera
        self._camera_device.setValue(
            self._config.get("camera", "device_index", default=0)
        )
        self._camera_width.setValue(
            self._config.get("camera", "width", default=640)
        )
        self._camera_height.setValue(
            self._config.get("camera", "height", default=480)
        )

    def _save_settings(self) -> None:
        """Save UI settings to config."""
        # Detection
        self._config.set("detection", "lock_timeout_seconds", self._lock_timeout.value())
        self._config.set("detection", "unlock_check_interval_seconds", self._unlock_interval.value())
        self._config.set("detection", "monitor_interval_ms", self._monitor_interval.value())
        
        # DeepFace
        self._config.set("deepface", "model", self._model.currentText())
        self._config.set("deepface", "detector", self._detector.currentText())
        
        # Behavior
        self._config.set("behavior", "lock_on_suspend", self._lock_on_suspend.isChecked())
        self._config.set("behavior", "use_howdy", self._use_howdy.isChecked())
        self._config.set("behavior", "fallback_loginctl", self._fallback_loginctl.isChecked())
        
        # Liveness
        self._config.set("liveness", "enabled", self._liveness_enabled.isChecked())
        self._config.set("liveness", "require_blink", self._require_blink.isChecked())
        self._config.set("liveness", "timeout_seconds", self._liveness_timeout.value())
        
        # Notifications
        self._config.set("notifications", "enabled", self._notif_enabled.isChecked())
        self._config.set("notifications", "on_lock", self._notif_on_lock.isChecked())
        self._config.set("notifications", "on_unlock", self._notif_on_unlock.isChecked())
        self._config.set("notifications", "on_error", self._notif_on_error.isChecked())
        
        # Shortcuts
        self._config.set("shortcuts", "pause_resume", self._pause_shortcut.text())
        
        # Camera
        self._config.set("camera", "device_index", self._camera_device.value())
        self._config.set("camera", "width", self._camera_width.value())
        self._config.set("camera", "height", self._camera_height.value())
        
        # Save to disk
        self._config.save()
        logger.info("Settings saved")

    def _on_accept(self) -> None:
        """Handle OK button click."""
        self._save_settings()
        self.settings_changed.emit()
        self.accept()

    def _on_apply(self) -> None:
        """Handle Apply button click."""
        self._save_settings()
        self.settings_changed.emit()
