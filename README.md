# CamLock

Face recognition-based automatic screen lock/unlock for Linux.

CamLock monitors your presence via webcam and automatically:
- **Locks** the screen when you leave (after configurable timeout)
- **Unlocks** the screen when you return (with liveness detection)

## Features

- **Face Recognition**: Uses deepface with ArcFace model for accurate identity verification
- **Liveness Detection**: Blink detection prevents photo-based spoofing attacks
- **System Integration**: Works with loginctl and howdy for secure PAM authentication
- **Modern GUI**: PyQt6-based system tray with settings dialog
- **Desktop Notifications**: Get notified on lock/unlock events
- **Configurable**: Customize timeouts, detection sensitivity, and more

## Requirements

- Linux with Wayland or X11
- Python 3.10+
- Webcam
- Optional: [howdy](https://github.com/boltgolt/howdy) for PAM-based authentication

## Installation

### From Source

```bash
# Clone the repository
git clone <this-repo-url> camlock
cd camlock

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Install howdy (Optional, Recommended)

howdy provides secure PAM-based face authentication:

```bash
# Ubuntu/Debian
sudo add-apt-repository ppa:boltgolt/howdy
sudo apt update
sudo apt install howdy

# Fedora
sudo dnf copr enable principis/howdy
sudo dnf install howdy

# Enroll your face with howdy
sudo howdy add
```

## Usage

### Quick Start

```bash
# Activate virtual environment
source venv/bin/activate

# Run CamLock
camlock
```

On first run, CamLock will prompt you to enroll your face.

### Command Line Options

```bash
camlock --help

Options:
  -v, --verbose    Enable verbose logging
  --no-tray        Run without system tray (headless mode)
  --version        Show version
```

### Face Enrollment

```bash
# Open enrollment wizard directly
camlock-enroll
```

Or right-click the tray icon and select "Enroll Face..."

### System Tray

- **Left-click**: Toggle pause/resume
- **Middle-click**: Open settings
- **Right-click**: Context menu

### Tray Icon Colors

| Color | State |
|-------|-------|
| 🟢 Green | Monitoring, user present |
| 🟡 Yellow | Counting down to lock |
| 🔴 Red | Screen locked |
| 🔵 Blue | Verifying liveness |
| 🟠 Orange | Monitoring paused |
| 🟣 Purple | Error state |

## Configuration

Configuration is stored in `~/.config/camlock/config.yaml`:

```yaml
detection:
  lock_timeout_seconds: 30      # Lock after 30s without face
  unlock_check_interval_seconds: 5  # Check for face every 5s when locked
  monitor_interval_ms: 500      # Detection frequency when monitoring

deepface:
  model: "ArcFace"              # Face recognition model
  detector: "opencv"            # Face detector (opencv, retinaface, mtcnn)
  distance_threshold: 0.6       # Lower = stricter matching

liveness:
  enabled: true                 # Enable anti-spoofing
  require_blink: true           # Require blink to unlock
  timeout_seconds: 3            # Max time to wait for blink

behavior:
  lock_on_suspend: true         # Lock when laptop suspends
  use_howdy: true               # Use howdy for PAM auth
  fallback_loginctl: true       # Fall back to loginctl if howdy fails

notifications:
  enabled: true
  on_lock: true
  on_unlock: true
  on_error: true

shortcuts:
  pause_resume: "Super+Shift+L"

camera:
  device_index: 0
  width: 640
  height: 480
```

## Auto-Start

### Systemd User Service

```bash
# Copy service file
mkdir -p ~/.config/systemd/user/
cp systemd/camlock.service ~/.config/systemd/user/

# Enable and start
systemctl --user enable camlock
systemctl --user start camlock

# Check status
systemctl --user status camlock
```

## Security Considerations

- **Face embeddings** are stored locally in `~/.local/share/camlock/` with 0600 permissions
- **No network communication** - all processing is done locally
- **Liveness detection** helps prevent photo/video attacks
- **howdy integration** uses system PAM for secure authentication
- **NOT a replacement for passwords** - CamLock is a convenience feature, not a security enhancement

## Troubleshooting

### Camera not working

```bash
# Check camera access
ls -la /dev/video*

# Test with OpenCV
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'FAIL')"
```

### Face not detected

- Ensure good lighting on your face
- Clean the camera lens
- Try adjusting camera position
- Check detection settings in Settings dialog

### Screen won't unlock

- Ensure howdy is installed and your face is enrolled: `sudo howdy test`
- Check loginctl permissions: `loginctl unlock-session`
- Verify liveness detection isn't failing (try blinking)

### High CPU usage

- Increase `monitor_interval_ms` in settings
- Use `opencv` detector (faster than `retinaface`)
- Reduce camera resolution

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black camlock/

# Lint
ruff check camlock/
```

## Status

Alpha (version 0.1.0). It has a pytest unit test suite. CamLock is a personal project
and is not tested on many Linux desktops. Use it as a convenience, not as a
security tool.

## License

MIT License - see LICENSE file for details.

## Credits

- [deepface](https://github.com/serengil/deepface) - Face recognition library
- [howdy](https://github.com/boltgolt/howdy) - Linux face authentication
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) - GUI framework
- [desktop-notifier](https://github.com/samschott/desktop-notifier) - Desktop notifications

## Author

Ofir Hadad
