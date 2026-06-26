import time
from pathlib import Path

from pycaw.pycaw import AudioUtilities
from PIL import ImageGrab
import screen_brightness_control as sbc


class VolumeController:
    def __init__(self):
        self._volume = AudioUtilities.GetSpeakers().EndpointVolume

    def set_level(self, percent):
        percent = min(100, max(0, percent))
        self._volume.SetMasterVolumeLevelScalar(percent / 100, None)
        return round(percent)


class BrightnessController:
    def set_level(self, percent):
        percent = min(100, max(0, round(percent)))
        sbc.set_brightness(percent, display=0)
        return percent


class ScreenshotTaker:
    def __init__(self, output_dir="screenshots"):
        self._dir = Path(output_dir)
        self._dir.mkdir(exist_ok=True)

    def capture(self):
        path = self._dir / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        ImageGrab.grab().save(path)
        return path
