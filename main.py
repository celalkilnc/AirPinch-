import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from controllers import BrightnessController, ScreenshotTaker, VolumeController
from gestures import (
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    ema,
    fingertip_spread_ratio,
    is_finger_open,
    pinch_ratio,
)

MODEL_PATH = "models/hand_landmarker.task"

# Pinch distance (normalized by hand size) considered fully closed vs fully open.
# Watch the on-screen "idx-ratio" / "mid-ratio" debug numbers and tune these to
# match your own hand if the slider feels off.
PINCH_MIN_RATIO = 0.15
PINCH_MAX_RATIO = 1.3

SMOOTHING_ALPHA = 0.3       # higher = more responsive, lower = less jitter
VOLUME_MIN_DELTA = 1        # skip redundant volume calls smaller than this (%)
BRIGHTNESS_MIN_DELTA = 2    # skip redundant brightness calls smaller than this (%)
BRIGHTNESS_UPDATE_INTERVAL = 0.15  # seconds; DDC/CI brightness calls are slow

SCREENSHOT_SPREAD_THRESHOLD = 0.35  # below this, all 5 fingertips count as "together"
SCREENSHOT_DEBOUNCE_FRAMES = 5
SCREENSHOT_COOLDOWN_SECONDS = 1.0

# Only this hand drives the controls; the other hand is ignored entirely.
# We flip the camera frame before detection (mirror view), so MediaPipe's
# handedness label already matches the user's real-world hand.
TARGET_HAND = "Left"

# Starts passive: TARGET_HAND must be read for this many consecutive frames
# before we trust it and start driving controls. This is what stops a brief
# handedness misread during fast hand motion from triggering a false activation.
HAND_ACTIVATION_FRAMES = 6
# Once active, TARGET_HAND must be missing for this many consecutive frames
# before we drop back to passive (shorter than activation, but still not instant
# on a single dropped frame).
HAND_DEACTIVATION_FRAMES = 4

HAND_CONNECTIONS = [
    (c.start, c.end) for c in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
]


def ratio_to_percent(ratio):
    span = PINCH_MAX_RATIO - PINCH_MIN_RATIO
    percent = (ratio - PINCH_MIN_RATIO) / span * 100
    return min(100, max(0, percent))


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    points = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
    return points


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı")

    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=2,  # detect both, then filter down to TARGET_HAND below
        running_mode=mp_vision.RunningMode.VIDEO,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    volume_ctrl = VolumeController()
    brightness_ctrl = BrightnessController()
    screenshot_taker = ScreenshotTaker()

    volume_ratio_smooth = None
    brightness_ratio_smooth = None
    spread_ratio_smooth = None
    last_volume_percent = None
    last_brightness_percent = None
    last_brightness_update_time = 0.0
    screenshot_debounce_count = 0
    screenshot_active = False
    last_screenshot_time = 0.0
    status_text = ""
    last_timestamp_ms = -1
    hand_confirm_streak = 0
    hand_miss_streak = 0
    hand_confirmed_active = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view, feels natural to the user
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int(time.time() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            raw_landmarks = None
            for lm, handedness in zip(result.hand_landmarks, result.handedness):
                if handedness[0].category_name == TARGET_HAND:
                    raw_landmarks = lm
                    break
            other_hand_visible = raw_landmarks is None and len(result.hand_landmarks) > 0

            if raw_landmarks is not None:
                hand_confirm_streak += 1
                hand_miss_streak = 0
            else:
                hand_miss_streak += 1
                hand_confirm_streak = 0

            if hand_confirm_streak >= HAND_ACTIVATION_FRAMES:
                hand_confirmed_active = True
            elif hand_miss_streak >= HAND_DEACTIVATION_FRAMES:
                hand_confirmed_active = False

            landmarks = raw_landmarks if hand_confirmed_active else None

            volume_percent_display = None
            brightness_percent_display = None
            adjustment_locked = False

            if landmarks is None:
                volume_ratio_smooth = None
                brightness_ratio_smooth = None
                spread_ratio_smooth = None
                screenshot_debounce_count = 0
                screenshot_active = False
            else:
                draw_landmarks(frame, landmarks)

                spread = fingertip_spread_ratio(landmarks)
                if spread is not None:
                    spread_ratio_smooth = ema(spread_ratio_smooth, spread, SMOOTHING_ALPHA)

                is_pinched_all = (
                    spread_ratio_smooth is not None
                    and spread_ratio_smooth < SCREENSHOT_SPREAD_THRESHOLD
                )
                screenshot_debounce_count = (
                    min(screenshot_debounce_count + 1, SCREENSHOT_DEBOUNCE_FRAMES)
                    if is_pinched_all
                    else 0
                )
                debounced_active = screenshot_debounce_count >= SCREENSHOT_DEBOUNCE_FRAMES

                now = time.time()
                if (
                    debounced_active
                    and not screenshot_active
                    and (now - last_screenshot_time) >= SCREENSHOT_COOLDOWN_SECONDS
                ):
                    path = screenshot_taker.capture()
                    status_text = f"SS alindi: {path.name}"
                    last_screenshot_time = now
                screenshot_active = debounced_active

                # Ring + pinky act as a lock switch: curl them in to unlock the
                # sliders, extend either one to freeze volume/brightness in place.
                ring_open = is_finger_open(landmarks, RING_TIP, RING_PIP)
                pinky_open = is_finger_open(landmarks, PINKY_TIP, PINKY_PIP)
                adjustment_locked = ring_open or pinky_open

                # Freeze volume/brightness while the screenshot pose is held (so a
                # closing fist doesn't also yank both sliders down to zero) or while
                # ring/pinky are extended (lock switch open).
                if not debounced_active and not adjustment_locked:
                    vol_ratio = pinch_ratio(landmarks, THUMB_TIP, INDEX_TIP)
                    if vol_ratio is not None:
                        volume_ratio_smooth = ema(volume_ratio_smooth, vol_ratio, SMOOTHING_ALPHA)
                        percent = ratio_to_percent(volume_ratio_smooth)
                        volume_percent_display = percent
                        if last_volume_percent is None or abs(percent - last_volume_percent) >= VOLUME_MIN_DELTA:
                            last_volume_percent = volume_ctrl.set_level(percent)

                    bri_ratio = pinch_ratio(landmarks, THUMB_TIP, MIDDLE_TIP)
                    if bri_ratio is not None:
                        brightness_ratio_smooth = ema(brightness_ratio_smooth, bri_ratio, SMOOTHING_ALPHA)
                        percent_b = ratio_to_percent(brightness_ratio_smooth)
                        brightness_percent_display = percent_b
                        if (now - last_brightness_update_time) >= BRIGHTNESS_UPDATE_INTERVAL and (
                            last_brightness_percent is None
                            or abs(percent_b - last_brightness_percent) >= BRIGHTNESS_MIN_DELTA
                        ):
                            last_brightness_percent = brightness_ctrl.set_level(percent_b)
                            last_brightness_update_time = now
                else:
                    volume_percent_display = last_volume_percent
                    brightness_percent_display = last_brightness_percent

            vol_text = f"{volume_percent_display:.0f}%" if volume_percent_display is not None else "-"
            bri_text = f"{brightness_percent_display:.0f}%" if brightness_percent_display is not None else "-"
            cv2.putText(frame, f"SES (basparmak-isaret): {vol_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"PARLAKLIK (basparmak-orta): {bri_text}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, status_text, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            if other_hand_visible:
                cv2.putText(frame, "Diger el goz ardi ediliyor", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            elif raw_landmarks is not None and not hand_confirmed_active:
                cv2.putText(frame, f"El onaylaniyor... ({hand_confirm_streak}/{HAND_ACTIVATION_FRAMES})",
                            (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            if adjustment_locked:
                cv2.putText(frame, "KILIT: yuzuk/serce parmak acik", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "Cikis: q", (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Finger Move", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
