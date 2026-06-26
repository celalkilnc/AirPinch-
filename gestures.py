import math

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
MIDDLE_MCP = 9
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

# Tip must be this much farther from the wrist than the lower joint to count as
# "open". Distance-based (not y-coordinate-based) so it stays correct while the
# hand is tilted, not just when held upright.
OPEN_MARGIN = 1.05


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_finger_open(landmarks, tip_idx, pip_idx):
    wrist = landmarks[WRIST]
    return distance(wrist, landmarks[tip_idx]) > distance(wrist, landmarks[pip_idx]) * OPEN_MARGIN


def hand_scale(landmarks):
    """Wrist-to-middle-finger-base distance, used to normalize other distances
    so results stay consistent regardless of how close the hand is to the camera."""
    return distance(landmarks[WRIST], landmarks[MIDDLE_MCP])


def pinch_ratio(landmarks, tip_a, tip_b):
    """Distance between two fingertips, normalized by hand scale."""
    scale = hand_scale(landmarks)
    if scale <= 1e-6:
        return None
    return distance(landmarks[tip_a], landmarks[tip_b]) / scale


def ema(previous, new_value, alpha=0.3):
    """Exponential moving average; pass previous=None to seed it with new_value."""
    return new_value if previous is None else alpha * new_value + (1 - alpha) * previous


def fingertip_spread_ratio(landmarks):
    """How far apart all five fingertips are from their shared centroid,
    normalized by hand scale. Near 0 when all fingertips are pinched together."""
    scale = hand_scale(landmarks)
    if scale <= 1e-6:
        return None
    tips = [landmarks[i] for i in FINGERTIPS]
    cx = sum(p.x for p in tips) / len(tips)
    cy = sum(p.y for p in tips) / len(tips)
    max_dist = max(math.hypot(p.x - cx, p.y - cy) for p in tips)
    return max_dist / scale
