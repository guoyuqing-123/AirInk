from __future__ import annotations
import numpy as np
from typing import Optional, Dict, Tuple


IDX_WRIST = 0
IDX_THUMB_TIP = 4
IDX_INDEX_MCP = 5
IDX_INDEX_TIP = 8
IDX_MIDDLE_MCP = 9
IDX_MIDDLE_PIP = 10
IDX_MIDDLE_TIP = 12
IDX_RING_MCP = 13
IDX_RING_TIP = 16
IDX_PINKY_MCP = 17
IDX_PINKY_TIP = 20

FINGER_TIPS = [IDX_INDEX_TIP, IDX_MIDDLE_TIP, IDX_RING_TIP, IDX_PINKY_TIP]
FINGER_MCPS = [IDX_INDEX_MCP, IDX_MIDDLE_MCP, IDX_RING_MCP, IDX_PINKY_MCP]


def palm_length(landmarks: np.ndarray) -> float:
    """Reference length: wrist → middle_mcp distance."""
    return float(np.linalg.norm(landmarks[IDX_WRIST, :2] - landmarks[IDX_MIDDLE_MCP, :2]))


def norm_distance(landmarks: np.ndarray, a: int, b: int) -> float:
    pl = palm_length(landmarks)
    if pl < 1e-6:
        return 0.0
    return float(np.linalg.norm(landmarks[a, :2] - landmarks[b, :2]) / pl)


def is_finger_extended(landmarks: np.ndarray, tip: int, pip: int, mcp: int) -> bool:
    """Classic MediaPipe finger-extended heuristic for 4 fingers (not thumb)."""
    tip_wrist = np.linalg.norm(landmarks[tip, :2] - landmarks[IDX_WRIST, :2])
    mcp_wrist = np.linalg.norm(landmarks[mcp, :2] - landmarks[IDX_WRIST, :2])
    return tip_wrist > mcp_wrist * 1.15


def thumb_extended(landmarks: np.ndarray) -> bool:
    """Thumb is extended when thumb_tip is far from index_mcp compared to thumb_ip."""
    tip_idx = norm_distance(landmarks, IDX_THUMB_TIP, IDX_INDEX_MCP)
    return tip_idx > 0.45


def finger_states(landmarks: np.ndarray) -> np.ndarray:
    """Return (5,) bool array [thumb, index, middle, ring, pinky]."""
    return np.array([
        thumb_extended(landmarks),
        is_finger_extended(landmarks, IDX_INDEX_TIP, 6, IDX_INDEX_MCP),
        is_finger_extended(landmarks, IDX_MIDDLE_TIP, IDX_MIDDLE_PIP, IDX_MIDDLE_MCP),
        is_finger_extended(landmarks, IDX_RING_TIP, 14, IDX_RING_MCP),
        is_finger_extended(landmarks, IDX_PINKY_TIP, 18, IDX_PINKY_MCP),
    ])


def extended_count(states: np.ndarray) -> int:
    return int(np.sum(states))


def pinch_ratio(landmarks: np.ndarray) -> float:
    """Normalized distance between thumb tip and index tip. Smaller = pinched."""
    return norm_distance(landmarks, IDX_THUMB_TIP, IDX_INDEX_TIP)


def index_tip(landmarks: np.ndarray) -> np.ndarray:
    return landmarks[IDX_INDEX_TIP, :2].copy()


def classify_gesture(landmarks: np.ndarray,
                     pinch_enter: float = 0.30,
                     pinch_exit: float = 0.45) -> Dict[str, bool]:
    """Return boolean feature dict describing the current hand pose.

    Fields: is_pointing, is_pinch, is_pinch_loose, is_two_finger,
            is_v_hold, is_palm_open, is_fist
    """
    pl = palm_length(landmarks)
    pinch = pinch_ratio(landmarks)
    states = finger_states(landmarks)
    ext = extended_count(states)

    thumb_e, index_e, middle_e, ring_e, pinky_e = states

    is_pinch = pinch < pinch_enter
    is_pinch_loose = pinch < pinch_exit

    is_pointing = index_e and not middle_e and not ring_e and not pinky_e
    is_two_finger = index_e and middle_e and not ring_e and not pinky_e
    is_v_hold = index_e and middle_e and (pinch < pinch_exit or (
        pl > 0 and np.linalg.norm(landmarks[IDX_INDEX_TIP, :2] - landmarks[IDX_MIDDLE_TIP, :2]) / pl > 0.35
    )) and not ring_e and not pinky_e
    is_palm_open = ext >= 4
    is_fist = ext <= 1

    return {
        "is_pointing": bool(is_pointing),
        "is_pinch": bool(is_pinch),
        "is_pinch_loose": bool(is_pinch_loose),
        "is_two_finger": bool(is_two_finger),
        "is_v_hold": bool(is_v_hold),
        "is_palm_open": bool(is_palm_open),
        "is_fist": bool(is_fist),
        "pinch_ratio": float(pinch),
        "extended": ext,
        "states": states.tolist(),
    }