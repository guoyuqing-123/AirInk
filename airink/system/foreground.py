import ctypes
from ctypes import wintypes
import sys
import logging

logger = logging.getLogger(__name__)


def get_foreground_window_handle() -> int:
    """Get handle of the currently foreground window."""
    if not sys.platform.startswith("win"):
        return 0
    return ctypes.windll.user32.GetForegroundWindow()


def get_foreground_process_name() -> str:
    """Get the executable name of the foreground process (lowercase, with .exe)."""
    if not sys.platform.startswith("win"):
        return ""
    try:
        hwnd = get_foreground_window_handle()
        if not hwnd:
            return ""
        pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0:
            return ""
        import psutil
        proc = psutil.Process(pid.value)
        return proc.name().lower()
    except Exception as e:
        logger.debug("Failed to get foreground process: %s", e)
        return ""


def is_airink_foreground(self_handles: list) -> bool:
    """Check if one of AirInk's own windows is in the foreground."""
    hwnd = get_foreground_window_handle()
    return hwnd in self_handles


def matches_profile(process_name: str, profiles: dict) -> str | None:
    """Return the first profile key whose match_process list contains process_name."""
    if not process_name or not profiles:
        return None
    pname = process_name.lower()
    for key, profile in profiles.items():
        match_list = profile.get("match_process", [])
        if any(m.lower() == pname for m in match_list):
            return key
    return None