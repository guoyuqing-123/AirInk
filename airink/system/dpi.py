import ctypes
from ctypes import wintypes
import sys
import logging

logger = logging.getLogger(__name__)

PROCESS_PER_MONITOR_DPI_AWARE = 2
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)


def set_per_monitor_dpi_v2() -> bool:
    """Enable Per-Monitor V2 DPI awareness on Windows."""
    if not sys.platform.startswith("win"):
        return False
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE)
        return True
    except AttributeError:
        pass
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        )
        return True
    except Exception as e:
        logger.warning("Failed to set DPI awareness: %s", e)
        return False


def get_virtual_screen_rect():
    """Get the combined bounding rect of all monitors in physical pixels."""
    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79
    sm_cx = ctypes.windll.user32.GetSystemMetrics
    x = sm_cx(SM_XVIRTUALSCREEN)
    y = sm_cx(SM_YVIRTUALSCREEN)
    w = sm_cx(SM_CXVIRTUALSCREEN)
    h = sm_cx(SM_CYVIRTUALSCREEN)
    return (x, y, w, h)


def get_primary_monitor_rect():
    """Get the primary monitor rect in physical pixels."""
    SM_CXSCREEN = 0
    SM_CYSCREEN = 1
    w = ctypes.windll.user32.GetSystemMetrics(SM_CXSCREEN)
    h = ctypes.windll.user32.GetSystemMetrics(SM_CYSCREEN)
    return (0, 0, w, h)


def enum_monitors():
    """Enumerate all monitors returning list of (left, top, right, bottom)."""
    import ctypes
    from ctypes import wintypes

    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )

    monitors = []

    def _callback(hmon, hdc, lprc, lparam):
        r = lprc.contents
        monitors.append((r.left, r.top, r.right, r.bottom))
        return True

    ctypes.windll.user32.EnumDisplayMonitors(
        0, 0, MONITORENUMPROC(_callback), 0
    )
    return monitors