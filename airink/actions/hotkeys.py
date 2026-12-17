from __future__ import annotations
import ctypes
from ctypes import wintypes
import sys
import threading
import logging
from typing import Callable, Optional, Dict

logger = logging.getLogger(__name__)


MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Parse "Ctrl+Alt+P" → (modifiers, vk_code). Not case sensitive."""
    parts = [p.strip().lower() for p in spec.split("+")]
    mod = 0
    vk = 0
    vk_map = {
        "p": 0x50, "q": 0x51, "1": 0x31, "2": 0x32, "z": 0x5A,
        "tab": 0x09, "space": 0x20, "escape": 0x1B,
    }
    key = parts[-1]
    if key in vk_map:
        vk = vk_map[key]
    elif len(key) == 1:
        vk = ord(key.upper())
    else:
        raise ValueError(f"Unknown key in hotkey spec: {key}")

    for m in parts[:-1]:
        if m in ("ctrl", "control"):
            mod |= MOD_CONTROL
        elif m == "alt":
            mod |= MOD_ALT
        elif m == "shift":
            mod |= MOD_SHIFT
        elif m == "win":
            mod |= MOD_WIN
    return mod, vk


class GlobalHotkeys:
    """Simple RegisterHotKey-based global hotkey listener running on a separate thread."""

    def __init__(self, hwnd: Optional[int] = None):
        self._handles: Dict[int, Callable] = {}
        self._next_id = 1
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._hwnd = hwnd or self._create_message_window()

    @staticmethod
    def _create_message_window() -> int:
        if not sys.platform.startswith("win"):
            return 0
        return ctypes.windll.user32.GetMessageW(None, 0, 0, 0) if False else 0

    def register(self, id_key: str, spec: str, callback: Callable[[], None]) -> bool:
        if not sys.platform.startswith("win"):
            logger.warning("RegisterHotKey only available on Windows")
            return False
        mod, vk = parse_hotkey(spec)
        hid = self._next_id
        self._next_id += 1
        ok = ctypes.windll.user32.RegisterHotKey(self._hwnd, hid, mod | MOD_NOREPEAT, vk)
        if ok:
            self._handles[hid] = callback
            logger.info("Registered hotkey %s (%s)", id_key, spec)
            if not self._running:
                self._start_loop()
            return True
        else:
            logger.error("Failed to register hotkey %s (spec=%s)", id_key, spec)
            return False

    def unregister_all(self):
        if not sys.platform.startswith("win"):
            return
        for hid in list(self._handles.keys()):
            ctypes.windll.user32.UnregisterHotKey(self._hwnd, hid)
        self._handles.clear()

    def _start_loop(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="Hotkeys")
        self._thread.start()

    def _loop(self):
        import ctypes
        from ctypes import wintypes
        MSG = wintypes.MSG
        msg = MSG()
        WM_HOTKEY = 0x0312
        while self._running:
            bRet = ctypes.windll.user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, 1)
            if bRet:
                ctypes.windll.user32.TranslateMessage(ctypes.byref(msg))
                ctypes.windll.user32.DispatchMessageW(ctypes.byref(msg))
                hid = msg.wParam
                cb = self._handles.get(hid)
                if cb:
                    try:
                        cb()
                    except Exception as e:
                        logger.error("Hotkey callback error: %s", e)
            else:
                ctypes.windll.kernel32.Sleep(10)

    def stop(self):
        self._running = False
        self.unregister_all()