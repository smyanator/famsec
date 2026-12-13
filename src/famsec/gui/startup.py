"""Stdlib-only startup diagnostics shared by FAMSEC (Qt) and FAMSEC Lite (Tk).

This module must never import NumPy, pandas, matplotlib, openpyxl, PySide6, or
any other package that loads native DLLs at import time. It provides:

* :class:`StartupLog`: a checkpoint log (``FAMSEC_startup.log``) where every line is
  written with ``flush()`` + ``os.fsync()``. If a native ``0xC0000005`` access
  violation kills the process, the last ``BEGIN`` line without a matching ``OK``
  names the exact stage. On Windows, every DLL that a stage loaded is listed
  with its full path and file version, and Python's ``faulthandler`` writes the
  native fault traceback into the same file.
* :func:`preload_bundled_msvc_runtime`: on frozen Windows builds, loads the single
  bundled copy of the MSVC C++ runtime (``VCRUNTIME140*.dll`` / ``MSVCP140*.dll``)
  by absolute path before anything else can resolve an older copy from
  ``C:\\Windows\\System32``. A stale ``MSVCP140.dll`` loaded under binaries built
  with MSVC 14.40+ is a known cause of ``0xC0000005`` in ``std::mutex``.
* :func:`apply_safe_qt_rendering_defaults`: forces software OpenGL and the plain
  Windows QPA backend before ``QApplication`` exists.
* :func:`write_crash_log` / :func:`show_native_error`: report Python-level
  failures without needing Qt.
"""

from __future__ import annotations

import contextlib
import ctypes
import faulthandler
import os
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import IO

STARTUP_LOG_NAME = "FAMSEC_startup.log"
LITE_STARTUP_LOG_NAME = "FAMSEC_Lite_startup.log"
CRASH_LOG_NAME = "FAMSEC_crash.log"

# Single, deduplicated MSVC runtime set shipped at the top of ``_internal/``.
MSVC_RUNTIME_DLLS: tuple[str, ...] = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "concrt140.dll",
)

# Environment variables that force Qt onto the most conservative rendering path.
SAFE_QT_RENDERING_ENV: dict[str, str] = {
    "QT_OPENGL": "software",  # Mesa llvmpipe opengl32sw.dll, never the Intel ICD
    "QSG_RHI_BACKEND": "software",  # Qt Quick only (unused by FAMSEC widgets)
    "QT_QUICK_BACKEND": "software",  # Qt Quick software adaptation (unused)
    "QT_QPA_PLATFORM": "windows:dpiawareness=1",
}

_ACTIVE_LOG: StartupLog | None = None


def frozen_base_dir() -> Path | None:
    """Return PyInstaller's ``_MEIPASS`` (``_internal``) directory when frozen."""
    if not getattr(sys, "frozen", False):
        return None
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) if meipass else None


def _exe_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def _candidate_log_dirs() -> list[Path]:
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        # Never write inside a (code-signed) FAMSEC.app bundle.
        dirs = [Path.home() / "Library" / "Logs" / "FAMSEC"]
    else:
        dirs = [_exe_dir()]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        dirs.append(Path(local_app) / "FAMSEC")
    dirs.append(Path.home() / ".famsec")
    dirs.append(Path(tempfile.gettempdir()))
    return dirs


def _open_first_writable(name: str, mode: str) -> tuple[Path, IO[str]] | None:
    for directory in _candidate_log_dirs():
        target = directory / name
        try:
            directory.mkdir(parents=True, exist_ok=True)
            fh = target.open(mode, encoding="utf-8", errors="replace")
            return target, fh
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------------------
# Windows loaded-module enumeration (exact DLL paths + file versions)
# --------------------------------------------------------------------------------------


def _win_file_version(path: str) -> str:
    """Return the ``FileVersion`` resource of a PE file as ``a.b.c.d`` (Windows only)."""
    if sys.platform != "win32":
        return ""
    try:
        version = ctypes.WinDLL("version")
        size = version.GetFileVersionInfoSizeW(ctypes.c_wchar_p(path), None)
        if not size:
            return ""
        buf = ctypes.create_string_buffer(size)
        if not version.GetFileVersionInfoW(ctypes.c_wchar_p(path), 0, size, buf):
            return ""
        ffi_ptr = ctypes.c_void_p()
        ffi_len = ctypes.c_uint()
        if not version.VerQueryValueW(
            buf, ctypes.c_wchar_p("\\"), ctypes.byref(ffi_ptr), ctypes.byref(ffi_len)
        ):
            return ""
        # VS_FIXEDFILEINFO: dwSignature, dwStrucVersion, dwFileVersionMS, dwFileVersionLS, ...
        words = (ctypes.c_uint32 * 4).from_address(ffi_ptr.value or 0)
        ms, ls = words[2], words[3]
        return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return ""


def loaded_native_modules() -> list[str]:
    """Return full paths of every DLL currently mapped into this process (Windows only)."""
    if sys.platform != "win32":
        return []
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        enum = kernel32.K32EnumProcessModules
        enum.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HMODULE),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        enum.restype = wintypes.BOOL
        get_name = kernel32.GetModuleFileNameW
        get_name.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        get_name.restype = wintypes.DWORD

        proc = kernel32.GetCurrentProcess()
        capacity = 1024
        while True:
            arr = (wintypes.HMODULE * capacity)()
            needed = wintypes.DWORD()
            if not enum(proc, arr, ctypes.sizeof(arr), ctypes.byref(needed)):
                return []
            count = needed.value // ctypes.sizeof(wintypes.HMODULE)
            if count <= capacity:
                break
            capacity = count + 64
        paths: list[str] = []
        name_buf = ctypes.create_unicode_buffer(32768)
        for i in range(count):
            n = get_name(arr[i], name_buf, len(name_buf))
            if n:
                paths.append(name_buf.value)
        return paths
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------------------
# Checkpoint log
# --------------------------------------------------------------------------------------


class StartupLog:
    """Crash-resilient checkpoint log; every line is flushed and fsync'ed."""

    def __init__(self, path: Path | None, fh: IO[str] | None) -> None:
        self.path = path
        self._fh = fh
        self._t0 = time.perf_counter()
        self._known_modules: set[str] = set()

    @classmethod
    def open(cls, name: str = STARTUP_LOG_NAME) -> StartupLog:
        opened = _open_first_writable(name, "w")
        # The first log_new_modules() call dumps every DLL already mapped (python3x.dll,
        # the pinned MSVC runtime, ...), so the log always records their exact paths.
        return cls(*opened) if opened else cls(None, None)

    @property
    def fileno(self) -> int | None:
        if self._fh is None:
            return None
        try:
            return self._fh.fileno()
        except (OSError, ValueError):
            return None

    def write(self, line: str) -> None:
        if self._fh is None:
            return
        try:
            elapsed = time.perf_counter() - self._t0
            self._fh.write(f"[{elapsed:8.3f}s] {line}\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
        except (OSError, ValueError):
            pass

    def mark(self, message: str) -> None:
        """Write a free-form checkpoint line (used as the ``checkpoint`` callback)."""
        self.write(message)

    def log_new_modules(self) -> None:
        """Append every DLL mapped since the previous call, with its file version."""
        current = loaded_native_modules()
        for path in current:
            key = path.lower()
            if key in self._known_modules:
                continue
            self._known_modules.add(key)
            ver = _win_file_version(path)
            self.write(f"      + DLL {path}" + (f"  [v{ver}]" if ver else ""))

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """``BEGIN name`` ... ``OK name`` (or ``FAIL name``) with DLLs loaded in between."""
        self.write(f"BEGIN {name}")
        try:
            yield
        except BaseException as exc:
            self.log_new_modules()
            self.write(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            raise
        self.log_new_modules()
        self.write(f"OK    {name}")

    def enable_faulthandler(self) -> bool:
        """Route native fault tracebacks (access violations) into this log file."""
        if self._fh is None:
            return False
        try:
            faulthandler.enable(file=self._fh, all_threads=True)
            return True
        except (OSError, ValueError, RuntimeError):
            return False

    def close(self) -> None:
        if self._fh is None:
            return
        with contextlib.suppress(Exception):
            if faulthandler.is_enabled():
                faulthandler.disable()
        with contextlib.suppress(OSError, ValueError):
            self._fh.close()
        self._fh = None


RTHOOK_STAGE = "0.9:pyinstaller-runtime-hooks (FAMSEC.exe: pyi_rth_pyside6 imports QtCore)"


def early_frozen_bootstrap() -> StartupLog:
    """Run from the first PyInstaller runtime hook, *before* PyInstaller's own hooks.

    PyInstaller's ``pyi_rth_pyside6`` imports ``PySide6.QtCore`` (loading
    shiboken6, Qt6Core, and the MSVC C++ runtime) before the launcher script runs.
    Opening the checkpoint log, enabling ``faulthandler``, and pinning the bundled
    MSVC runtime here guarantees that even a crash inside that hook is recorded.
    """
    from famsec import __version__

    is_lite = "lite" in Path(sys.executable).stem.lower()
    log = StartupLog.open(LITE_STARTUP_LOG_NAME if is_lite else STARTUP_LOG_NAME)
    set_active_log(log)
    for line in describe_environment("FAMSEC Lite" if is_lite else "FAMSEC", __version__):
        log.write(line)
    log.write(f"faulthandler -> {log.path}: {log.enable_faulthandler()}")
    log.log_new_modules()
    with log.stage("0:early-bootstrap (MSVC runtime pinning, safe Qt rendering)"):
        preload_bundled_msvc_runtime(log)
        if not is_lite:
            if "--smoke-test" in sys.argv:
                os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            for key, value in apply_safe_qt_rendering_defaults().items():
                log.write(f"      set {key}={value}")
    log.write(f"BEGIN {RTHOOK_STAGE}")
    return log


def adopt_or_open_log(name: str, app_name: str, version: str) -> StartupLog:
    """Continue the log opened by :func:`early_frozen_bootstrap`, or open a new one."""
    log = _ACTIVE_LOG
    if log is not None:
        log.log_new_modules()
        log.write(f"OK    {RTHOOK_STAGE}")
        return log
    log = StartupLog.open(name)
    set_active_log(log)
    for line in describe_environment(app_name, version):
        log.write(line)
    log.write(f"faulthandler -> {log.path}: {log.enable_faulthandler()}")
    log.log_new_modules()
    return log


def set_active_log(log: StartupLog | None) -> None:
    global _ACTIVE_LOG
    _ACTIVE_LOG = log


def active_log() -> StartupLog | None:
    return _ACTIVE_LOG


def checkpoint(message: str) -> None:
    """Write to the active startup log, if one is open (no-op otherwise)."""
    if _ACTIVE_LOG is not None:
        _ACTIVE_LOG.mark(message)


def describe_environment(app_name: str, version: str) -> list[str]:
    """Header lines identifying the machine, build, and relevant environment."""
    lines = [
        f"{app_name} {version} startup log",
        f"Python {sys.version.split()[0]} ({platform.architecture()[0]}) on {platform.platform()}",
        f"Executable: {sys.executable}",
        f"Frozen: {getattr(sys, 'frozen', False)} | _MEIPASS: {getattr(sys, '_MEIPASS', None)}",
        f"argv: {sys.argv[1:]}",
    ]
    if sys.platform == "win32":
        lines.append(f"Windows: {platform.win32_ver()} {platform.win32_edition()}")
        lines.append(f"Processor: {os.environ.get('PROCESSOR_IDENTIFIER', '?')}")
    for var in (
        "QT_PLUGIN_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "QT_QPA_PLATFORM",
        "QT_OPENGL",
        "QSG_RHI_BACKEND",
        "QT_QUICK_BACKEND",
        "QT_SCALE_FACTOR",
        "QT_AUTO_SCREEN_SCALE_FACTOR",
        "PYTHONHOME",
        "PYTHONPATH",
        "MPLCONFIGDIR",
    ):
        if os.environ.get(var):
            lines.append(f"env {var}={os.environ[var]}")
    return lines


# --------------------------------------------------------------------------------------
# Windows MSVC runtime + Qt rendering hardening
# --------------------------------------------------------------------------------------


def preload_bundled_msvc_runtime(log: StartupLog | None = None) -> list[str]:
    """Pin the single bundled MSVC runtime copy before any other DLL can resolve one.

    Loading ``_internal/MSVCP140.dll`` by absolute path registers that module name in
    the process, so Qt6/shiboken6 can never bind to an older
    ``C:\\Windows\\System32\\MSVCP140.dll`` from an outdated VC++ Redistributable.
    """
    base = frozen_base_dir()
    if sys.platform != "win32" or base is None:
        return []
    with contextlib.suppress(OSError):
        os.add_dll_directory(str(base))
    loaded: list[str] = []
    for name in MSVC_RUNTIME_DLLS:
        candidate = base / name
        if not candidate.is_file():
            continue
        try:
            ctypes.WinDLL(str(candidate))
            loaded.append(name)
            if log is not None:
                ver = _win_file_version(str(candidate))
                log.write(f"      pinned {candidate}" + (f" [v{ver}]" if ver else ""))
        except OSError as exc:
            if log is not None:
                log.write(f"      could not pin {candidate}: {exc}")
    return loaded


def _is_headless_platform(value: str) -> bool:
    return value.split(":", 1)[0].strip().lower() in {"offscreen", "minimal"}


def apply_safe_qt_rendering_defaults(
    env: MutableMapping[str, str] | None = None,
    *,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Force conservative Qt rendering on Windows before ``QApplication`` is created.

    * ``QT_OPENGL=software``: any OpenGL use goes to the bundled Mesa
      ``opengl32sw.dll`` instead of the (often outdated) Intel UHD driver ICD.
    * ``QSG_RHI_BACKEND`` / ``QT_QUICK_BACKEND=software``: Qt Quick, if ever used.
    * ``QT_QPA_PLATFORM=windows:dpiawareness=1``: plain GDI-based QPA with
      system-DPI awareness (avoids per-monitor-v2 rescaling code paths).

    Headless values (``offscreen``/``minimal``) used by smoke tests are preserved.
    Set ``FAMSEC_NATIVE_RENDERING=1`` to opt out. Returns the variables applied.
    """
    target_env = os.environ if env is None else env
    plat = sys.platform if platform_name is None else platform_name
    if plat != "win32" or target_env.get("FAMSEC_NATIVE_RENDERING") == "1":
        return {}
    applied: dict[str, str] = {}
    for key, value in SAFE_QT_RENDERING_ENV.items():
        if key == "QT_QPA_PLATFORM" and _is_headless_platform(target_env.get(key, "")):
            continue
        target_env[key] = value
        applied[key] = value
    return applied


def isolate_frozen_qt_environment() -> None:
    """Force Qt6 to use ONLY the bundled PySide6 plugins when frozen."""
    base = frozen_base_dir()
    if base is None:
        return
    # PyInstaller 6 places PySide6 plugins under _internal/PySide6/plugins (Windows)
    # or _internal/PySide6/Qt/plugins (macOS/Linux).
    for candidate in (base / "PySide6" / "plugins", base / "PySide6" / "Qt" / "plugins"):
        if candidate.is_dir():
            os.environ["QT_PLUGIN_PATH"] = str(candidate)
            plat = candidate / "platforms"
            if plat.is_dir():
                os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plat)
            break

    # Remove external Qt5 / conda variables that commonly break Qt6 on Windows
    for bad_var in ("QT_QPA_PLATFORMTHEME", "QT_STYLE_OVERRIDE", "QML2_IMPORT_PATH"):
        os.environ.pop(bad_var, None)

    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        for dll_dir in (base, base / "PySide6", base / "shiboken6"):
            if dll_dir.is_dir():
                with contextlib.suppress(OSError):
                    os.add_dll_directory(str(dll_dir))


def prepare_writable_cache_dir() -> None:
    """Point Matplotlib's config/font cache at a safe writable directory."""
    if os.environ.get("MPLCONFIGDIR"):
        return
    for cand in (
        Path.home() / ".famsec" / "mplconfig",
        Path(tempfile.gettempdir()) / "famsec_mplconfig",
    ):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            os.environ["MPLCONFIGDIR"] = str(cand)
            return
        except OSError:
            continue


# --------------------------------------------------------------------------------------
# Python-level crash reporting
# --------------------------------------------------------------------------------------


def write_crash_log(tb_text: str, name: str = CRASH_LOG_NAME) -> Path | None:
    """Write a traceback plus environment diagnostics to ``FAMSEC_crash.log``."""
    disk_info = ""
    try:
        usage = shutil.disk_usage(tempfile.gettempdir())
        disk_info = (
            f"Temp dir: {tempfile.gettempdir()} ({usage.free / (1024 * 1024):.1f} MB free)\n"
        )
    except OSError:
        pass
    header = (
        "FAMSEC Startup Error\n"
        f"Platform: {sys.platform} | Python: {sys.version}\n"
        f"Executable: {sys.executable}\n"
        f"Frozen: {getattr(sys, 'frozen', False)} | _MEIPASS: {getattr(sys, '_MEIPASS', None)}\n"
        f"QT_PLUGIN_PATH: {os.environ.get('QT_PLUGIN_PATH')}\n"
        f"QT_QPA_PLATFORM_PLUGIN_PATH: {os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH')}\n"
        f"{disk_info}\n"
    )
    opened = _open_first_writable(name, "w")
    if opened is None:
        return None
    target, fh = opened
    try:
        with fh:
            fh.write(header + tb_text)
        return target
    except OSError:
        return None


def show_native_error(title: str, message: str) -> None:
    """Display a native error dialog without requiring Qt or Tk."""
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
            return
        except Exception:  # noqa: BLE001
            pass
    sys.stderr.write(f"{title}\n{message}\n")
