"""Built-in self-updater checking GitHub Releases for newer FAMSEC builds.

Supports:
- Frozen Windows single-file ``FAMSEC.exe`` (downloads new ``FAMSEC.exe`` to temp,
  replaces itself via a detached ``.bat`` helper after exit, and relaunches).
- Frozen macOS ``FAMSEC.app`` bundle (downloads ``FAMSEC-macOS.dmg``, mounts it,
  replaces ``FAMSEC.app`` in place via a detached shell helper, and relaunches).
- Source / pip installs (upgrades directly from GitHub via ``pip``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from famsec import __version__

GITHUB_REPO = "smyanator/famsec"
LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"


@dataclass(frozen=True)
class ReleaseInfo:
    """Metadata for a GitHub Release."""

    version: str
    tag_name: str
    html_url: str
    release_notes: str
    windows_exe_url: str | None = None
    macos_dmg_url: str | None = None


def parse_version(raw: str) -> tuple[int, ...]:
    """Parse a semantic version string such as ``'v0.1.2'`` into ``(0, 1, 2)``."""
    cleaned = raw.strip().lstrip("vV")
    nums = [int(m) for m in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote: str, current: str = __version__) -> bool:
    """Return True if ``remote`` is strictly newer than ``current``."""
    r_parts = parse_version(remote)
    c_parts = parse_version(current)
    max_len = max(len(r_parts), len(c_parts))
    r_pad = r_parts + (0,) * (max_len - len(r_parts))
    c_pad = c_parts + (0,) * (max_len - len(c_parts))
    return r_pad > c_pad


def check_for_update(
    *,
    current_version: str = __version__,
    timeout_sec: float = 5.0,
) -> ReleaseInfo | None:
    """Query GitHub Releases and return ``ReleaseInfo`` if a newer release exists."""
    req = urllib.request.Request(
        LATEST_RELEASE_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"famsec/{current_version}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
        payload = json.loads(resp.read().decode("utf-8"))

    tag = str(payload.get("tag_name", "")).strip()
    if not tag or not is_newer_version(tag, current_version):
        return None

    win_url: str | None = None
    mac_url: str | None = None
    for asset in payload.get("assets", []):
        name = str(asset.get("name", ""))
        dl = str(asset.get("browser_download_url", ""))
        if name.lower() == "famsec.exe":
            win_url = dl
        elif name.lower().endswith(".dmg"):
            mac_url = dl

    return ReleaseInfo(
        version=tag.lstrip("vV"),
        tag_name=tag,
        html_url=str(payload.get("html_url", f"https://github.com/{GITHUB_REPO}/releases")),
        release_notes=str(payload.get("body") or "").strip(),
        windows_exe_url=win_url,
        macos_dmg_url=mac_url,
    )


def download_file(
    url: str,
    dest: Path,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout_sec: float = 60.0,
) -> Path:
    """Stream-download ``url`` to ``dest``, invoking ``progress_cb(done, total)``."""
    req = urllib.request.Request(url, headers={"User-Agent": f"famsec/{__version__}"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress_cb is not None:
                    progress_cb(done, total)
    return dest


def _find_macos_app_bundle(exe_path: Path) -> Path | None:
    """Locate enclosing ``*.app`` bundle when running from a frozen macOS PyInstaller app."""
    for parent in exe_path.parents:
        if parent.suffix == ".app":
            return parent
    return None


def apply_update_and_relaunch(
    release: ReleaseInfo,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
) -> str:
    """Download and apply ``release`` for the current platform.

    Returns a short status message. For frozen Windows/macOS bundles, spawns a
    detached updater script that replaces the app after this process exits and
    relaunches the updated version (caller should exit immediately afterward).
    """
    is_frozen = bool(getattr(sys, "frozen", False))
    pid = os.getpid()
    tmp_dir = Path(tempfile.mkdtemp(prefix="famsec_update_"))

    if is_frozen and sys.platform == "win32":
        if not release.windows_exe_url:
            raise RuntimeError("No FAMSEC.exe asset found in the latest GitHub release.")
        current_exe = Path(sys.executable).resolve()
        new_exe = tmp_dir / "FAMSEC_new.exe"
        download_file(release.windows_exe_url, new_exe, progress_cb=progress_cb)

        bat = tmp_dir / "apply_update.bat"
        bat.write_text(
            "@echo off\n"
            "setlocal\n"
            f":waitloop\n"
            f'tasklist /FI "PID eq {pid}" 2>nul | find "{pid}" >nul\n'
            "if not errorlevel 1 (\n"
            "  timeout /t 1 /nobreak >nul\n"
            "  goto waitloop\n"
            ")\n"
            f'move /Y "{new_exe}" "{current_exe}" >nul\n'
            f'start "" "{current_exe}"\n'
            'del "%~f0"\n',
            encoding="utf-8",
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        subprocess.Popen(
            ["cmd", "/c", str(bat)],
            creationflags=creationflags,
            close_fds=True,
        )
        return "relaunch"

    if is_frozen and sys.platform == "darwin":
        if not release.macos_dmg_url:
            raise RuntimeError("No macOS .dmg asset found in the latest GitHub release.")
        app_bundle = _find_macos_app_bundle(Path(sys.executable).resolve())
        if app_bundle is None:
            raise RuntimeError("Could not locate enclosing FAMSEC.app bundle.")
        dmg_path = tmp_dir / "FAMSEC-macOS.dmg"
        download_file(release.macos_dmg_url, dmg_path, progress_cb=progress_cb)

        sh = tmp_dir / "apply_update.sh"
        sh.write_text(
            "#!/bin/bash\n"
            f"while kill -0 {pid} 2>/dev/null; do sleep 0.5; done\n"
            f'MNT=$(hdiutil attach "{dmg_path}" -nobrowse -readonly | '
            "awk '/\\/Volumes\\//{print substr($0, index($0, $3))}' | tail -n 1)\n"
            'if [ -d "$MNT/FAMSEC.app" ]; then\n'
            f'  rm -rf "{app_bundle}"\n'
            f'  cp -R "$MNT/FAMSEC.app" "{app_bundle}"\n'
            '  hdiutil detach "$MNT" -quiet || true\n'
            f'  open "{app_bundle}"\n'
            "fi\n"
            f'rm -rf "{tmp_dir}"\n',
            encoding="utf-8",
        )
        sh.chmod(0o755)
        subprocess.Popen(["/bin/bash", str(sh)], start_new_session=True, close_fds=True)
        return "relaunch"

    # Source / pip installation: upgrade directly from GitHub
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            f"git+https://github.com/{GITHUB_REPO}.git",
        ]
    )
    return "upgraded_source"
