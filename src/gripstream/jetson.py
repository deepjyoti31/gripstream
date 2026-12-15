"""Facts about the machine gripstream runs on, with NVIDIA Jetson boards in mind.

    from gripstream.jetson import board_info, default_memory_budget
    board_info()             # {"machine": "aarch64", "jetson": True, "model": "...", ...}
    default_memory_budget()  # bytes `gripstream pack --workers auto` stays under

Jetson boards share one pool of memory between the CPU and the GPU (8 GB on a Xavier NX), and
the desktop, the GPU driver and CUDA take a good part of it, so the default pack budget there is
set from the memory that is actually available rather than from the total. Everything here reads
files under `/proc`, `/etc` and `/sys`; nothing imports CUDA or NVIDIA libraries. `root` lets
tests point the readers at a fake file tree.
"""

from __future__ import annotations

import os
import platform
import re
from pathlib import Path
from typing import Any

# Jetson Linux (L4T) release -> JetPack release, for boards without the nvidia-jetpack
# package installed (the package version is used when it is there).
L4T_TO_JETPACK: dict[str, str] = {
    "32.6": "4.6",
    "32.7": "4.6.x",
    "34.1": "5.0 DP",
    "35.1": "5.0.2",
    "35.2": "5.1",
    "35.3": "5.1.1",
    "35.4": "5.1.2",
    "35.5": "5.1.3",
    "35.6": "5.1.4",
    "36.2": "6.0 DP",
    "36.3": "6.0",
    "36.4": "6.1",
}

_RELEASE_RE = re.compile(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)")


def _read(root: Path, path: str) -> str | None:
    try:
        return (root / path.lstrip("/")).read_text(errors="replace")
    except OSError:
        return None


def l4t_release(root: str | Path = "/") -> str | None:
    """Jetson Linux release, e.g. "35.4.1", from /etc/nv_tegra_release (None off Jetson)."""
    text = _read(Path(root), "/etc/nv_tegra_release")
    if not text:
        return None
    m = _RELEASE_RE.search(text)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def jetpack_release(root: str | Path = "/") -> str | None:
    """JetPack release: the nvidia-jetpack package version if installed, else from L4T."""
    status = _read(Path(root), "/var/lib/dpkg/status")
    if status:
        for block in status.split("\n\n"):
            if re.search(r"^Package: nvidia-jetpack$", block, re.M):
                m = re.search(r"^Version: ([^\s-]+)", block, re.M)
                if m:
                    return m.group(1)
    l4t = l4t_release(root)
    if l4t is None:
        return None
    return L4T_TO_JETPACK.get(".".join(l4t.split(".")[:2]))


def board_model(root: str | Path = "/") -> str | None:
    """The device tree model string, e.g. "NVIDIA Jetson Xavier NX Developer Kit"."""
    text = _read(Path(root), "/proc/device-tree/model")
    return text.strip("\x00\n ") if text else None


def is_jetson(root: str | Path = "/") -> bool:
    model = board_model(root) or ""
    return l4t_release(root) is not None or "jetson" in model.lower()


def meminfo(root: str | Path = "/") -> dict[str, int]:
    """Fields of /proc/meminfo in bytes (MemTotal, MemAvailable, SwapTotal, ...)."""
    out: dict[str, int] = {}
    text = _read(Path(root), "/proc/meminfo") or ""
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*(kB)?", line)
        if m:
            out[m.group(1)] = int(m.group(2)) * (1024 if m.group(3) else 1)
    return out


def cuda_version(root: str | Path = "/") -> str | None:
    """CUDA toolkit version from /usr/local/cuda (JetPack installs it there)."""
    r = Path(root)
    text = _read(r, "/usr/local/cuda/version.json")
    if text:
        m = re.search(r'"cuda"\s*:\s*\{[^}]*"version"\s*:\s*"([\d.]+)"', text)
        if m:
            return m.group(1)
    text = _read(r, "/usr/local/cuda/version.txt")
    if text:
        m = re.search(r"([\d]+\.[\d.]+)", text)
        if m:
            return m.group(1)
    return None


def power_mode(root: str | Path = "/") -> str | None:
    """The nvpmodel power mode name, e.g. "MODE_20W_6CORE" (from /etc/nvpmodel.conf)."""
    r = Path(root)
    conf = _read(r, "/etc/nvpmodel.conf")
    status = _read(r, "/var/lib/nvpmodel/status")
    if not conf or not status:
        return None
    m = re.search(r"pmode:(\d+)", status)
    if not m:
        return None
    for mid, name in re.findall(r"<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=(\S+?)\s*>", conf):
        if int(mid) == int(m.group(1)):
            return str(name)
    return f"mode {int(m.group(1))}"


def board_info(root: str | Path = "/") -> dict[str, Any]:
    """Everything above in one dict (for `gripstream system` and the Jetson check)."""
    mem = meminfo(root)
    jetson = is_jetson(root)
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "memory_bytes": mem.get("MemTotal"),
        "memory_available_bytes": mem.get("MemAvailable"),
        "swap_bytes": mem.get("SwapTotal"),
        "jetson": jetson,
        "model": board_model(root),
        "l4t": l4t_release(root),
        "jetpack": jetpack_release(root) if jetson else None,
        "cuda": cuda_version(root) if jetson else None,
        "power_mode": power_mode(root) if jetson else None,
    }


# Default `--memory-budget` (see `gripstream.format.writer.plan_read_ahead`).
BUDGET_SHARE = 0.6  # of physical memory, on ordinary machines
JETSON_BUDGET_SHARE = 0.5  # of physical memory, on boards whose GPU shares it
JETSON_AVAILABLE_SHARE = 0.75  # of the memory available right now, on those boards


def default_memory_budget(root: str | Path = "/") -> int:
    """Bytes a pack with `--workers auto` plans to stay under.

    Ordinary machines: 60% of physical memory. Jetson boards: the smaller of half the physical
    memory and three quarters of what is available now, because the GPU, the desktop and
    CUDA contexts draw on the same memory (on an 8 GB Xavier NX this comes to about 3.5 GB,
    which packs one large camera episode at a time and reads small ones ahead). 8 GB if
    memory cannot be read.
    """
    mem = meminfo(root)
    total = mem.get("MemTotal")
    if not total:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            return 8 * 1024**3
    if is_jetson(root):
        avail = mem.get("MemAvailable", total)
        return int(min(total * JETSON_BUDGET_SHARE, avail * JETSON_AVAILABLE_SHARE))
    return int(total * BUDGET_SHARE)


# extra -> modules it brings (the first one's version is reported)
EXTRAS: dict[str, tuple[str, ...]] = {
    "video": ("av",),
    "compress": ("zstandard", "msgpack"),
    "hdf5": ("h5py", "PIL"),
    "lerobot": ("pyarrow", "PIL"),
    "zarr": ("zarr",),
    "ros": ("rosbags", "PIL"),
    "rlds": ("google_crc32c", "PIL"),
    "remote": ("fsspec", "aiohttp"),
    "hub": ("huggingface_hub",),
    "torch": ("torch",),
    "jax": ("jax",),
    "label": ("transformers", "torch"),
}


def _dist_version(module: str, mod: Any) -> str:
    from importlib import metadata

    dist = {"PIL": "pillow", "google_crc32c": "google-crc32c"}.get(module, module)
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return str(getattr(mod, "__version__", "?"))


def extras_status() -> dict[str, dict[str, Any]]:
    """Which optional extras import here: `{extra: {"ok": bool, "version" or "error": str}}`."""
    import importlib

    out: dict[str, dict[str, Any]] = {}
    for extra, modules in EXTRAS.items():
        entry: dict[str, Any] = {"ok": True}
        for i, name in enumerate(modules):
            try:
                mod = importlib.import_module(name)
            except Exception as e:  # noqa: BLE001
                entry = {"ok": False, "error": f"{name}: {type(e).__name__}: {e}"[:200]}
                break
            if i == 0:
                entry["version"] = _dist_version(name, mod)
        out[extra] = entry
    return out


def video_codecs() -> dict[str, bool]:
    """FFmpeg encoders and decoders gripstream uses, and whether this PyAV build has them."""
    try:
        import av
    except ImportError:
        return {}
    names = ("libx264", "libsvtav1", "ffv1", "h264", "libdav1d", "hevc")
    return {n: n in av.codecs_available for n in names}
