from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import importlib.machinery
import os
import platform
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Iterator

from .._version import __version__

_DIR = os.path.dirname(os.path.abspath(__file__))
_C_SOURCE = os.path.join(_DIR, "_native_25d.c")
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_LIB_NAME = f"_pyforge25d_native{_LIB_EXT}"
_LIB_PATH = os.path.join(_DIR, _LIB_NAME)

_BUILD_THREAD_LOCK = threading.Lock()
NATIVE_BUILD_ERROR: str | None = None
_ACTIVE_LIB_PATH: str = _LIB_PATH
NATIVE_25D_LIB: ctypes.CDLL | None = None
HAS_NATIVE_25D: bool = False
_REBUILD_SEQ: int = 0


def _source_hash() -> str:
    if not os.path.exists(_C_SOURCE):
        return "nosrc"
    h = hashlib.sha256()
    with open(_C_SOURCE, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def _abi_tag(extra_cflags: str = "") -> str:
    arch = (platform.machine() or "unknown").lower().replace(" ", "_")
    bits = struct.calcsize("P") * 8
    src_tag = _source_hash()
    base = f"v{__version__}_{sys.platform}_{arch}_{bits}bit_{src_tag}"
    if extra_cflags:
        cf_hash = hashlib.sha256(extra_cflags.encode("utf-8")).hexdigest()[:8]
        base = f"{base}_{cf_hash}"
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)


def _get_cache_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "pyforge25d", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "pyforge25d")


def _get_cache_lib_path(extra_cflags: str = "") -> str:
    tag = _abi_tag(extra_cflags)
    return os.path.join(_get_cache_dir(), f"_pyforge25d_native_{tag}{_LIB_EXT}")


_CACHE_LIB_PATH = _get_cache_lib_path(os.environ.get("PYFORGE25D_EXTRA_CFLAGS", "").strip())


def _prebuilt_extension_candidates() -> list[str]:
    candidates: list[str] = []
    for suf in importlib.machinery.EXTENSION_SUFFIXES:
        if suf in (".so", ".dylib", ".dll"):
            continue
        candidates.append(os.path.join(_DIR, f"_pyforge25d_native{suf}"))
    return candidates


def _sidecar_hash_path(lib_path: str) -> str:
    return f"{lib_path}.sha256"


def _read_sidecar_hash(lib_path: str) -> str | None:
    sp = _sidecar_hash_path(lib_path)
    if not os.path.exists(sp):
        return None
    try:
        with open(sp, "r", encoding="ascii") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _write_sidecar_hash(lib_path: str, tag_hash: str) -> None:
    try:
        with open(_sidecar_hash_path(lib_path), "w", encoding="ascii") as fh:
            fh.write(tag_hash)
    except OSError:
        pass


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float

    lib.pf25d_render_raycast.argtypes = [
        c_vp, c_vp,                      # fb_rgb, z_buf
        c_i, c_i,                        # rw, rh
        c_vp, c_vp, c_vp, c_vp, c_vp,    # grid, door_open, door_tid, floor_grid, ceil_grid
        c_i, c_i,                        # gw, gh
        c_i, c_i, c_i, c_i,              # floor_tid, ceil_tid, do_floor, do_ceil
        c_f, c_f, c_f, c_f, c_f, c_f,    # cam_x, cam_y, cam_angle, cam_pitch, cam_z, cam_fov
        c_i, c_f, c_f, c_f, c_f, c_f,    # fog_enabled, near, far, fog_r, fog_g, fog_b
        c_f, c_f, c_f, c_f,              # amb_intensity, amb_cr, amb_cg, amb_cb
        c_i, c_vp,                       # n_lights, lights (stride 8)
        c_vp, c_vp, c_vp, c_vp, c_i,     # atlas_rgb, tex_offsets, tex_w, tex_h, n_tids
    ]
    lib.pf25d_render_raycast.restype = None

    lib.pf25d_render_sprites.argtypes = [
        c_vp, c_vp,                      # fb_rgb, z_buf
        c_i, c_i,                        # rw, rh
        c_f, c_f, c_f,                   # cam_pitch, cam_z, cam_fov
        c_i, c_f, c_f, c_f, c_f, c_f,    # fog_enabled, near, far, fog_r, fog_g, fog_b
        c_f, c_f, c_f, c_f,              # amb_intensity, amb_cr, amb_cg, amb_cb
        c_i, c_vp,                       # n_lights, lights (stride 8)
        c_i, c_vp, c_vp,                 # n_sprites, spr_data, spr_tex_idx
        c_vp, c_vp,                      # atlas_rgb, atlas_alpha
        c_vp, c_vp, c_vp, c_vp, c_i,     # tex_rgb_offsets, tex_alpha_offsets, tex_w, tex_h, n_tex
    ]
    lib.pf25d_render_sprites.restype = c_i

    lib.pf25d_render_mode7.argtypes = [
        c_vp, c_i, c_i, c_i,             # fb_rgb, rw, rh, horizon
        c_f, c_f, c_f, c_f, c_f,         # cam_x, cam_y, cam_height, cam_angle, cam_fov
        c_vp, c_i, c_i, c_i,             # tex_rgb, tw, th, wrap
        c_i, c_i, c_i,                   # border_r, border_g, border_b
        c_i, c_f, c_f, c_f, c_f, c_f,    # fog_enabled, near, far, fog_r, fog_g, fog_b
    ]
    lib.pf25d_render_mode7.restype = None
    return lib


def _is_fresh(path: str) -> bool:
    return os.path.exists(path) and (
        not os.path.exists(_C_SOURCE) or os.path.getmtime(path) >= os.path.getmtime(_C_SOURCE)
    )


def _cleanup_stale_rebuilds(cache_dir: str) -> None:
    if not os.path.isdir(cache_dir):
        return
    prefix = "_pyforge25d_native_r"
    for fname in os.listdir(cache_dir):
        if fname.startswith(prefix) and fname.endswith(_LIB_EXT):
            fpath = os.path.join(cache_dir, fname)
            if os.path.abspath(fpath) == os.path.abspath(_ACTIVE_LIB_PATH):
                continue
            try:
                os.remove(fpath)
            except OSError:
                pass


@contextmanager
def _file_lock(lock_path: str) -> Iterator[None]:
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with open(lock_path, "a+b") as fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            deadline = time.monotonic() + 30.0
            locked = False
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
            try:
                yield
            finally:
                if locked:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _find_compiler() -> str | None:
    return (
        shutil.which("gcc")
        or shutil.which("clang")
        or shutil.which("cc")
        or shutil.which("cl")
    )


def _build_compile_commands(
    compiler: str,
    c_source: str,
    out_path: str,
    extra_cflags: str = "",
) -> list[list[str]]:
    comp_name = os.path.basename(compiler).lower()
    if comp_name == "cl" or comp_name.startswith("cl."):
        obj_path = f"{out_path}.obj"
        return [[compiler, "/nologo", "/O2", "/LD", c_source, f"/Fe:{out_path}", f"/Fo:{obj_path}"]]

    opt_flags = shlex.split(extra_cflags) if extra_cflags else ["-O3", "-ffast-math", "-funroll-loops"]
    base_flags = [compiler, *opt_flags, "-std=c99", "-shared"]
    if sys.platform != "win32":
        base_flags.append("-fPIC")
    if extra_cflags:
        return [base_flags + [c_source, "-o", out_path, "-lm"]]
    return [
        base_flags + ["-fopenmp", c_source, "-o", out_path, "-lm"],
        base_flags + [c_source, "-o", out_path, "-lm"],
    ]


def _cleanup_msvc_artifacts(tmp_out: str) -> None:
    stem, _ = os.path.splitext(tmp_out)
    for ext in (".obj", ".exp", ".lib"):
        for cand in (f"{tmp_out}{ext}", f"{stem}{ext}"):
            if os.path.exists(cand):
                try:
                    os.remove(cand)
                except OSError:
                    pass


def _select_target_paths(versioned: bool, cache_lib_path: str) -> list[str]:
    global _REBUILD_SEQ
    cache_dir = os.path.dirname(cache_lib_path)
    os.makedirs(cache_dir, exist_ok=True)
    if versioned:
        _cleanup_stale_rebuilds(cache_dir)
        _REBUILD_SEQ += 1
        return [os.path.join(cache_dir, f"_pyforge25d_native_r{os.getpid()}_{_REBUILD_SEQ}{_LIB_EXT}")]
    paths = [cache_lib_path]
    if os.access(_DIR, os.W_OK):
        paths.insert(0, _LIB_PATH)
    return paths


def build_native_25d(force: bool = False) -> bool:
    """
    Load a prebuilt wheel extension or auto-compile `_native_25d.c` into an
    ABI/source-hash tagged shared library using `gcc`, `clang`, `cc`, or MSVC `cl`.
    Returns `True` on success, `False` if disabled or no C compiler is present.
    """
    global NATIVE_BUILD_ERROR, _ACTIVE_LIB_PATH, NATIVE_25D_LIB, HAS_NATIVE_25D, _CACHE_LIB_PATH

    if os.environ.get("PYFORGE25D_NO_NATIVE", "").strip().lower() in ("1", "true", "yes"):
        NATIVE_25D_LIB = None
        HAS_NATIVE_25D = False
        NATIVE_BUILD_ERROR = "Disabled via PYFORGE25D_NO_NATIVE"
        return False

    extra_cflags = os.environ.get("PYFORGE25D_EXTRA_CFLAGS", "").strip()
    cache_lib_path = _get_cache_lib_path(extra_cflags)
    _CACHE_LIB_PATH = cache_lib_path
    expected_tag = _abi_tag(extra_cflags)

    with _BUILD_THREAD_LOCK:
        if not force:
            # 1. Prebuilt wheel extension (zero compile at import)
            for cand in _prebuilt_extension_candidates():
                if os.path.exists(cand):
                    try:
                        NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(cand))
                        _ACTIVE_LIB_PATH = cand
                        HAS_NATIVE_25D = True
                        NATIVE_BUILD_ERROR = None
                        return True
                    except Exception:
                        pass

            # 2. Hash/ABI-tagged user cache binary (or local dev library with matching sidecar hash)
            if os.path.exists(cache_lib_path):
                try:
                    NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(cache_lib_path))
                    _ACTIVE_LIB_PATH = cache_lib_path
                    HAS_NATIVE_25D = True
                    NATIVE_BUILD_ERROR = None
                    return True
                except Exception:
                    pass

            if not extra_cflags and _is_fresh(_LIB_PATH) and _read_sidecar_hash(_LIB_PATH) == expected_tag:
                try:
                    NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(_LIB_PATH))
                    _ACTIVE_LIB_PATH = _LIB_PATH
                    HAS_NATIVE_25D = True
                    NATIVE_BUILD_ERROR = None
                    return True
                except Exception:
                    pass

        if not os.path.exists(_C_SOURCE):
            NATIVE_BUILD_ERROR = "C source _native_25d.c not found"
            return False

        compiler = _find_compiler()
        if compiler is None:
            NATIVE_BUILD_ERROR = "No C99 compiler (gcc/clang/cc/cl) found; using vectorized NumPy fallback"
            return False

        cache_dir = _get_cache_dir()
        lock_path = os.path.join(cache_dir, "_build.lock")
        use_versioned = bool(force and NATIVE_25D_LIB is not None)

        with _file_lock(lock_path):
            if not force and os.path.exists(cache_lib_path):
                try:
                    NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(cache_lib_path))
                    _ACTIVE_LIB_PATH = cache_lib_path
                    HAS_NATIVE_25D = True
                    NATIVE_BUILD_ERROR = None
                    return True
                except Exception:
                    pass

            out_paths = _select_target_paths(use_versioned, cache_lib_path)
            if not use_versioned:
                out_paths.extend(_select_target_paths(True, cache_lib_path))

            last_err = ""
            for target_path in out_paths:
                tmp_out = os.path.join(
                    os.path.dirname(target_path),
                    f".tmp_{os.getpid()}_{threading.get_ident()}_{os.path.basename(target_path)}",
                )
                for cmd in _build_compile_commands(compiler, _C_SOURCE, tmp_out, extra_cflags=extra_cflags):
                    try:
                        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                        if res.returncode == 0 and os.path.exists(tmp_out):
                            try:
                                os.replace(tmp_out, target_path)
                            except OSError:
                                target_path = tmp_out
                            _cleanup_msvc_artifacts(tmp_out)
                            _write_sidecar_hash(target_path, expected_tag)
                            NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(target_path))
                            _ACTIVE_LIB_PATH = target_path
                            HAS_NATIVE_25D = True
                            NATIVE_BUILD_ERROR = None
                            return True
                        last_err = (res.stderr or res.stdout).strip() or f"Compiler exited with {res.returncode}"
                    except Exception as exc:
                        last_err = str(exc)
                    finally:
                        _cleanup_msvc_artifacts(tmp_out)
                        if os.path.exists(tmp_out):
                            try:
                                os.remove(tmp_out)
                            except OSError:
                                pass

        NATIVE_BUILD_ERROR = last_err
        return False


# Attempt seamless load/build once on import (never raises if no compiler is installed)
build_native_25d(force=False)
