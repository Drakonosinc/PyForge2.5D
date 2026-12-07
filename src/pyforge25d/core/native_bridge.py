from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_C_SOURCE = os.path.join(_DIR, "_native_25d.c")
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_LIB_NAME = f"_pyforge25d_native{_LIB_EXT}"
_LIB_PATH = os.path.join(_DIR, _LIB_NAME)


def _get_cache_lib_path() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        cache_dir = os.path.join(base, "pyforge25d", "cache")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cache_dir = os.path.join(base, "pyforge25d")
    return os.path.join(cache_dir, _LIB_NAME)


_CACHE_LIB_PATH = _get_cache_lib_path()
NATIVE_BUILD_ERROR: str | None = None
_ACTIVE_LIB_PATH: str = _LIB_PATH
NATIVE_25D_LIB: ctypes.CDLL | None = None
HAS_NATIVE_25D: bool = False
_REBUILD_SEQ: int = 0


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
        c_i, c_vp,                       # n_lights, lights
        c_vp, c_vp, c_vp, c_vp, c_i,     # atlas_rgb, tex_offsets, tex_w, tex_h, n_tids
    ]
    lib.pf25d_render_raycast.restype = None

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


def _select_output_path(versioned: bool = False) -> str:
    global _REBUILD_SEQ
    if versioned:
        cache_dir = os.path.dirname(_CACHE_LIB_PATH)
        os.makedirs(cache_dir, exist_ok=True)
        _cleanup_stale_rebuilds(cache_dir)
        _REBUILD_SEQ += 1
        return os.path.join(cache_dir, f"_pyforge25d_native_r{os.getpid()}_{_REBUILD_SEQ}{_LIB_EXT}")
    if os.access(_DIR, os.W_OK):
        return _LIB_PATH
    os.makedirs(os.path.dirname(_CACHE_LIB_PATH), exist_ok=True)
    return _CACHE_LIB_PATH


def build_native_25d(force: bool = False) -> bool:
    """
    Auto-compile `_native_25d.c` into a local shared library using `gcc` or `clang`.
    Returns `True` on success, `False` if no C compiler is present (NumPy fallback stays active).
    """
    global NATIVE_BUILD_ERROR, _ACTIVE_LIB_PATH, NATIVE_25D_LIB, HAS_NATIVE_25D

    if not force:
        for cand in (_LIB_PATH, _CACHE_LIB_PATH):
            if _is_fresh(cand):
                try:
                    NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(cand))
                    _ACTIVE_LIB_PATH = cand
                    HAS_NATIVE_25D = True
                    return True
                except Exception:
                    pass

    if not os.path.exists(_C_SOURCE):
        NATIVE_BUILD_ERROR = "C source _native_25d.c not found"
        return False

    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:
        NATIVE_BUILD_ERROR = "No C99 compiler (gcc/clang) found; using vectorized NumPy fallback"
        return False

    # Use a versioned output filename when force-rebuilding after a library is already loaded
    # (avoids Windows DLL overwrite locks and POSIX dlopen cached-handle collisions).
    use_versioned = bool(force and NATIVE_25D_LIB is not None)
    out_paths = [_select_output_path(versioned=use_versioned)]
    if not use_versioned:
        out_paths.append(_select_output_path(versioned=True))

    base_flags = [compiler, "-O3", "-ffast-math", "-funroll-loops", "-std=c99", "-shared"]
    if sys.platform != "win32":
        base_flags.append("-fPIC")

    last_err = ""
    for out_path in out_paths:
        # Try with OpenMP multi-threading first, falling back seamlessly to single-threaded C99
        attempts = [
            base_flags + ["-fopenmp", _C_SOURCE, "-o", out_path, "-lm"],
            base_flags + [_C_SOURCE, "-o", out_path, "-lm"],
        ]
        for cmd in attempts:
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if res.returncode == 0:
                    NATIVE_25D_LIB = _configure_signatures(ctypes.CDLL(out_path))
                    _ACTIVE_LIB_PATH = out_path
                    HAS_NATIVE_25D = True
                    NATIVE_BUILD_ERROR = None
                    return True
                last_err = res.stderr.strip() or f"Compiler exited with {res.returncode}"
            except Exception as exc:
                last_err = str(exc)

    NATIVE_BUILD_ERROR = last_err
    return False


# Attempt seamless load/build once on import (never raises if no compiler is installed)
build_native_25d(force=False)
