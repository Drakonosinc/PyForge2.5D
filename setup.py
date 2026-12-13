from __future__ import annotations

import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, ExecError, PlatformError


class OptionalBuildExt(build_ext):
    """Build the C99 extension when a compiler is available, or fall back gracefully to pure NumPy."""

    def run(self) -> None:
        try:
            super().run()
        except (CCompilerError, ExecError, PlatformError, OSError) as exc:
            if os.environ.get("PYFORGE25D_REQUIRE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
                raise
            print(f"[pyforge25d] Warning: C99 extension build skipped ({exc}); using NumPy fallback.")

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except (CCompilerError, ExecError, PlatformError, OSError) as exc:
            if os.environ.get("PYFORGE25D_REQUIRE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
                raise
            print(f"[pyforge25d] Warning: skipping {ext.name} ({exc}); using NumPy fallback.")


if sys.platform == "win32":
    compile_args = ["/O2"]
else:
    compile_args = ["-O3", "-std=c99"]

ext_modules = [
    Extension(
        "pyforge25d.core._pyforge25d_native",
        sources=["src/pyforge25d/core/_native_25d.c"],
        define_macros=[("PF25D_BUILD_PYEXT", "1")],
        extra_compile_args=compile_args,
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
