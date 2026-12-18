# 🕹️ PyForge2.5D (`pyforge25d`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pygame-CE](https://img.shields.io/badge/Pygame--CE-2.4%2B-00A86B)](https://pyga.me/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Drakonosinc/PyForge2.5D)

**PyForge2.5D** (`import pyforge25d`) is a 100% game-agnostic, modular **2.5D / pseudo-3D rendering library for Pygame & NumPy** (zero OpenGL), part of the **PyForge** ecosystem alongside [`PyForgeUI`](https://github.com/Drakonosinc/PyForgeUI), [`PyForgeFX`](https://github.com/Drakonosinc/PyForgeFX), [`PyForgeAI`](https://github.com/Drakonosinc/PyForgeAI), and [`PyForge3D`](https://github.com/Drakonosinc/PyForge3D).

Every renderer outputs directly to any standard `pygame.Surface` so you can layer HUDs, menus, and particle effects cleanly on top, and includes an optional **C99 native accelerator** (`_native_25d.c` — prebuilt in binary wheels or auto-compiled on import) with a 100% portable vectorized NumPy fallback.

---

## ✨ Four Modular 2.5D Engines

| Submodule | Style | Highlights |
| :--- | :--- | :--- |
| **`pyforge25d.raycaster`** | *DOOM / Wolfenstein 3D* | Textured DDA walls, recessed animated **sliding doors**, perspective **floor & ceiling casting**, Y-shear look & eye height, up to 16 nearest dynamic `PointLight25D`s (3D `z`), linear fog, C99/NumPy Z-buffered **1/4/8-angle billboards**, swept sliding circle collision & minimap |
| **`pyforge25d.stacking`** | *Volumetric Sprite Stacking* | Bottom-to-top 2D RGBA slice stacking, horizontal/vertical spritesheet slicing, **LRU angle-quantized rotation cache**, camera pan/zoom/rotation/tilt, size-aware culling, and soft footprint drop shadows |
| **`pyforge25d.mode7`** | *SNES Mode-7 & OutRun* | Perspective Mode-7 ground plane with depth-sorted sprites & fog **plus** a classic **OutRun** segmented curved/hilly highway renderer (`RoadTrack.close()` loop helper), hill-crest horizon clipping & roadside props |
| **`pyforge25d.isometric`** | *Isometric 2.5D & Bridges* | Unit-stacked `(gx, gy, z)` elevation blocks & overhangs, **pre-warped textured face surface cache**, hidden-block culling, painter-order entities with shadows, brightening/darkening dynamic point lights, and fast height-aware mouse picking |

All four engines share **`pyforge25d.core`**: `Texture25D`, 11 zero-asset `ProceduralTextures`, `Fog25D`, `AmbientLight25D`, `PointLight25D`, `PixelBuffer`, and `native_bridge`.

> **Performance Tip (`IsoMap` & `Texture25D`):** Share `Texture25D` instances across tiles in `IsoMap` so `IsoRenderer`'s pre-warped block surface cache achieves near-100% cache hits. If you mutate `tex.rgb` or `tex.alpha` in place, caches detect the change automatically (and you can call `tex.mark_dirty()` explicitly if desired).

---

## 🚀 Installation

```bash
git clone https://github.com/Drakonosinc/PyForge2.5D.git
cd PyForge2.5D
pip install -e .
```

*(Prebuilt wheels bundle the compiled C99 accelerator. When installing from source with `gcc`, `clang`, `cc`, or MSVC `cl` on `PATH`, `_native_25d.c` compiles automatically into an ABI/hash-tagged cache on first import; otherwise `pyforge25d` falls back transparently to pure vectorized NumPy.)*

---

## ⚡ Quickstart

```python
import pygame
import pyforge25d as pf

pygame.init()
screen = pygame.display.set_mode((960, 540))

gmap = pf.GridMap([
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1],
], default_floor_id=2, default_ceiling_id=3)

textures = {
    1: pf.ProceduralTextures.brick(64),
    2: pf.ProceduralTextures.tile_floor(64),
    3: pf.ProceduralTextures.stone(64),
}
camera = pf.RayCamera(x=2.0, y=2.0, angle=0.3)
renderer = pf.RaycasterRenderer(textures, ambient=pf.AmbientLight25D(0.35))
lights = [pf.PointLight25D(2.8, 2.2, radius=5.0, intensity=1.4)]

renderer.render(screen, camera, gmap, lights=lights)
pygame.display.flip()
```

---

## 🎮 Interactive 4-in-1 Showcase, Tests & Benchmarks

Run the playable 4-engine showcase (press **`[1]`–`[4]`** to switch engines live, **`[N]`** to toggle C99 vs NumPy):

```bash
python -m pyforge25d
# or:
python demo_25d_showcase.py
```

Run the headless test suite:

```bash
python -m unittest discover -s tests -v
```

Run the FPS benchmark (`960x540`, C99 vs NumPy):

```bash
python benchmarks/bench_pyforge25d.py
```

---

## 📄 License

Licensed under the [MIT License](LICENSE).

## 👤 Author

Developed by [Drakonosinc](https://github.com/Drakonosinc)
