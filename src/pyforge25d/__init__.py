"""
PyForge2.5D (`pyforge25d`) — Modular 2.5D Rendering Suite for Pygame.

Four standalone 2.5D engines sharing textures, fog, dynamic point lighting, and optional C99 acceleration:
  - `pyforge25d.raycaster`: DDA walls, sliding doors, floor/ceiling casting, directional billboards, collision
  - `pyforge25d.stacking`: Volumetric Sprite Stacking with spritesheet slicing, angle LRU cache & drop shadows
  - `pyforge25d.mode7`: SNES Mode-7 perspective ground plane & OutRun curved/hilly pseudo-3D highways
  - `pyforge25d.isometric`: Unit-stacked isometric 2.5D elevation engine with exact picking & cached faces
"""

from ._version import __version__

from .core import (
    AmbientLight25D,
    Fog25D,
    HAS_NATIVE_25D,
    NATIVE_25D_LIB,
    PixelBuffer,
    PointLight25D,
    ProceduralTextures,
    Texture25D,
    build_native_25d,
    compute_point_lighting,
)
from .isometric import IsoCamera, IsoEntity, IsoMap, IsoRenderer, IsoTile
from .mode7 import Mode7Camera, Mode7Renderer, Mode7Sprite, PseudoRoadRenderer, RoadProp, RoadSegment, RoadTrack
from .raycaster import BillboardSprite, DoorState, FirstPerson25DController, GridMap, RayCamera, RayHit, RaycasterRenderer
from .stacking import StackCamera, StackedObject, StackPrimitives, StackRenderer, VoxelSliceStack

__all__ = [
    "__version__",
    "AmbientLight25D",
    "BillboardSprite",
    "DoorState",
    "FirstPerson25DController",
    "Fog25D",
    "GridMap",
    "HAS_NATIVE_25D",
    "IsoCamera",
    "IsoEntity",
    "IsoMap",
    "IsoRenderer",
    "IsoTile",
    "Mode7Camera",
    "Mode7Renderer",
    "Mode7Sprite",
    "NATIVE_25D_LIB",
    "PixelBuffer",
    "PointLight25D",
    "ProceduralTextures",
    "PseudoRoadRenderer",
    "RayCamera",
    "RayHit",
    "RaycasterRenderer",
    "RoadProp",
    "RoadSegment",
    "RoadTrack",
    "StackCamera",
    "StackPrimitives",
    "StackRenderer",
    "StackedObject",
    "Texture25D",
    "VoxelSliceStack",
    "build_native_25d",
    "compute_point_lighting",
]
