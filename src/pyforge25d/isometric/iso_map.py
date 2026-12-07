from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator
from ..core.texture import Texture25D


@dataclass
class IsoTile:
    """
    Unit-height isometric block occupying `[gx, gx+1) x [gy, gy+1) x [z, z+1)`.
    Its walkable top diamond sits cleanly at `z + 1`.
    """

    gx: int
    gy: int
    z: int = 0
    top_texture: Texture25D | None = None
    side_left_texture: Texture25D | None = None
    side_right_texture: Texture25D | None = None
    top_color: tuple[int, int, int] = (96, 178, 92)
    left_color: tuple[int, int, int] = (72, 118, 68)
    right_color: tuple[int, int, int] = (54, 92, 52)


@dataclass
class IsoEntity:
    """Billboard entity standing at continuous `(gx, gy)` on top of surface elevation `z`."""

    gx: float
    gy: float
    z: float
    texture: Texture25D
    scale: float = 1.0
    anchor: tuple[float, float] = (0.5, 1.0)
    cast_shadow: bool = True
    visible: bool = True


class IsoMap:
    """Sparse unit-stacked 2.5D isometric voxel map supporting terrain columns and bridges/overhangs."""

    def __init__(self) -> None:
        self.tiles: dict[tuple[int, int, int], IsoTile] = {}

    def set_tile(self, gx: int, gy: int, z: int, tile: IsoTile) -> None:
        igx, igy, iz = int(gx), int(gy), int(z)
        tile.gx, tile.gy, tile.z = igx, igy, iz
        self.tiles[(igx, igy, iz)] = tile

    def remove_tile(self, gx: int, gy: int, z: int) -> bool:
        return self.tiles.pop((int(gx), int(gy), int(z)), None) is not None

    def get_tile(self, gx: int, gy: int, z: int) -> IsoTile | None:
        return self.tiles.get((int(gx), int(gy), int(z)))

    def has_tile(self, gx: int, gy: int, z: int) -> bool:
        return (int(gx), int(gy), int(z)) in self.tiles

    def set_column(
        self,
        gx: int,
        gy: int,
        height: int,
        top_texture: Texture25D | None = None,
        side_texture: Texture25D | None = None,
        top_color: tuple[int, int, int] = (96, 178, 92),
        left_color: tuple[int, int, int] = (72, 118, 68),
        right_color: tuple[int, int, int] = (54, 92, 52),
    ) -> None:
        """Stack `height` unit tiles `z = 0 .. height - 1` at column `(gx, gy)`, removing any taller tiles."""
        igx, igy = int(gx), int(gy)
        h = max(0, int(height))
        stale = [k for k in self.tiles if k[0] == igx and k[1] == igy and k[2] >= h]
        for k in stale:
            del self.tiles[k]
        for iz in range(h):
            is_top = iz == h - 1
            self.tiles[(igx, igy, iz)] = IsoTile(
                gx=igx,
                gy=igy,
                z=iz,
                top_texture=top_texture if is_top else side_texture,
                side_left_texture=side_texture,
                side_right_texture=side_texture,
                top_color=top_color if is_top else left_color,
                left_color=left_color,
                right_color=right_color,
            )

    def get_highest_tile(self, gx: int, gy: int) -> IsoTile | None:
        igx, igy = int(gx), int(gy)
        best: IsoTile | None = None
        for (tx, ty, tz), tile in self.tiles.items():
            if tx == igx and ty == igy:
                if best is None or tz > best.z:
                    best = tile
        return best

    def iter_tiles(self) -> Iterator[IsoTile]:
        return iter(self.tiles.values())
