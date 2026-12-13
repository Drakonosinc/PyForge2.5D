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
        self._columns: dict[tuple[int, int], set[int]] = {}
        self._z_counts: dict[int, int] = {}
        self._indexed_len: int = 0
        self._version: int = 0
        self._sorted_cache_ver: int = -1
        self._sorted_cache: list[IsoTile] = []

    def _index_add(self, igx: int, igy: int, iz: int) -> None:
        col = self._columns.get((igx, igy))
        if col is None:
            self._columns[(igx, igy)] = {iz}
        else:
            col.add(iz)
        self._z_counts[iz] = self._z_counts.get(iz, 0) + 1

    def _index_remove(self, igx: int, igy: int, iz: int) -> None:
        col = self._columns.get((igx, igy))
        if col is not None:
            col.discard(iz)
            if not col:
                del self._columns[(igx, igy)]
        cnt = self._z_counts.get(iz, 0)
        if cnt <= 1:
            self._z_counts.pop(iz, None)
        else:
            self._z_counts[iz] = cnt - 1

    def _ensure_index(self) -> None:
        if len(self.tiles) == self._indexed_len:
            return
        self._columns.clear()
        self._z_counts.clear()
        for igx, igy, iz in self.tiles:
            self._index_add(igx, igy, iz)
        self._indexed_len = len(self.tiles)
        self._version += 1

    def set_tile(self, gx: int, gy: int, z: int, tile: IsoTile) -> None:
        self._ensure_index()
        igx, igy, iz = int(gx), int(gy), int(z)
        tile.gx, tile.gy, tile.z = igx, igy, iz
        key = (igx, igy, iz)
        is_new = key not in self.tiles
        self.tiles[key] = tile
        if is_new:
            self._index_add(igx, igy, iz)
            self._indexed_len += 1
        self._version += 1

    def remove_tile(self, gx: int, gy: int, z: int) -> bool:
        self._ensure_index()
        igx, igy, iz = int(gx), int(gy), int(z)
        if self.tiles.pop((igx, igy, iz), None) is not None:
            self._index_remove(igx, igy, iz)
            self._indexed_len -= 1
            self._version += 1
            return True
        return False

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
        self._ensure_index()
        igx, igy = int(gx), int(gy)
        h = max(0, int(height))
        col_zs = self._columns.get((igx, igy))
        if col_zs:
            stale_zs = [z for z in col_zs if z >= h]
            for rz in stale_zs:
                if self.tiles.pop((igx, igy, rz), None) is not None:
                    self._index_remove(igx, igy, rz)
                    self._indexed_len -= 1
        for iz in range(h):
            is_top = iz == h - 1
            key = (igx, igy, iz)
            is_new = key not in self.tiles
            self.tiles[key] = IsoTile(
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
            if is_new:
                self._index_add(igx, igy, iz)
                self._indexed_len += 1
        self._version += 1

    def get_highest_tile(self, gx: int, gy: int) -> IsoTile | None:
        self._ensure_index()
        igx, igy = int(gx), int(gy)
        col_zs = self._columns.get((igx, igy))
        if not col_zs:
            return None
        return self.tiles.get((igx, igy, max(col_zs)))

    def z_levels(self) -> tuple[int, ...]:
        self._ensure_index()
        return tuple(self._z_counts.keys())

    def iter_tiles(self) -> Iterator[IsoTile]:
        return iter(self.tiles.values())

    def iter_tiles_front_to_back(self) -> list[IsoTile]:
        self._ensure_index()
        if self._sorted_cache_ver != self._version:
            self._sorted_cache = sorted(
                self.tiles.values(),
                key=lambda t: (t.gx + t.gy, t.z),
                reverse=True,
            )
            self._sorted_cache_ver = self._version
        return self._sorted_cache
