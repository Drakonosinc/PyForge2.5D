from __future__ import annotations

import itertools
import zlib

import numpy as np
import pygame

_TEX_UID_COUNTER = itertools.count(1)


class Texture25D:
    """
    Fast NumPy-backed 2D texture (`uint8` RGB `(H, W, 3)` plus optional `alpha (H, W)`).
    Works seamlessly across Raycaster, Mode-7, Isometric, and Sprite Stacking renderers.
    """

    def __init__(self, array: np.ndarray, alpha: np.ndarray | None = None) -> None:
        arr = np.asarray(array, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"Texture25D expects (H, W, 3) or (H, W, 4) array, got {arr.shape}")
        if arr.shape[2] == 4:
            self.rgb: np.ndarray = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
            self.alpha: np.ndarray | None = np.ascontiguousarray(arr[:, :, 3], dtype=np.uint8)
        else:
            self.rgb = np.ascontiguousarray(arr, dtype=np.uint8)
            if alpha is not None:
                alp = np.asarray(alpha, dtype=np.uint8)
                if alp.shape != (arr.shape[0], arr.shape[1]):
                    raise ValueError(
                        f"Texture25D alpha shape {alp.shape} does not match RGB dimensions {(arr.shape[0], arr.shape[1])}"
                    )
                self.alpha = np.ascontiguousarray(alp, dtype=np.uint8)
            else:
                self.alpha = None

        self.height: int = int(self.rgb.shape[0])
        self.width: int = int(self.rgb.shape[1])
        self.has_cutout: bool = bool(self.alpha is not None and np.any(self.alpha < 250))
        self._uid: int = next(_TEX_UID_COUNTER)
        self._version: int = 0
        self._surface_cache: pygame.Surface | None = None
        self._surface_cache_sig: int | None = None

    def mark_dirty(self) -> None:
        """Invalidate cached representations after in-place pixel mutations."""
        self._version += 1
        self._surface_cache = None
        self._surface_cache_sig = None

    def content_hash(self) -> int:
        """Compute a fast content signature reflecting in-place RGB/alpha edits and version."""
        rgb_c = self.rgb if self.rgb.flags["C_CONTIGUOUS"] else np.ascontiguousarray(self.rgb)
        h = zlib.crc32(rgb_c)
        h = zlib.crc32(
            f"{self._version}:{self.height}x{self.width}:{self.alpha is not None}".encode("ascii"),
            h,
        )
        if self.alpha is not None:
            alp_c = self.alpha if self.alpha.flags["C_CONTIGUOUS"] else np.ascontiguousarray(self.alpha)
            h = zlib.crc32(alp_c, h)
        return h

    def cache_key(self) -> tuple[int, int]:
        """Return a collision-free cache key `(unique_id, content_hash)`."""
        return (self._uid, self.content_hash())

    @classmethod
    def solid(cls, width: int, height: int, color: tuple[int, int, int] | tuple[int, int, int, int]) -> Texture25D:
        w, h = max(1, int(width)), max(1, int(height))
        if len(color) == 4:
            arr = np.empty((h, w, 4), dtype=np.uint8)
            arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3] = color
            return cls(arr)
        arr = np.empty((h, w, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = color[:3]
        return cls(arr)

    @classmethod
    def from_surface(cls, surface: pygame.Surface) -> Texture25D:
        rgb_wh = pygame.surfarray.array3d(surface)
        rgb = np.ascontiguousarray(np.transpose(rgb_wh, (1, 0, 2)), dtype=np.uint8)
        alpha: np.ndarray | None = None
        if bool(surface.get_flags() & pygame.SRCALPHA):
            try:
                alp_wh = pygame.surfarray.array_alpha(surface)
                alpha = np.ascontiguousarray(alp_wh.T, dtype=np.uint8)
            except Exception:
                alpha = None
        ck = surface.get_colorkey()
        if ck is not None:
            mask = (rgb[:, :, 0] == ck[0]) & (rgb[:, :, 1] == ck[1]) & (rgb[:, :, 2] == ck[2])
            if alpha is None:
                alpha = np.where(mask, 0, 255).astype(np.uint8)
            else:
                alpha = alpha.copy()
                alpha[mask] = 0
        return cls(rgb, alpha=alpha)

    @classmethod
    def from_file(cls, path: str) -> Texture25D:
        surf = pygame.image.load(path)
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        return cls.from_surface(surf)

    def to_surface(self) -> pygame.Surface:
        sig = self.content_hash()
        if self._surface_cache is not None and self._surface_cache_sig == sig:
            return self._surface_cache
        rgb_wh = np.ascontiguousarray(np.transpose(self.rgb, (1, 0, 2)))
        if self.alpha is not None:
            surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            pygame.surfarray.blit_array(surf, rgb_wh)
            alp_view = pygame.surfarray.pixels_alpha(surf)
            alp_view[:, :] = self.alpha.T
            del alp_view
        else:
            surf = pygame.Surface((self.width, self.height))
            pygame.surfarray.blit_array(surf, rgb_wh)
        self._surface_cache = surf
        self._surface_cache_sig = sig
        return surf


def _noise(size: int, base: tuple[int, int, int], spread: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    delta = rng.integers(-spread, spread + 1, size=(size, size, 1))
    arr = np.empty((size, size, 3), dtype=np.int16)
    arr[:, :, 0] = base[0]
    arr[:, :, 1] = base[1]
    arr[:, :, 2] = base[2]
    arr = np.clip(arr + delta, 0, 255).astype(np.uint8)
    return arr


class ProceduralTextures:
    """Zero-asset procedural texture generators for rapid prototyping, tests, and demos."""

    @staticmethod
    def checker(
        size: int = 64,
        color_a: tuple[int, int, int] = (210, 218, 228),
        color_b: tuple[int, int, int] = (58, 72, 92),
        cells: int = 4,
    ) -> Texture25D:
        y, x = np.mgrid[0:size, 0:size]
        step = max(1, size // max(1, cells))
        mask = (((x // step) + (y // step)) & 1) == 0
        arr = np.where(mask[:, :, None], np.array(color_a, dtype=np.uint8), np.array(color_b, dtype=np.uint8))
        return Texture25D(arr)

    @staticmethod
    def brick(size: int = 64, seed: int = 101) -> Texture25D:
        arr = _noise(size, (158, 72, 54), 14, seed)
        row_h = max(4, size // 4)
        col_w = max(8, size // 2)
        mortar = np.array((76, 70, 68), dtype=np.uint8)
        for r in range(0, size, row_h):
            arr[r : min(size, r + max(1, size // 32)), :] = mortar
            offset = (col_w // 2) if ((r // row_h) & 1) else 0
            for c in range(offset, size, col_w):
                arr[r : min(size, r + row_h), c : min(size, c + max(1, size // 32))] = mortar
        return Texture25D(arr)

    @staticmethod
    def stone(size: int = 64, seed: int = 102) -> Texture25D:
        arr = _noise(size, (118, 124, 134), 18, seed)
        step = max(8, size // 4)
        seam = np.array((70, 74, 82), dtype=np.uint8)
        for i in range(0, size, step):
            arr[i, :] = seam
            arr[:, i] = seam
        return Texture25D(arr)

    @staticmethod
    def wood(size: int = 64, seed: int = 103) -> Texture25D:
        arr = _noise(size, (152, 108, 66), 10, seed)
        y = np.arange(size)[:, None]
        grain = (np.sin(y * (2.0 * np.pi * 6.0 / max(1, size))) * 14.0).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + grain[:, :, None], 0, 255).astype(np.uint8)
        plank = max(4, size // 4)
        for r in range(0, size, plank):
            arr[r, :] = (78, 52, 28)
        return Texture25D(arr)

    @staticmethod
    def grass(size: int = 64, seed: int = 104) -> Texture25D:
        arr = _noise(size, (82, 158, 66), 16, seed)
        rng = np.random.default_rng(seed + 1)
        for _ in range(size * 2):
            rx = int(rng.integers(0, size))
            ry = int(rng.integers(0, size))
            arr[ry, rx] = (118, 196, 86) if rng.random() < 0.5 else (54, 118, 44)
        return Texture25D(arr)

    @staticmethod
    def tile_floor(size: int = 64, seed: int = 105) -> Texture25D:
        arr = _noise(size, (92, 98, 112), 8, seed)
        half = max(2, size // 2)
        arr[0:2, :] = (52, 56, 66)
        arr[:, 0:2] = (52, 56, 66)
        arr[half : half + 1, :] = (58, 64, 74)
        arr[:, half : half + 1] = (58, 64, 74)
        return Texture25D(arr)

    @staticmethod
    def road_asphalt(size: int = 64, seed: int = 106) -> Texture25D:
        arr = _noise(size, (54, 58, 66), 10, seed)
        # Racing curb edges & center dashed stripe for Mode-7 tracks
        edge = max(2, size // 12)
        arr[:, :edge] = (210, 56, 52)
        arr[size // 2 :, :edge] = (238, 238, 242)
        arr[:, size - edge :] = (238, 238, 242)
        arr[size // 2 :, size - edge :] = (210, 56, 52)
        mid = size // 2
        w_dash = max(1, size // 24)
        arr[size // 6 : size // 2, mid - w_dash : mid + w_dash] = (246, 212, 68)
        return Texture25D(arr)

    @staticmethod
    def door_metal(size: int = 64, seed: int = 107) -> Texture25D:
        arr = _noise(size, (92, 108, 128), 8, seed)
        b = max(2, size // 12)
        arr[:b, :] = (54, 62, 74)
        arr[-b:, :] = (54, 62, 74)
        arr[:, :b] = (54, 62, 74)
        arr[:, -b:] = (54, 62, 74)
        mid = size // 2
        arr[:, mid - 1 : mid + 1] = (34, 42, 52)
        # Glowing cyan sci-fi/dungeon lock bar
        arr[mid - b : mid + b, b * 2 : size - b * 2] = (56, 208, 246)
        return Texture25D(arr)

    @staticmethod
    def pillar_sprite(size: int = 64) -> Texture25D:
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        cx = size // 2
        pw = max(4, size // 4)
        base_h = max(3, size // 8)
        # Fluted marble column with dark outline + top/bottom plinths
        rgba[base_h : size - base_h, cx - pw // 2 : cx + pw // 2] = (182, 188, 198, 255)
        rgba[base_h : size - base_h, cx - pw // 4 : cx] = (218, 224, 234, 255)
        rgba[base_h : size - base_h, cx + pw // 4 : cx + pw // 2] = (128, 134, 146, 255)
        cap_w = max(6, int(pw * 1.5))
        rgba[2:base_h, cx - cap_w // 2 : cx + cap_w // 2] = (146, 152, 164, 255)
        rgba[size - base_h : size - 1, cx - cap_w // 2 : cx + cap_w // 2] = (126, 132, 144, 255)
        return Texture25D(rgba)

    @staticmethod
    def orb_sprite(size: int = 64, color: tuple[int, int, int] = (56, 220, 255)) -> Texture25D:
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        y, x = np.mgrid[0:size, 0:size]
        cx = cy = (size - 1) * 0.5
        r = size * 0.34
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        inside = dist <= r
        t = np.clip(1.0 - dist / max(1.0, r), 0.0, 1.0)
        rgba[:, :, 0] = np.clip(color[0] * (0.45 + 0.55 * t) + 120 * (t ** 3), 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(color[1] * (0.45 + 0.55 * t) + 120 * (t ** 3), 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(color[2] * (0.45 + 0.55 * t) + 120 * (t ** 3), 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.where(inside, 255, 0).astype(np.uint8)
        return Texture25D(rgba)

    @staticmethod
    def tree_sprite(size: int = 64) -> Texture25D:
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        cx = size // 2
        trunk_w = max(3, size // 7)
        rgba[size // 2 : size - 1, cx - trunk_w // 2 : cx + trunk_w // 2] = (112, 72, 38, 255)
        y, x = np.mgrid[0:size, 0:size]
        canopy = ((x - cx) ** 2 + (y - size * 0.36) ** 2) <= (size * 0.32) ** 2
        shade = np.clip(1.15 - ((x - cx) / max(1.0, size * 0.45)) * 0.45, 0.65, 1.25)
        rgba[:, :, 0] = np.where(canopy, np.clip(48 * shade, 0, 255), rgba[:, :, 0]).astype(np.uint8)
        rgba[:, :, 1] = np.where(canopy, np.clip(154 * shade, 0, 255), rgba[:, :, 1]).astype(np.uint8)
        rgba[:, :, 2] = np.where(canopy, np.clip(56 * shade, 0, 255), rgba[:, :, 2]).astype(np.uint8)
        rgba[:, :, 3] = np.where(canopy, 255, rgba[:, :, 3]).astype(np.uint8)
        return Texture25D(rgba)
