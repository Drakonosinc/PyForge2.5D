from __future__ import annotations

from collections import OrderedDict
import math
from typing import Sequence
import pygame


class VoxelSliceStack:
    """
    Ordered bottom-to-top stack of 2D RGBA layers rendered with vertical offset to produce
    volumetric rotating 2.5D sprites (Sprite Stacking). Uses an angle-quantized LRU cache.
    """

    def __init__(
        self,
        slices: Sequence[pygame.Surface],
        name: str = "",
        angle_steps: int = 72,
        max_cache_entries: int = 256,
    ) -> None:
        self.slices: list[pygame.Surface] = list(slices)
        self.name: str = str(name)
        self.angle_steps: int = max(8, int(angle_steps))
        self.max_cache_entries: int = max(8, int(max_cache_entries))
        self._cache: OrderedDict[tuple[int, int, int], list[pygame.Surface]] = OrderedDict()
        self._shadow_cache: OrderedDict[tuple[int, int, int, int], pygame.Surface] = OrderedDict()

    @property
    def max_slice_diag(self) -> float:
        """Maximum diagonal length (in source pixels) across all slices in this stack."""
        if not self.slices:
            return 0.0
        return max(math.hypot(sl.get_width(), sl.get_height()) for sl in self.slices)

    @classmethod
    def from_spritesheet(
        cls,
        surface: pygame.Surface,
        frame_w: int,
        frame_h: int,
        horizontal: bool = True,
        name: str = "",
        angle_steps: int = 72,
    ) -> VoxelSliceStack:
        fw, fh = max(1, int(frame_w)), max(1, int(frame_h))
        sw, sh = surface.get_size()
        slices: list[pygame.Surface] = []
        if horizontal:
            count = sw // fw
            for i in range(count):
                sub = pygame.Surface((fw, fh), pygame.SRCALPHA)
                sub.blit(surface, (0, 0), pygame.Rect(i * fw, 0, fw, fh))
                slices.append(sub)
        else:
            count = sh // fh
            for i in range(count):
                sub = pygame.Surface((fw, fh), pygame.SRCALPHA)
                sub.blit(surface, (0, 0), pygame.Rect(0, i * fh, fw, fh))
                slices.append(sub)
        return cls(slices, name=name, angle_steps=angle_steps)

    def _quantize_angle(self, angle_rad: float) -> tuple[int, float]:
        norm = float(angle_rad) % math.tau
        step_rad = math.tau / self.angle_steps
        angle_bin = int(round(norm / step_rad)) % self.angle_steps
        deg = -math.degrees(angle_bin * step_rad)
        return angle_bin, deg

    def get_rotated_slices(
        self,
        angle_rad: float,
        scale: float = 1.0,
        tilt: float = 1.0,
    ) -> list[pygame.Surface]:
        if not self.slices or scale <= 1e-4:
            return []
        angle_bin, deg = self._quantize_angle(angle_rad)
        scale_key = max(1, int(round(float(scale) * 20.0)))
        tilt_clamped = max(0.25, min(1.0, float(tilt)))
        tilt_key = max(1, int(round(tilt_clamped * 20.0)))
        key = (angle_bin, scale_key, tilt_key)

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        eff_scale = scale_key / 20.0
        eff_tilt = tilt_key / 20.0
        out: list[pygame.Surface] = []
        for sl in self.slices:
            rot = pygame.transform.rotozoom(sl, deg, eff_scale)
            if eff_tilt < 0.99:
                rw, rh = rot.get_size()
                rot = pygame.transform.scale(rot, (max(1, rw), max(1, int(round(rh * eff_tilt)))))
            out.append(rot)

        self._cache[key] = out
        while len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)
        return out

    def get_shadow_surface(
        self,
        angle_rad: float,
        scale: float = 1.0,
        tilt: float = 1.0,
        alpha: int = 90,
    ) -> pygame.Surface | None:
        if not self.slices or scale <= 1e-4:
            return None
        angle_bin, _ = self._quantize_angle(angle_rad)
        scale_key = max(1, int(round(float(scale) * 20.0)))
        tilt_key = max(1, int(round(max(0.25, min(1.0, float(tilt))) * 20.0)))
        alp = max(0, min(255, int(alpha)))
        skey = (angle_bin, scale_key, tilt_key, alp)
        cached = self._shadow_cache.get(skey)
        if cached is not None:
            self._shadow_cache.move_to_end(skey)
            return cached

        rot_list = self.get_rotated_slices(angle_rad, scale=scale, tilt=tilt)
        if not rot_list:
            return None
        base = rot_list[0]
        mask = pygame.mask.from_surface(base)
        sh = mask.to_surface(setcolor=(8, 12, 18, alp), unsetcolor=(0, 0, 0, 0)).convert_alpha() if pygame.display.get_surface() else mask.to_surface(setcolor=(8, 12, 18, alp), unsetcolor=(0, 0, 0, 0))
        self._shadow_cache[skey] = sh
        while len(self._shadow_cache) > self.max_cache_entries:
            self._shadow_cache.popitem(last=False)
        return sh


class StackPrimitives:
    """Built-in procedural volumetric Sprite Stacks for immediate prototyping & demos."""

    @staticmethod
    def make_car(body_color: tuple[int, int, int] = (232, 62, 68)) -> VoxelSliceStack:
        w, h = 22, 14
        r, g, b = body_color
        dark = (max(0, r - 48), max(0, g - 48), max(0, b - 48), 255)
        main = (r, g, b, 255)
        light = (min(255, r + 36), min(255, g + 36), min(255, b + 36), 255)
        slices: list[pygame.Surface] = []
        for z in range(10):
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            if z < 2:
                # 4 tires + chassis underside
                for wx, wy in ((3, 1), (15, 1), (3, 10), (15, 10)):
                    pygame.draw.rect(s, (26, 28, 34, 255), (wx, wy, 4, 3))
                pygame.draw.rect(s, (46, 50, 58, 255), (2, 3, 18, 8))
            elif z < 5:
                # Lower car body + headlights (front +X) + taillights (-X)
                pygame.draw.rect(s, dark if z == 2 else main, (1, 2, 20, 10), border_radius=2)
                pygame.draw.rect(s, (255, 242, 148, 255), (19, 3, 2, 2))
                pygame.draw.rect(s, (255, 242, 148, 255), (19, 9, 2, 2))
                pygame.draw.rect(s, (255, 76, 58, 255), (1, 3, 2, 2))
                pygame.draw.rect(s, (255, 76, 58, 255), (1, 9, 2, 2))
            elif z < 8:
                # Cabin with cyan-tinted windshield & side glass
                pygame.draw.rect(s, main, (5, 3, 10, 8), border_radius=1)
                pygame.draw.rect(s, (124, 214, 248, 255), (6, 4, 8, 6))
                pygame.draw.rect(s, main, (8, 3, 3, 8))
            else:
                # Roof
                pygame.draw.rect(s, light if z == 9 else main, (6, 4, 8, 6), border_radius=1)
            slices.append(s)
        return VoxelSliceStack(slices, name="car")

    @staticmethod
    def make_tree() -> VoxelSliceStack:
        w, h = 20, 20
        slices: list[pygame.Surface] = []
        for z in range(14):
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            if z < 5:
                pygame.draw.rect(s, (108, 68, 38, 255), (8, 8, 4, 4))
            else:
                rad = max(2, int(round(8.5 - (z - 5) * 0.78)))
                g_col = (44 + (z - 5) * 6, 122 + (z - 5) * 10, 48 + (z - 5) * 4, 255)
                pygame.draw.circle(s, g_col, (10, 10), rad)
            slices.append(s)
        return VoxelSliceStack(slices, name="tree")

    @staticmethod
    def make_house() -> VoxelSliceStack:
        w, h = 24, 22
        slices: list[pygame.Surface] = []
        for z in range(16):
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            if z < 9:
                pygame.draw.rect(s, (216, 202, 178, 255), (3, 3, 18, 16))
                pygame.draw.rect(s, (132, 92, 56, 255), (3, 3, 18, 16), 2)
                if 2 <= z <= 6:
                    # Warm glowing windows on all sides
                    pygame.draw.rect(s, (255, 224, 118, 255), (9, 3, 6, 2))
                    pygame.draw.rect(s, (255, 224, 118, 255), (9, 17, 6, 2))
                    pygame.draw.rect(s, (255, 224, 118, 255), (3, 8, 2, 6))
                    pygame.draw.rect(s, (255, 224, 118, 255), (19, 8, 2, 6))
            else:
                inset = z - 9
                rw = max(2, 22 - inset * 2)
                rh = max(2, 20 - inset * 2)
                rc = (min(255, 168 + inset * 9), 58 + inset * 4, 48 + inset * 3, 255)
                pygame.draw.rect(s, rc, ((w - rw) // 2, (h - rh) // 2, rw, rh))
            slices.append(s)
        return VoxelSliceStack(slices, name="house")

    @staticmethod
    def make_crate() -> VoxelSliceStack:
        w, h = 14, 14
        slices: list[pygame.Surface] = []
        for z in range(10):
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            col = (182, 134, 76, 255) if z in (0, 9) else (156, 110, 58, 255)
            pygame.draw.rect(s, col, (1, 1, 12, 12))
            pygame.draw.rect(s, (98, 66, 34, 255), (1, 1, 12, 12), 2)
            slices.append(s)
        return VoxelSliceStack(slices, name="crate")
