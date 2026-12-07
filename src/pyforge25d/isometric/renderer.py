from __future__ import annotations

from collections import OrderedDict
import math
from typing import Sequence
import numpy as np
import pygame

from ..core.lighting import AmbientLight25D, PointLight25D, compute_point_lighting
from ..core.texture import Texture25D
from .camera import IsoCamera
from .iso_map import IsoEntity, IsoMap, IsoTile


class IsoRenderer:
    """
    Fast unit-stacked 2.5D Isometric Renderer featuring:
      - Vectorized pre-warped textured isometric block caching (zero per-frame affine warping!)
      - Hidden-block occlusion culling for stacked columns
      - Painter-order sorting of tiles & fractional-coordinate entities with drop shadows
      - `AmbientLight25D` + `PointLight25D` illumination tinting and hover highlight outlines
    """

    def __init__(
        self,
        bg_color: tuple[int, int, int] = (18, 26, 40),
        ambient: AmbientLight25D | None = None,
        max_cache_entries: int = 256,
    ) -> None:
        self.bg_color = bg_color
        self.ambient: AmbientLight25D = ambient if ambient is not None else AmbientLight25D()
        self.max_cache_entries: int = max(32, int(max_cache_entries))
        self._face_cache: OrderedDict[tuple, pygame.Surface] = OrderedDict()
        self._shadow_cache: OrderedDict[tuple[int, int], pygame.Surface] = OrderedDict()
        self._entity_cache: OrderedDict[tuple[int, int, int], pygame.Surface] = OrderedDict()

    @staticmethod
    def _build_block_surface(tile: IsoTile, tw: int, th: int, eh: int) -> pygame.Surface:
        w = max(4, int(tw))
        h_top = max(4, int(th))
        h_side = max(2, int(eh))
        total_h = h_top + h_side
        half_w = w * 0.5
        half_h = h_top * 0.5

        rgba = np.zeros((total_h, w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:total_h, 0:w].astype(np.float32)

        # 1. Top Diamond: u in [0,1), v in [0,1)
        u_top = ((xx - half_w) / max(1.0, half_w) + yy / max(1.0, half_h)) * 0.5
        v_top = (yy / max(1.0, half_h) - (xx - half_w) / max(1.0, half_w)) * 0.5
        top_mask = (u_top >= 0.0) & (u_top < 1.0) & (v_top >= 0.0) & (v_top < 1.0)
        if np.any(top_mask):
            if tile.top_texture is not None:
                tex = tile.top_texture
                tx = np.clip((u_top[top_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_top[top_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[top_mask, :3] = tex.rgb[ty, tx]
            else:
                rgba[top_mask, :3] = np.array(tile.top_color, dtype=np.uint8)
            rgba[top_mask, 3] = 255

        # 2. Left Side Parallelogram (West -> South): x in [0, half_w), shaded 0.80x
        u_l = xx / max(1.0, half_w)
        y_l_top = half_h + u_l * half_h
        v_l = (yy - y_l_top) / max(1.0, float(h_side))
        left_mask = (~top_mask) & (xx < half_w) & (u_l >= 0.0) & (u_l < 1.0) & (v_l >= 0.0) & (v_l < 1.0)
        if np.any(left_mask):
            if tile.side_left_texture is not None:
                tex = tile.side_left_texture
                tx = np.clip((u_l[left_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_l[left_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[left_mask, :3] = (tex.rgb[ty, tx].astype(np.float32) * 0.80).astype(np.uint8)
            else:
                rgba[left_mask, :3] = np.array(tile.left_color, dtype=np.uint8)
            rgba[left_mask, 3] = 255

        # 3. Right Side Parallelogram (South -> East): x in [half_w, w), shaded 0.60x
        u_r = (xx - half_w) / max(1.0, half_w)
        y_r_top = h_top - u_r * half_h
        v_r = (yy - y_r_top) / max(1.0, float(h_side))
        right_mask = (~top_mask) & (xx >= half_w) & (u_r >= 0.0) & (u_r < 1.0) & (v_r >= 0.0) & (v_r < 1.0)
        if np.any(right_mask):
            if tile.side_right_texture is not None:
                tex = tile.side_right_texture
                tx = np.clip((u_r[right_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_r[right_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[right_mask, :3] = (tex.rgb[ty, tx].astype(np.float32) * 0.60).astype(np.uint8)
            else:
                rgba[right_mask, :3] = np.array(tile.right_color, dtype=np.uint8)
            rgba[right_mask, 3] = 255

        surf = pygame.Surface((w, total_h), pygame.SRCALPHA)
        rgb_wh = np.ascontiguousarray(np.transpose(rgba[:, :, :3], (1, 0, 2)))
        pygame.surfarray.blit_array(surf, rgb_wh)
        alp_v = pygame.surfarray.pixels_alpha(surf)
        alp_v[:, :] = rgba[:, :, 3].T
        del alp_v
        return surf

    def _get_block_surface(self, tile: IsoTile, tw: int, th: int, eh: int) -> pygame.Surface:
        key = (
            id(tile.top_texture.rgb) if tile.top_texture is not None else tile.top_color,
            id(tile.side_left_texture.rgb) if tile.side_left_texture is not None else tile.left_color,
            id(tile.side_right_texture.rgb) if tile.side_right_texture is not None else tile.right_color,
            tw,
            th,
            eh,
        )
        cached = self._face_cache.get(key)
        if cached is not None:
            self._face_cache.move_to_end(key)
            return cached
        surf = self._build_block_surface(tile, tw, th, eh)
        self._face_cache[key] = surf
        while len(self._face_cache) > self.max_cache_entries:
            self._face_cache.popitem(last=False)
        return surf

    def _get_shadow_surface(self, sh_w: int, sh_h: int) -> pygame.Surface:
        key = (sh_w, sh_h)
        cached = self._shadow_cache.get(key)
        if cached is not None:
            self._shadow_cache.move_to_end(key)
            return cached
        sh_s = pygame.Surface((sh_w, sh_h), pygame.SRCALPHA)
        pygame.draw.ellipse(sh_s, (8, 12, 20, 110), (0, 0, sh_w, sh_h))
        self._shadow_cache[key] = sh_s
        while len(self._shadow_cache) > self.max_cache_entries:
            self._shadow_cache.popitem(last=False)
        return sh_s

    def _get_entity_surface(self, texture: Texture25D, dw: int, dh: int) -> pygame.Surface:
        key = (id(texture.rgb), dw, dh)
        cached = self._entity_cache.get(key)
        if cached is not None:
            self._entity_cache.move_to_end(key)
            return cached
        src = texture.to_surface()
        spr_s = pygame.transform.scale(src, (dw, dh))
        self._entity_cache[key] = spr_s
        while len(self._entity_cache) > self.max_cache_entries:
            self._entity_cache.popitem(last=False)
        return spr_s

    def _get_tinted_surface(self, base: pygame.Surface, mult_rgb: tuple[float, float, float]) -> pygame.Surface:
        mr = max(0, min(255, int(round(mult_rgb[0] * 255.0))))
        mg = max(0, min(255, int(round(mult_rgb[1] * 255.0))))
        mb = max(0, min(255, int(round(mult_rgb[2] * 255.0))))
        if mr >= 252 and mg >= 252 and mb >= 252:
            return base
        tinted = base.copy()
        tinted.fill((mr, mg, mb, 255), special_flags=pygame.BLEND_RGBA_MULT)
        return tinted

    def render(
        self,
        screen: pygame.Surface,
        camera: IsoCamera,
        iso_map: IsoMap,
        entities: Sequence[IsoEntity] = (),
        lights: Sequence[PointLight25D] = (),
        highlight_tile: IsoTile | None = None,
    ) -> dict[str, int]:
        sw, sh = screen.get_size()
        screen.fill(self.bg_color)
        zoom = max(0.1, float(camera.zoom))
        tw = max(8, int(round(camera.tile_w * zoom)))
        th = max(4, int(round(camera.tile_h * zoom)))
        eh = max(4, int(round(camera.elevation_px * zoom)))
        half_w = tw // 2

        # Collect visible tiles (skip completely hidden interior column blocks!) and entities into unified painter list
        draw_list: list[tuple] = []
        for tile in iso_map.iter_tiles():
            if (
                iso_map.has_tile(tile.gx, tile.gy, tile.z + 1)
                and iso_map.has_tile(tile.gx + 1, tile.gy, tile.z)
                and iso_map.has_tile(tile.gx, tile.gy + 1, tile.z)
            ):
                continue
            sx, sy = camera.grid_to_screen(tile.gx, tile.gy, z=float(tile.z + 1), screen_size=(sw, sh))
            if sx + half_w < -4 or sx - half_w > sw + 4 or sy + th + eh < -4 or sy > sh + 4:
                continue
            draw_list.append((tile.gx + tile.gy, tile.z, float(tile.gx + tile.gy), 0, tile, sx, sy))

        for ent in entities:
            if not ent.visible:
                continue
            sx, sy = camera.grid_to_screen(ent.gx, ent.gy, z=float(ent.z), screen_size=(sw, sh))
            if sx < -160 or sx > sw + 160 or sy < -160 or sy > sh + 160:
                continue
            cgx = int(math.floor(ent.gx))
            cgy = int(math.floor(ent.gy))
            cz = int(math.floor(ent.z))
            draw_list.append((cgx + cgy, cz, float(ent.gx + ent.gy), 1, ent, sx, sy))

        draw_list.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        # Batch-compute lighting once for all draw items
        n_items = len(draw_list)
        if n_items > 0:
            wx_arr = np.empty((n_items,), dtype=np.float32)
            wy_arr = np.empty((n_items,), dtype=np.float32)
            for idx, item in enumerate(draw_list):
                obj = item[4]
                if item[3] == 0:
                    wx_arr[idx] = obj.gx + 0.5
                    wy_arr[idx] = obj.gy + 0.5
                else:
                    wx_arr[idx] = float(obj.gx)
                    wy_arr[idx] = float(obj.gy)
            lit_arr = compute_point_lighting(wx_arr, wy_arr, self.ambient, lights)
        else:
            lit_arr = np.zeros((0, 3), dtype=np.float32)

        tiles_drawn = 0
        entities_drawn = 0
        hl_key = (highlight_tile.gx, highlight_tile.gy, highlight_tile.z) if highlight_tile is not None else None

        for idx, item in enumerate(draw_list):
            kind = item[3]
            obj = item[4]
            sx, sy = item[5], item[6]
            mult = (float(lit_arr[idx, 0]), float(lit_arr[idx, 1]), float(lit_arr[idx, 2]))

            if kind == 0:
                base_surf = self._get_block_surface(obj, tw, th, eh)
                final_surf = self._get_tinted_surface(base_surf, mult)
                screen.blit(final_surf, (int(round(sx - half_w)), int(round(sy))))
                tiles_drawn += 1
                if hl_key == (obj.gx, obj.gy, obj.z):
                    pts = [
                        (int(round(sx)), int(round(sy))),
                        (int(round(sx + half_w)), int(round(sy + th * 0.5))),
                        (int(round(sx)), int(round(sy + th))),
                        (int(round(sx - half_w)), int(round(sy + th * 0.5))),
                    ]
                    pygame.draw.polygon(screen, (255, 232, 88), pts, 2)
            else:
                ent: IsoEntity = obj
                if ent.cast_shadow:
                    sh_w = max(8, int(tw * 0.44 * ent.scale))
                    sh_h = max(4, int(th * 0.44 * ent.scale))
                    sh_s = self._get_shadow_surface(sh_w, sh_h)
                    screen.blit(sh_s, (int(round(sx - sh_w * 0.5)), int(round(sy - sh_h * 0.5))))
                dw = max(4, int(round(tw * 0.72 * ent.scale)))
                dh = max(4, int(round(dw * (ent.texture.height / max(1, ent.texture.width)))))
                spr_s = self._get_entity_surface(ent.texture, dw, dh)
                spr_s = self._get_tinted_surface(spr_s, mult)
                ax, ay = ent.anchor
                screen.blit(spr_s, (int(round(sx - dw * ax)), int(round(sy - dh * ay))))
                entities_drawn += 1

        return {"tiles_drawn": tiles_drawn, "entities_drawn": entities_drawn}
