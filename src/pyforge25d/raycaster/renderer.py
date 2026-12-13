from __future__ import annotations

import math
from typing import Sequence
import warnings
import numpy as np
import pygame

from ..core.framebuffer import PixelBuffer
from ..core.lighting import (
    AmbientLight25D,
    Fog25D,
    PointLight25D,
    compute_point_lighting,
    select_active_lights,
    validate_finite,
)
from ..core.texture import Texture25D
from .camera import RayCamera
from .grid_map import GridMap
from .sprite import BillboardSprite


class RaycasterRenderer:
    """
    High-performance 2.5D Raycasting Renderer (DOOM / Wolfenstein style) featuring:
      - Textured DDA walls with side shading and animated recessed sliding doors
      - Perspective floor & ceiling casting (or sky gradient)
      - Linear distance fog & dynamic unshadowed `PointLight25D` sources (up to 16 nearest)
      - Depth-sorted, per-column Z-buffered `BillboardSprite`s (including multi-angle sprites)
      - Optional C99 acceleration (walls, floor/ceiling, and sprites) with identical pure-NumPy fallback
    """

    def __init__(
        self,
        textures: dict[int, Texture25D],
        render_scale: float = 0.5,
        fog: Fog25D | None = None,
        ambient: AmbientLight25D | None = None,
        floor_casting: bool = True,
        ceiling_casting: bool = True,
        sky_colors: tuple[tuple[int, int, int], tuple[int, int, int]] = ((18, 26, 52), (54, 82, 126)),
        use_native: bool = True,
    ) -> None:
        self.textures: dict[int, Texture25D] = dict(textures)
        self.render_scale: float = max(0.15, min(1.0, float(render_scale)))
        self.fog: Fog25D = fog if fog is not None else Fog25D(enabled=True, near=3.0, far=16.0)
        self.ambient: AmbientLight25D = ambient if ambient is not None else AmbientLight25D()
        self.floor_casting: bool = bool(floor_casting)
        self.ceiling_casting: bool = bool(ceiling_casting)
        self.sky_colors = sky_colors
        self.use_native: bool = bool(use_native)
        self._fb: PixelBuffer = PixelBuffer(320, 180)
        self._z_buffer: np.ndarray = np.full((320,), 1e6, dtype=np.float32)
        self._fallback_tex: Texture25D = Texture25D.solid(16, 16, (180, 180, 190))
        self._tex_atlas_cache_key: tuple | None = None
        self._tex_atlas_data: tuple | None = None
        self._spr_atlas_cache_key: tuple | None = None
        self._spr_atlas_data: tuple | None = None
        self._warned_missing_tids: set[int] = set()
        self._warned_light_limit: bool = False

    @property
    def native_active(self) -> bool:
        try:
            from ..core.native_bridge import HAS_NATIVE_25D, NATIVE_25D_LIB
            return bool(self.use_native and HAS_NATIVE_25D and NATIVE_25D_LIB is not None)
        except Exception:
            return False

    def _warn_missing_tid(self, tid: int) -> None:
        itid = int(tid)
        if itid > 0 and itid not in self.textures and itid not in self._warned_missing_tids:
            self._warned_missing_tids.add(itid)
            warnings.warn(
                f"RaycasterRenderer: texture ID {itid} not found in textures; using fallback texture.",
                UserWarning,
                stacklevel=3,
            )

    def _get_tex(self, tid: int) -> Texture25D:
        itid = int(tid)
        tex = self.textures.get(itid)
        if tex is not None:
            return tex
        self._warn_missing_tid(itid)
        return self._fallback_tex

    def _prepare_native_textures(self) -> tuple:
        items = sorted(((int(k), v) for k, v in self.textures.items() if int(k) > 0), key=lambda kv: kv[0])
        key = tuple((k, v.cache_key()) for k, v in items)
        if self._tex_atlas_cache_key == key and self._tex_atlas_data is not None:
            return self._tex_atlas_data
        max_id = max((k for k, _ in items), default=0)
        offsets = np.full((max_id + 1,), -1, dtype=np.int32)
        widths = np.zeros((max_id + 1,), dtype=np.int32)
        heights = np.zeros((max_id + 1,), dtype=np.int32)
        # Slot 0 is always reserved for _fallback_tex so C99 matches NumPy on missing texture IDs!
        fb_flat = np.ascontiguousarray(self._fallback_tex.rgb, dtype=np.uint8).reshape(-1)
        offsets[0] = 0
        widths[0] = self._fallback_tex.width
        heights[0] = self._fallback_tex.height
        chunks: list[np.ndarray] = [fb_flat]
        cursor = fb_flat.size
        for tid, tex in items:
            flat = np.ascontiguousarray(tex.rgb, dtype=np.uint8).reshape(-1)
            offsets[tid] = cursor
            widths[tid] = tex.width
            heights[tid] = tex.height
            chunks.append(flat)
            cursor += flat.size
        atlas_rgb = np.concatenate(chunks)
        self._tex_atlas_cache_key = key
        self._tex_atlas_data = (atlas_rgb, offsets, widths, heights, max_id + 1)
        return self._tex_atlas_data

    def _prepare_sprite_atlas(
        self,
        unique_textures: list[Texture25D],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = tuple(t.cache_key() for t in unique_textures)
        if self._spr_atlas_cache_key == key and self._spr_atlas_data is not None:
            return self._spr_atlas_data

        n_tex = len(unique_textures)
        rgb_offsets = np.zeros((n_tex,), dtype=np.int32)
        alpha_offsets = np.full((n_tex,), -1, dtype=np.int32)
        widths = np.zeros((n_tex,), dtype=np.int32)
        heights = np.zeros((n_tex,), dtype=np.int32)
        rgb_chunks: list[np.ndarray] = []
        alpha_chunks: list[np.ndarray] = []
        rgb_cursor = 0
        alp_cursor = 0

        for idx, tex in enumerate(unique_textures):
            rgb_flat = np.ascontiguousarray(tex.rgb, dtype=np.uint8).reshape(-1)
            rgb_offsets[idx] = rgb_cursor
            widths[idx] = tex.width
            heights[idx] = tex.height
            rgb_chunks.append(rgb_flat)
            rgb_cursor += rgb_flat.size
            if tex.alpha is not None:
                alp_flat = np.ascontiguousarray(tex.alpha, dtype=np.uint8).reshape(-1)
                alpha_offsets[idx] = alp_cursor
                alpha_chunks.append(alp_flat)
                alp_cursor += alp_flat.size

        atlas_rgb = np.concatenate(rgb_chunks) if rgb_chunks else np.zeros((1,), dtype=np.uint8)
        atlas_alpha = np.concatenate(alpha_chunks) if alpha_chunks else np.zeros((1,), dtype=np.uint8)
        self._spr_atlas_cache_key = key
        self._spr_atlas_data = (atlas_rgb, atlas_alpha, rgb_offsets, alpha_offsets, widths, heights)
        return self._spr_atlas_data

    def _validate_grid_map(self, grid_map: GridMap) -> None:
        g = grid_map.grid
        if not isinstance(g, np.ndarray) or g.ndim != 2 or g.shape[0] <= 0 or g.shape[1] <= 0:
            raise ValueError("GridMap.grid must be a non-empty 2D numpy array")
        if g.dtype != np.int32 or not g.flags["C_CONTIGUOUS"]:
            grid_map.grid = np.ascontiguousarray(g, dtype=np.int32)
        gh, gw = int(grid_map.grid.shape[0]), int(grid_map.grid.shape[1])
        grid_map.height = gh
        grid_map.width = gw

        if grid_map.floor_grid is not None:
            fg = grid_map.floor_grid
            if not isinstance(fg, np.ndarray) or fg.ndim != 2 or fg.shape != (gh, gw):
                raise ValueError(
                    f"GridMap.floor_grid shape {getattr(fg, 'shape', None)} does not match grid {(gh, gw)}"
                )
            if fg.dtype != np.int32 or not fg.flags["C_CONTIGUOUS"]:
                grid_map.floor_grid = np.ascontiguousarray(fg, dtype=np.int32)

        if grid_map.ceiling_grid is not None:
            cg = grid_map.ceiling_grid
            if not isinstance(cg, np.ndarray) or cg.ndim != 2 or cg.shape != (gh, gw):
                raise ValueError(
                    f"GridMap.ceiling_grid shape {getattr(cg, 'shape', None)} does not match grid {(gh, gw)}"
                )
            if cg.dtype != np.int32 or not cg.flags["C_CONTIGUOUS"]:
                grid_map.ceiling_grid = np.ascontiguousarray(cg, dtype=np.int32)

    def _check_missing_map_tids(self, grid_map: GridMap) -> None:
        if self.floor_casting:
            self._warn_missing_tid(grid_map.default_floor_id)
        if self.ceiling_casting:
            self._warn_missing_tid(grid_map.default_ceiling_id)
        for d in grid_map.doors.values():
            self._warn_missing_tid(d.texture_id)
        for tid in np.unique(grid_map.grid):
            if int(tid) > 0:
                self._warn_missing_tid(int(tid))
        if self.floor_casting and grid_map.floor_grid is not None:
            for tid in np.unique(grid_map.floor_grid):
                if int(tid) > 0:
                    self._warn_missing_tid(int(tid))
        if self.ceiling_casting and grid_map.ceiling_grid is not None:
            for tid in np.unique(grid_map.ceiling_grid):
                if int(tid) > 0:
                    self._warn_missing_tid(int(tid))

    def _select_lights(self, camera: RayCamera, lights: Sequence[PointLight25D]) -> list[PointLight25D]:
        active, truncated = select_active_lights(lights, float(camera.x), float(camera.y), 16)
        if truncated and not self._warned_light_limit:
            self._warned_light_limit = True
            warnings.warn(
                "RaycasterRenderer: more than 16 PointLight25D sources provided; using the 16 closest lights.",
                UserWarning,
                stacklevel=3,
            )
        return active

    def _pack_doors_and_lights(
        self,
        grid_map: GridMap,
        active_lights: Sequence[PointLight25D],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        door_open = np.full((grid_map.height, grid_map.width), -1.0, dtype=np.float32)
        door_tid = np.zeros((grid_map.height, grid_map.width), dtype=np.int32)
        for (cx, cy), d in grid_map.doors.items():
            if grid_map.in_bounds(cx, cy):
                door_open[cy, cx] = float(d.open_amount)
                door_tid[cy, cx] = int(d.texture_id)
        n_l = min(16, len(active_lights))
        light_arr = np.zeros((max(1, n_l), 8), dtype=np.float32)
        for i in range(n_l):
            lg = active_lights[i]
            light_arr[i, 0] = float(lg.x)
            light_arr[i, 1] = float(lg.y)
            light_arr[i, 2] = float(lg.z)
            light_arr[i, 3] = max(1e-4, float(lg.radius))
            light_arr[i, 4] = float(lg.intensity)
            light_arr[i, 5] = lg.color[0] / 255.0
            light_arr[i, 6] = lg.color[1] / 255.0
            light_arr[i, 7] = lg.color[2] / 255.0
        return door_open, door_tid, light_arr

    def _draw_sky_and_floor_gradient(self, rgb: np.ndarray, horizon: int) -> None:
        rh, _, _ = rgb.shape
        top_c = np.array(self.sky_colors[0], dtype=np.float32)
        hor_c = np.array(self.sky_colors[1], dtype=np.float32)
        h_clamped = max(0, min(rh, horizon))
        if h_clamped > 0:
            t = np.linspace(0.0, 1.0, h_clamped, dtype=np.float32)[:, None]
            grad = np.clip(top_c * (1.0 - t) + hor_c * t, 0.0, 255.0).astype(np.uint8)
            rgb[:h_clamped, :, :] = grad[:, None, :]
        if h_clamped < rh:
            fl_c = np.array(self.fog.color if self.fog.enabled else (48, 52, 60), dtype=np.uint8)
            rgb[h_clamped:, :, :] = fl_c

    def _render_numpy_core(
        self,
        rgb: np.ndarray,
        z_buf: np.ndarray,
        camera: RayCamera,
        grid_map: GridMap,
        lights: Sequence[PointLight25D],
    ) -> None:
        rh, rw, _ = rgb.shape
        cam_pitch = max(-0.55, min(0.55, float(camera.pitch)))
        cam_z = max(0.12, min(0.88, float(camera.z_height)))
        fov_rad = math.radians(max(20.0, min(140.0, float(camera.fov))))
        plane_len = math.tan(fov_rad * 0.5)
        focal_px = (rw * 0.5) / max(1e-5, plane_len)
        horizon = int(round(rh * 0.5 + math.tan(cam_pitch) * (rh * 0.65)))

        dir_x = math.cos(camera.angle)
        dir_y = math.sin(camera.angle)
        plane_x = -dir_y * plane_len
        plane_y = dir_x * plane_len

        if not (self.floor_casting and self.ceiling_casting):
            self._draw_sky_and_floor_gradient(rgb, horizon)
        elif 0 <= horizon < rh:
            # Always paint exact horizon row so open/unwalled columns never retain stale pixels!
            h_col = self.fog.color if self.fog.enabled else self.sky_colors[1]
            rgb[horizon, :, 0] = h_col[0]
            rgb[horizon, :, 1] = h_col[1]
            rgb[horizon, :, 2] = h_col[2]

        # 1. Vectorized Batch-DDA Wall & Sliding Door Raycasting FIRST (lets us skip wall-covered floor/ceiling rows!)
        col_norm = (2.0 * (np.arange(rw, dtype=np.float32) + 0.5) / rw) - 1.0
        ray_dx = (dir_x + plane_x * col_norm).astype(np.float32)
        ray_dy = (dir_y + plane_y * col_norm).astype(np.float32)

        ox, oy = float(camera.x), float(camera.y)
        mx = np.full((rw,), int(math.floor(ox)), dtype=np.int32)
        my = np.full((rw,), int(math.floor(oy)), dtype=np.int32)

        abs_dx = np.abs(ray_dx)
        abs_dy = np.abs(ray_dy)
        delta_x = np.where(abs_dx < 1e-12, 1e30, 1.0 / np.maximum(abs_dx, 1e-12)).astype(np.float32)
        delta_y = np.where(abs_dy < 1e-12, 1e30, 1.0 / np.maximum(abs_dy, 1e-12)).astype(np.float32)

        step_x = np.where(ray_dx < 0.0, -1, 1).astype(np.int32)
        step_y = np.where(ray_dy < 0.0, -1, 1).astype(np.int32)
        side_x = np.where(ray_dx < 0.0, (ox - mx) * delta_x, (mx + 1.0 - ox) * delta_x).astype(np.float32)
        side_y = np.where(ray_dy < 0.0, (oy - my) * delta_y, (my + 1.0 - oy) * delta_y).astype(np.float32)

        hit_dist = np.full((rw,), 1e6, dtype=np.float32)
        hit_side = np.zeros((rw,), dtype=np.int32)
        hit_tid = np.zeros((rw,), dtype=np.int32)
        hit_u = np.zeros((rw,), dtype=np.float32)
        hit_wx = np.zeros((rw,), dtype=np.float32)
        hit_wy = np.zeros((rw,), dtype=np.float32)

        # Handle camera starting inside a solid wall or door cell safely
        s_mx, s_my = int(mx[0]), int(my[0])
        if grid_map.in_bounds(s_mx, s_my) and int(grid_map.grid[s_my, s_mx]) > 0:
            hit_dist[:] = 0.05
            hit_tid[:] = int(grid_map.grid[s_my, s_mx])
            hit_wx[:] = ox
            hit_wy[:] = oy
            idx = np.empty((0,), dtype=np.int32)
        else:
            idx = np.arange(rw, dtype=np.int32)
            start_door = grid_map.doors.get((s_mx, s_my))
            if start_door is not None and start_door.open_amount < 0.999:
                do_s = float(start_door.open_amount)
                tx_s = np.where(
                    np.abs(ray_dx) > 1e-12,
                    (s_mx + 0.5 - ox) / np.where(np.abs(ray_dx) > 1e-12, ray_dx, 1e-12),
                    -1.0,
                )
                ym_s = oy + tx_s * ray_dy
                ux_s = ym_s - s_my
                ok_x = (tx_s > 1e-5) & (tx_s <= 48.0) & (ux_s >= do_s) & (ux_s < 1.0)

                ty_s = np.where(
                    np.abs(ray_dy) > 1e-12,
                    (s_my + 0.5 - oy) / np.where(np.abs(ray_dy) > 1e-12, ray_dy, 1e-12),
                    -1.0,
                )
                xm_s = ox + ty_s * ray_dx
                uy_s = xm_s - s_mx
                ok_y = (ty_s > 1e-5) & (ty_s <= 48.0) & (uy_s >= do_s) & (uy_s < 1.0)

                pick_x = ok_x & (~ok_y | (tx_s <= ty_s))
                pick_y = ok_y & (~pick_x)
                hit_any_s = pick_x | pick_y
                if np.any(hit_any_s):
                    t_win = np.where(pick_x, tx_s, ty_s)
                    u_win = np.where(pick_x, ux_s - do_s, uy_s - do_s)
                    s_win = np.where(pick_x, 0, 1).astype(np.int32)
                    hi_s = np.flatnonzero(hit_any_s)
                    ht_s = np.maximum(1e-4, t_win[hi_s])
                    hit_dist[hi_s] = ht_s
                    hit_side[hi_s] = s_win[hi_s]
                    hit_tid[hi_s] = int(start_door.texture_id)
                    hit_u[hi_s] = u_win[hi_s]
                    hit_wx[hi_s] = ox + ht_s * ray_dx[hi_s]
                    hit_wy[hi_s] = oy + ht_s * ray_dy[hi_s]
                    idx = np.flatnonzero(~hit_any_s).astype(np.int32)
                    mx, my = mx[idx], my[idx]
                    side_x, side_y = side_x[idx], side_y[idx]
                    delta_x, delta_y = delta_x[idx], delta_y[idx]
                    step_x, step_y = step_x[idx], step_y[idx]
                    ray_dx_a, ray_dy_a = ray_dx[idx], ray_dy[idx]
                else:
                    ray_dx_a, ray_dy_a = ray_dx, ray_dy
            else:
                ray_dx_a, ray_dy_a = ray_dx, ray_dy

        door_open_grid, door_tid_grid, _ = self._pack_doors_and_lights(grid_map, lights)
        has_doors = len(grid_map.doors) > 0
        gw, gh = grid_map.width, grid_map.height
        grid = grid_map.grid
        max_dist = max(24.0, float(self.fog.far) + 4.0) if self.fog.enabled else 48.0
        max_steps = int(math.ceil(max_dist * (1.0 + plane_len) * 2.0)) + 16

        # Compact shrinking active-ray arrays (eliminates repeated np.flatnonzero & np.where allocations!)
        a_mx = mx
        a_my = my
        a_sx = side_x
        a_sy = side_y
        a_dx_step = delta_x
        a_dy_step = delta_y
        a_stx = step_x
        a_sty = step_y
        a_rdx = ray_dx_a if idx.size < rw and idx.size > 0 else ray_dx[idx]
        a_rdy = ray_dy_a if idx.size < rw and idx.size > 0 else ray_dy[idx]

        for _ in range(max_steps):
            if idx.size == 0:
                break
            go_x = a_sx < a_sy
            go_y = ~go_x
            step_dist = np.empty_like(a_sx)
            step_dist[go_x] = a_sx[go_x]
            step_dist[go_y] = a_sy[go_y]
            a_sx[go_x] += a_dx_step[go_x]
            a_sy[go_y] += a_dy_step[go_y]
            a_mx[go_x] += a_stx[go_x]
            a_my[go_y] += a_sty[go_y]

            keep = (a_mx >= 0) & (a_mx < gw) & (a_my >= 0) & (a_my < gh) & (step_dist <= max_dist)
            if not np.all(keep):
                idx = idx[keep]
                if idx.size == 0:
                    break
                a_mx, a_my = a_mx[keep], a_my[keep]
                a_sx, a_sy = a_sx[keep], a_sy[keep]
                a_dx_step, a_dy_step = a_dx_step[keep], a_dy_step[keep]
                a_stx, a_sty = a_stx[keep], a_sty[keep]
                a_rdx, a_rdy = a_rdx[keep], a_rdy[keep]
                go_x = go_x[keep]
                step_dist = step_dist[keep]

            vals = grid[a_my, a_mx]
            is_wall = vals > 0
            still = ~is_wall
            if np.any(is_wall):
                w_idx = idx[is_wall]
                w_dist = np.maximum(1e-4, step_dist[is_wall])
                w_side = np.where(go_x[is_wall], 0, 1).astype(np.int32)
                w_wx = ox + w_dist * a_rdx[is_wall]
                w_wy = oy + w_dist * a_rdy[is_wall]
                w_pos = np.where(w_side == 0, w_wy, w_wx)
                hit_dist[w_idx] = w_dist
                hit_side[w_idx] = w_side
                hit_tid[w_idx] = vals[is_wall]
                hit_u[w_idx] = w_pos - np.floor(w_pos)
                hit_wx[w_idx] = w_wx
                hit_wy[w_idx] = w_wy

            if has_doors and np.any(still):
                d_open = door_open_grid[a_my, a_mx]
                in_door = still & (d_open >= 0.0) & (d_open < 0.999)
                if np.any(in_door):
                    di_pos = np.flatnonzero(in_door)
                    dmx = a_mx[di_pos]
                    dmy = a_my[di_pos]
                    do = d_open[di_pos]
                    ds_x = go_x[di_pos]
                    dx_d = a_rdx[di_pos]
                    dy_d = a_rdy[di_pos]
                    t_mid = np.where(
                        ds_x,
                        (dmx + 0.5 - ox) / np.where(np.abs(dx_d) > 1e-12, dx_d, 1e-12),
                        (dmy + 0.5 - oy) / np.where(np.abs(dy_d) > 1e-12, dy_d, 1e-12),
                    )
                    coord = np.where(ds_x, oy + t_mid * dy_d, ox + t_mid * dx_d)
                    u_loc = coord - np.where(ds_x, dmy, dmx)
                    hit_d = (t_mid > 0.0) & (t_mid <= max_dist) & (u_loc >= do) & (u_loc < 1.0)
                    if np.any(hit_d):
                        h_pos = di_pos[hit_d]
                        hi = idx[h_pos]
                        ht = np.maximum(1e-4, t_mid[hit_d])
                        hit_dist[hi] = ht
                        hit_side[hi] = np.where(ds_x[hit_d], 0, 1).astype(np.int32)
                        hit_tid[hi] = door_tid_grid[dmy[hit_d], dmx[hit_d]]
                        hit_u[hi] = u_loc[hit_d] - do[hit_d]
                        hit_wx[hi] = ox + ht * a_rdx[h_pos]
                        hit_wy[hi] = oy + ht * a_rdy[h_pos]
                        still[h_pos] = False

            if not np.all(still):
                idx = idx[still]
                if idx.size == 0:
                    break
                a_mx, a_my = a_mx[still], a_my[still]
                a_sx, a_sy = a_sx[still], a_sy[still]
                a_dx_step, a_dy_step = a_dx_step[still], a_dy_step[still]
                a_stx, a_sty = a_stx[still], a_sty[still]
                a_rdx, a_rdy = a_rdx[still], a_rdy[still]

        z_buf[:] = hit_dist
        valid_cols = np.flatnonzero(hit_tid > 0)
        if valid_cols.size > 0:
            top_f = horizon - (1.0 - cam_z) * (focal_px / hit_dist[valid_cols])
            bot_f = horizon + cam_z * (focal_px / hit_dist[valid_cols])
            line_h = np.maximum(1.0, bot_f - top_f)
            y0_arr = np.clip(np.floor(top_f).astype(np.int32), 0, rh)
            y1_arr = np.clip(np.ceil(bot_f).astype(np.int32), 0, rh)
            all_hit = valid_cols.size == rw
            floor_min_row = max(0, int(y1_arr.min())) if all_hit else max(0, horizon + 1)
            ceil_max_row = min(rh, int(y0_arr.max())) if all_hit else min(rh, horizon)
        else:
            floor_min_row = max(0, horizon + 1)
            ceil_max_row = min(rh, horizon)

        # 2. Vectorized Floor & Ceiling Casting (supports uniform default OR per-cell floor_grid/ceiling_grid!)
        def _cast_plane(
            rows: np.ndarray,
            plane_z: float,
            world_z: float,
            default_tid: int,
            plane_grid: np.ndarray | None,
        ) -> None:
            if rows.size == 0:
                return
            p = np.maximum(np.abs(rows.astype(np.float32) - float(horizon)), 0.5)
            row_dist = (plane_z * focal_px) / p  # (R,)
            wx = ox + row_dist[:, None] * ray_dx[None, :]
            wy = oy + row_dist[:, None] * ray_dy[None, :]

            if plane_grid is None:
                tex = self._get_tex(default_tid)
                tw_i, th_i = tex.width, tex.height
                if (tw_i & (tw_i - 1)) == 0:
                    tx = ((wx + 4096.0) * tw_i).astype(np.int32) & (tw_i - 1)
                else:
                    tx = np.floor(wx * tw_i).astype(np.int32) % tw_i
                if (th_i & (th_i - 1)) == 0:
                    ty = ((wy + 4096.0) * th_i).astype(np.int32) & (th_i - 1)
                else:
                    ty = np.floor(wy * th_i).astype(np.int32) % th_i
                albedo_u16 = tex.rgb[ty, tx].astype(np.uint16)
            else:
                pg_h, pg_w = plane_grid.shape
                cx_i = np.floor(wx).astype(np.int32)
                cy_i = np.floor(wy).astype(np.int32)
                in_b = (cx_i >= 0) & (cx_i < pg_w) & (cy_i >= 0) & (cy_i < pg_h)
                cell_tids = np.full(wx.shape, int(default_tid), dtype=np.int32)
                if np.any(in_b):
                    raw_t = plane_grid[cy_i[in_b], cx_i[in_b]]
                    cell_tids[in_b] = np.where(raw_t > 0, raw_t, int(default_tid))
                albedo_u16 = np.empty((rows.size, rw, 3), dtype=np.uint16)
                for tid_val in np.unique(cell_tids):
                    m_tid = cell_tids == tid_val
                    tex = self._get_tex(int(tid_val))
                    tx_m = np.floor(wx[m_tid] * tex.width).astype(np.int32) % tex.width
                    ty_m = np.floor(wy[m_tid] * tex.height).astype(np.int32) % tex.height
                    albedo_u16[m_tid] = tex.rgb[ty_m, tx_m].astype(np.uint16)
            if lights:
                lit_c = np.clip(
                    compute_point_lighting(wx[::2, ::2], wy[::2, ::2], self.ambient, lights, wz=world_z) * 128.0,
                    0.0,
                    512.0,
                ).astype(np.uint16)
                lit_u16 = np.repeat(np.repeat(lit_c, 2, axis=0), 2, axis=1)[: rows.size, :rw, :]
                albedo_u16 *= lit_u16
                albedo_u16 >>= 7
            else:
                amb_q = np.clip(
                    np.array(
                        [
                            (self.ambient.color[0] / 255.0) * float(self.ambient.intensity) * 128.0,
                            (self.ambient.color[1] / 255.0) * float(self.ambient.intensity) * 128.0,
                            (self.ambient.color[2] / 255.0) * float(self.ambient.intensity) * 128.0,
                        ],
                        dtype=np.float32,
                    ),
                    0.0,
                    512.0,
                ).astype(np.uint16)
                albedo_u16 *= amb_q
                albedo_u16 >>= 7
            np.minimum(albedo_u16, 255, out=albedo_u16)

            if self.fog.enabled:
                f_q = np.clip(self.fog.factor(row_dist) * 256.0, 0.0, 256.0).astype(np.uint16)[:, None, None]
                inv_q = (256 - f_q).astype(np.uint16)
                fog_q = np.array(self.fog.color, dtype=np.uint16)
                albedo_u16 *= inv_q
                albedo_u16 += fog_q * f_q
                albedo_u16 >>= 8
            rgb[rows, :, :] = albedo_u16.astype(np.uint8)

        if self.floor_casting and floor_min_row < rh:
            _cast_plane(
                np.arange(max(horizon + 1, floor_min_row), rh, dtype=np.int32),
                cam_z,
                0.0,
                grid_map.default_floor_id,
                grid_map.floor_grid,
            )
        if self.ceiling_casting and ceil_max_row > 0:
            _cast_plane(
                np.arange(0, min(horizon, ceil_max_row), dtype=np.int32),
                1.0 - cam_z,
                1.0,
                grid_map.default_ceiling_id,
                grid_map.ceiling_grid,
            )

        # 3. Rasterize Wall Columns vectorized by Texture ID in uint16 fixed-point!
        if valid_cols.size == 0:
            return

        col_lit = compute_point_lighting(hit_wx[valid_cols], hit_wy[valid_cols], self.ambient, lights, wz=0.5)
        side_mul = np.where(hit_side[valid_cols] == 1, 0.78, 1.0).astype(np.float32)[:, None]
        col_lit_q = np.clip(col_lit * side_mul * 128.0, 0.0, 512.0).astype(np.uint16)
        col_fog_q = (
            np.clip(self.fog.factor(hit_dist[valid_cols]) * 256.0, 0.0, 256.0).astype(np.uint16)
            if self.fog.enabled
            else np.zeros((valid_cols.size,), dtype=np.uint16)
        )
        fog_q_vec = np.array(self.fog.color, dtype=np.uint16)

        v_tids = hit_tid[valid_cols]
        for tid in np.unique(v_tids):
            mask_t = v_tids == tid
            cols_t = valid_cols[mask_t]
            y0_t = y0_arr[mask_t]
            y1_t = y1_arr[mask_t]
            ymin = int(y0_t.min())
            ymax = int(y1_t.max())
            if ymax <= ymin:
                continue
            top_t = top_f[mask_t]
            lh_t = line_h[mask_t]
            lit_t = col_lit_q[mask_t]
            fog_t = col_fog_q[mask_t]

            tex = self._get_tex(int(tid))
            tx_t = (hit_u[cols_t] * tex.width).astype(np.int32) % tex.width
            # Shade & fog the compact (tex.height x K) source columns ONCE before vertical stretch (~5-10x faster!)
            src_cols = tex.rgb[:, tx_t, :].astype(np.uint16)  # (tex_h, K, 3)
            src_cols *= lit_t[None, :, :]
            src_cols >>= 7
            np.minimum(src_cols, 255, out=src_cols)
            if self.fog.enabled:
                f_s = fog_t[None, :, None]
                inv_s = (256 - f_s).astype(np.uint16)
                src_cols *= inv_s
                src_cols += fog_q_vec * f_s
                src_cols >>= 8
            shaded_cols = src_cols.astype(np.uint8)

            y_sub = np.arange(ymin, ymax, dtype=np.float32)[:, None]
            in_span = (y_sub >= y0_t[None, :]) & (y_sub < y1_t[None, :])
            ty_2d = np.clip(
                ((y_sub - top_t[None, :]) * (tex.height / lh_t[None, :])).astype(np.int32),
                0,
                tex.height - 1,
            )
            k_idx = np.arange(cols_t.size, dtype=np.int32)[None, :]
            pix_u8 = shaded_cols[ty_2d, k_idx]
            sub_dst = rgb[ymin:ymax, cols_t, :]
            np.copyto(sub_dst, pix_u8, where=in_span[:, :, None])
            rgb[ymin:ymax, cols_t, :] = sub_dst

    def _project_and_sort_sprites(
        self,
        camera: RayCamera,
        sprites: Sequence[BillboardSprite],
    ) -> list[tuple[float, float, BillboardSprite]]:
        fov_rad = math.radians(max(20.0, min(140.0, float(camera.fov))))
        plane_len = math.tan(fov_rad * 0.5)
        dir_x = math.cos(camera.angle)
        dir_y = math.sin(camera.angle)
        inv_plane = 1.0 / max(1e-5, plane_len)

        ordered: list[tuple[float, float, BillboardSprite]] = []
        for sp in sprites:
            if not sp.visible:
                continue
            sx = float(sp.x) - float(camera.x)
            sy = float(sp.y) - float(camera.y)
            trans_y = sx * dir_x + sy * dir_y
            if trans_y <= 0.08:
                continue
            trans_x = (-sx * dir_y + sy * dir_x) * inv_plane
            ordered.append((trans_y, trans_x, sp))
        ordered.sort(key=lambda it: it[0], reverse=True)
        return ordered

    def _render_sprites_native(
        self,
        rgb: np.ndarray,
        z_buf: np.ndarray,
        camera: RayCamera,
        sprites: Sequence[BillboardSprite],
        lights: Sequence[PointLight25D],
        light_arr: np.ndarray,
    ) -> int:
        if not sprites:
            return 0
        ordered = self._project_and_sort_sprites(camera, sprites)
        if not ordered:
            return 0

        from ..core.native_bridge import NATIVE_25D_LIB

        lib = NATIVE_25D_LIB
        if lib is None:
            return self._render_sprites(rgb, z_buf, camera, sprites, lights)

        rh, rw, _ = rgb.shape
        n_spr = len(ordered)
        spr_data = np.empty((n_spr, 8), dtype=np.float32)
        spr_tex_idx = np.empty((n_spr,), dtype=np.int32)
        unique_textures: list[Texture25D] = []
        tex_to_idx: dict[tuple[int, int], int] = {}

        for i, (trans_y, trans_x, sp) in enumerate(ordered):
            tex = sp.select_texture(camera.x, camera.y)
            tkey = tex.cache_key()
            tidx = tex_to_idx.get(tkey)
            if tidx is None:
                tidx = len(unique_textures)
                tex_to_idx[tkey] = tidx
                unique_textures.append(tex)
            spr_tex_idx[i] = tidx
            spr_data[i, 0] = float(sp.x)
            spr_data[i, 1] = float(sp.y)
            spr_data[i, 2] = float(sp.z)
            spr_data[i, 3] = float(sp.scale_w)
            spr_data[i, 4] = float(sp.scale_h)
            spr_data[i, 5] = float(sp.emissive)
            spr_data[i, 6] = float(trans_y)
            spr_data[i, 7] = float(trans_x)

        atlas_rgb, atlas_alpha, rgb_offsets, alpha_offsets, widths, heights = self._prepare_sprite_atlas(
            unique_textures
        )
        n_lights = min(16, len(lights))
        cam_pitch = max(-0.55, min(0.55, float(camera.pitch)))
        cam_z = max(0.12, min(0.88, float(camera.z_height)))

        return int(
            lib.pf25d_render_sprites(
                rgb.ctypes.data,
                z_buf.ctypes.data,
                rw,
                rh,
                cam_pitch,
                cam_z,
                float(camera.fov),
                1 if self.fog.enabled else 0,
                float(self.fog.near),
                float(self.fog.far),
                float(self.fog.color[0]),
                float(self.fog.color[1]),
                float(self.fog.color[2]),
                float(self.ambient.intensity),
                float(self.ambient.color[0] / 255.0),
                float(self.ambient.color[1] / 255.0),
                float(self.ambient.color[2] / 255.0),
                n_lights,
                light_arr.ctypes.data,
                n_spr,
                spr_data.ctypes.data,
                spr_tex_idx.ctypes.data,
                atlas_rgb.ctypes.data,
                atlas_alpha.ctypes.data,
                rgb_offsets.ctypes.data,
                alpha_offsets.ctypes.data,
                widths.ctypes.data,
                heights.ctypes.data,
                len(unique_textures),
            )
        )

    def _render_sprites(
        self,
        rgb: np.ndarray,
        z_buf: np.ndarray,
        camera: RayCamera,
        sprites: Sequence[BillboardSprite],
        lights: Sequence[PointLight25D],
    ) -> int:
        if not sprites:
            return 0
        ordered = self._project_and_sort_sprites(camera, sprites)
        if not ordered:
            return 0

        rh, rw, _ = rgb.shape
        cam_pitch = max(-0.55, min(0.55, float(camera.pitch)))
        cam_z = max(0.12, min(0.88, float(camera.z_height)))
        fov_rad = math.radians(max(20.0, min(140.0, float(camera.fov))))
        plane_len = math.tan(fov_rad * 0.5)
        focal_px = (rw * 0.5) / max(1e-5, plane_len)
        horizon = int(round(rh * 0.5 + math.tan(cam_pitch) * (rh * 0.65)))

        drawn = 0
        fog_c = np.array(self.fog.color, dtype=np.float32)
        for trans_y, trans_x, sp in ordered:
            screen_cx = (rw * 0.5) * (1.0 + trans_x / trans_y)
            spr_h = abs((focal_px / trans_y) * float(sp.scale_h))
            spr_w = abs((focal_px / trans_y) * float(sp.scale_w))
            if spr_w < 1.0 or spr_h < 1.0:
                continue

            # Bottom sits at world z = sp.z relative to eye z_height
            bot_y = horizon + (cam_z - float(sp.z)) * (focal_px / trans_y)
            top_y = bot_y - spr_h
            x0 = max(0, int(math.floor(screen_cx - spr_w * 0.5)))
            x1 = min(rw, int(math.ceil(screen_cx + spr_w * 0.5)))
            y0 = max(0, int(math.floor(top_y)))
            y1 = min(rh, int(math.ceil(bot_y)))
            if x1 <= x0 or y1 <= y0:
                continue

            vis_cols_rel = np.flatnonzero(trans_y < z_buf[x0:x1])
            if vis_cols_rel.size == 0:
                continue
            vis_cols = x0 + vis_cols_rel

            tex = sp.select_texture(camera.x, camera.y)
            lit = compute_point_lighting(
                float(sp.x),
                float(sp.y),
                self.ambient,
                lights,
                wz=float(sp.z) + 0.5 * float(sp.scale_h),
            )
            if sp.emissive > 0.0:
                lit = np.maximum(lit, float(sp.emissive))
            shaded_src = np.clip(tex.rgb.astype(np.float32) * lit[None, None, :], 0.0, 255.0)
            if self.fog.enabled:
                f_val = float(self.fog.factor(trans_y))
                if f_val > 0.0:
                    shaded_src = shaded_src * (1.0 - f_val) + fog_c * f_val
            shaded_u8 = np.clip(shaded_src, 0.0, 255.0).astype(np.uint8)

            tx = np.clip(
                ((vis_cols.astype(np.float32) - (screen_cx - spr_w * 0.5)) * (tex.width / spr_w)).astype(np.int32),
                0,
                tex.width - 1,
            )
            ys = np.arange(y0, y1, dtype=np.float32)
            ty = np.clip(((ys - top_y) * (tex.height / spr_h)).astype(np.int32), 0, tex.height - 1)

            patch_u8 = shaded_u8[ty[:, None], tx[None, :]]
            near_alpha = min(1.0, (trans_y - 0.08) / 0.27) if trans_y < 0.35 else 1.0

            if near_alpha < 0.999:
                dest = rgb[y0:y1, vis_cols, :]
                blended = (
                    dest.astype(np.float32) * (1.0 - near_alpha) + patch_u8.astype(np.float32) * near_alpha
                ).astype(np.uint8)
                if tex.alpha is not None:
                    mask = tex.alpha[ty[:, None], tx[None, :]] >= 128
                    dest[mask] = blended[mask]
                    rgb[y0:y1, vis_cols, :] = dest
                else:
                    rgb[y0:y1, vis_cols, :] = blended
            elif tex.alpha is not None:
                mask = tex.alpha[ty[:, None], tx[None, :]] >= 128
                dest = rgb[y0:y1, vis_cols, :]
                dest[mask] = patch_u8[mask]
                rgb[y0:y1, vis_cols, :] = dest
            else:
                rgb[y0:y1, vis_cols, :] = patch_u8
            drawn += 1

        return drawn

    def render(
        self,
        screen: pygame.Surface,
        camera: RayCamera,
        grid_map: GridMap,
        sprites: Sequence[BillboardSprite] = (),
        lights: Sequence[PointLight25D] = (),
    ) -> dict[str, int | bool]:
        validate_finite(
            "RayCamera",
            x=camera.x,
            y=camera.y,
            angle=camera.angle,
            pitch=camera.pitch,
            z_height=camera.z_height,
            fov=camera.fov,
        )
        self._validate_grid_map(grid_map)
        active_lights = self._select_lights(camera, lights)

        sw, sh = screen.get_size()
        rw = max(32, int(round(sw * self.render_scale)))
        rh = max(24, int(round(sh * self.render_scale)))
        self._fb.resize(rw, rh)
        if self._z_buffer.size != rw:
            self._z_buffer = np.full((rw,), 1e6, dtype=np.float32)

        used_native = False
        from ..core.native_bridge import HAS_NATIVE_25D, NATIVE_25D_LIB

        lib = NATIVE_25D_LIB
        if self.use_native and HAS_NATIVE_25D and lib is not None:
            self._check_missing_map_tids(grid_map)
            atlas_rgb, offsets, widths, heights, n_tids = self._prepare_native_textures()
            door_open, door_tid, light_arr = self._pack_doors_and_lights(grid_map, active_lights)
            n_lights = len(active_lights)
            cam_pitch = max(-0.55, min(0.55, float(camera.pitch)))
            cam_z = max(0.12, min(0.88, float(camera.z_height)))
            horizon_c = int(round(rh * 0.5 + math.tan(cam_pitch) * (rh * 0.65)))
            if not (self.floor_casting and self.ceiling_casting):
                self._draw_sky_and_floor_gradient(self._fb.rgb, horizon_c)
            elif 0 <= horizon_c < rh:
                h_col = self.fog.color if self.fog.enabled else self.sky_colors[1]
                self._fb.rgb[horizon_c, :, 0] = h_col[0]
                self._fb.rgb[horizon_c, :, 1] = h_col[1]
                self._fb.rgb[horizon_c, :, 2] = h_col[2]
            fg_ptr = grid_map.floor_grid.ctypes.data if grid_map.floor_grid is not None else 0
            cg_ptr = grid_map.ceiling_grid.ctypes.data if grid_map.ceiling_grid is not None else 0
            lib.pf25d_render_raycast(
                self._fb.rgb.ctypes.data,
                self._z_buffer.ctypes.data,
                rw,
                rh,
                grid_map.grid.ctypes.data,
                door_open.ctypes.data,
                door_tid.ctypes.data,
                fg_ptr,
                cg_ptr,
                grid_map.width,
                grid_map.height,
                int(grid_map.default_floor_id),
                int(grid_map.default_ceiling_id),
                1 if self.floor_casting else 0,
                1 if self.ceiling_casting else 0,
                float(camera.x),
                float(camera.y),
                float(camera.angle),
                cam_pitch,
                cam_z,
                float(camera.fov),
                1 if self.fog.enabled else 0,
                float(self.fog.near),
                float(self.fog.far),
                float(self.fog.color[0]),
                float(self.fog.color[1]),
                float(self.fog.color[2]),
                float(self.ambient.intensity),
                float(self.ambient.color[0] / 255.0),
                float(self.ambient.color[1] / 255.0),
                float(self.ambient.color[2] / 255.0),
                n_lights,
                light_arr.ctypes.data,
                atlas_rgb.ctypes.data,
                offsets.ctypes.data,
                widths.ctypes.data,
                heights.ctypes.data,
                n_tids,
            )
            used_native = True
            sprites_drawn = self._render_sprites_native(
                self._fb.rgb,
                self._z_buffer,
                camera,
                sprites,
                active_lights,
                light_arr,
            )
        else:
            self._render_numpy_core(self._fb.rgb, self._z_buffer, camera, grid_map, active_lights)
            sprites_drawn = self._render_sprites(self._fb.rgb, self._z_buffer, camera, sprites, active_lights)

        self._fb.blit_to(screen)
        return {"columns": rw, "sprites_drawn": sprites_drawn, "native": used_native}

    def draw_minimap(
        self,
        screen: pygame.Surface,
        camera: RayCamera,
        grid_map: GridMap,
        rect: pygame.Rect,
        sprites: Sequence[BillboardSprite] = (),
    ) -> None:
        """Draw a crisp translucent top-down tactical minimap showing walls, doors, sprites, and camera FOV."""
        r = pygame.Rect(rect)
        if r.width < 16 or r.height < 16:
            return
        surf = pygame.Surface((r.width, r.height), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 14, 24, 200), (0, 0, r.width, r.height), border_radius=6)
        pad = 4
        cell_w = (r.width - pad * 2) / max(1, grid_map.width)
        cell_h = (r.height - pad * 2) / max(1, grid_map.height)

        for cy in range(grid_map.height):
            for cx in range(grid_map.width):
                rx = pad + cx * cell_w
                ry = pad + cy * cell_h
                val = int(grid_map.grid[cy, cx])
                if val > 0:
                    pygame.draw.rect(
                        surf,
                        (108, 124, 152, 235),
                        (rx, ry, max(1, cell_w - 0.5), max(1, cell_h - 0.5)),
                    )
                elif (cx, cy) in grid_map.doors:
                    d = grid_map.doors[(cx, cy)]
                    col = (56, 208, 246, 235) if d.open_amount < 0.75 else (44, 118, 92, 180)
                    pygame.draw.rect(surf, col, (rx, ry, max(1, cell_w - 0.5), max(1, cell_h - 0.5)))

        for sp in sprites:
            if not sp.visible:
                continue
            sx = int(pad + sp.x * cell_w)
            sy = int(pad + sp.y * cell_h)
            pygame.draw.circle(surf, (250, 204, 56, 240), (sx, sy), max(2, int(min(cell_w, cell_h) * 0.25)))

        px = pad + camera.x * cell_w
        py = pad + camera.y * cell_h
        half_fov = math.radians(camera.fov) * 0.5
        cone_len = min(cell_w, cell_h) * 2.4
        for da in (-half_fov, half_fov):
            ex = px + math.cos(camera.angle + da) * cone_len
            ey = py + math.sin(camera.angle + da) * cone_len
            pygame.draw.line(surf, (118, 242, 255, 190), (px, py), (ex, ey), 1)
        pygame.draw.circle(surf, (74, 222, 128, 255), (int(px), int(py)), max(3, int(min(cell_w, cell_h) * 0.3)))
        pygame.draw.rect(surf, (56, 189, 248, 230), (0, 0, r.width, r.height), 2, border_radius=6)
        screen.blit(surf, r.topleft)
