from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence
import pygame

from ..core.lighting import Fog25D, validate_finite
from ..core.texture import Texture25D


@dataclass
class RoadProp:
    """Roadside billboard sprite anchored at lateral road-width multiple `offset_x` (`±1.0` = road edge)."""

    offset_x: float
    texture: Texture25D
    scale: float = 1.0


@dataclass
class RoadSegment:
    """Single track slice in a classic OutRun / Super Hang-On pseudo-3D highway."""

    curve: float = 0.0
    elevation: float = 0.0
    road_width: float = 2000.0
    props: list[RoadProp] = field(default_factory=list)


class RoadTrack:
    """Looping segmented road geometry with helpers to construct straightaways, curves, hills, and seamless closure."""

    def __init__(
        self,
        segments: Sequence[RoadSegment] | None = None,
        segment_length: float = 200.0,
    ) -> None:
        self.segment_length: float = max(10.0, float(segment_length))
        self.segments: list[RoadSegment] = list(segments) if segments is not None else []
        self._last_y: float = float(self.segments[-1].elevation) if self.segments else 0.0

    @property
    def total_length(self) -> float:
        return len(self.segments) * self.segment_length

    @property
    def is_closed(self) -> bool:
        if len(self.segments) < 2:
            return True
        return abs(self.segments[-1].elevation - self.segments[0].elevation) < 1e-3

    def add_straight(self, count: int, road_width: float = 2000.0) -> RoadTrack:
        for _ in range(max(0, int(count))):
            self.segments.append(RoadSegment(curve=0.0, elevation=self._last_y, road_width=road_width))
        return self

    def add_curve(self, count: int, curve: float, hill: float = 0.0, road_width: float = 2000.0) -> RoadTrack:
        n = max(1, int(count))
        start_y = self._last_y
        end_y = start_y + float(hill) * self.segment_length * 0.25
        for i in range(n):
            t = (i + 1) / n
            # Smooth ease-in-out curve & hill profile
            ease = 0.5 - 0.5 * math.cos(t * math.pi)
            y_cur = start_y + (end_y - start_y) * ease
            c_cur = float(curve) * math.sin(t * math.pi)
            self.segments.append(RoadSegment(curve=c_cur, elevation=y_cur, road_width=road_width))
        self._last_y = end_y
        return self

    def add_hill(self, count: int, height: float, road_width: float = 2000.0) -> RoadTrack:
        return self.add_curve(count, curve=0.0, hill=height, road_width=road_width)

    def close(self, count: int = 30, road_width: float | None = None) -> RoadTrack:
        """Smoothly ease elevation (and road width) back to segment 0 so the track loops seamlessly."""
        if not self.segments:
            return self
        n = max(1, int(count))
        start_y = self._last_y
        end_y = float(self.segments[0].elevation)
        start_w = float(self.segments[-1].road_width)
        end_w = float(self.segments[0].road_width if road_width is None else road_width)
        for i in range(n):
            t = (i + 1) / n
            ease = 0.5 - 0.5 * math.cos(t * math.pi)
            y_cur = start_y + (end_y - start_y) * ease
            w_cur = start_w + (end_w - start_w) * ease
            self.segments.append(RoadSegment(curve=0.0, elevation=y_cur, road_width=w_cur))
        self._last_y = end_y
        return self

    def segment_at_z(self, z: float) -> RoadSegment | None:
        if not self.segments:
            return None
        idx = int(math.floor(z / self.segment_length)) % len(self.segments)
        return self.segments[idx]


def _blend_color(
    c: tuple[int, int, int],
    fog_c: tuple[int, int, int],
    f: float,
) -> tuple[int, int, int]:
    if f <= 0.0:
        return c
    inv = 1.0 - f
    return (
        max(0, min(255, int(c[0] * inv + fog_c[0] * f))),
        max(0, min(255, int(c[1] * inv + fog_c[1] * f))),
        max(0, min(255, int(c[2] * inv + fog_c[2] * f))),
    )


class PseudoRoadRenderer:
    """
    Classic OutRun / Super Hang-On pseudo-3D road renderer with curves, rolling hills,
    hill-crest horizon clipping, alternating grass/rumble/lane stripes, and clipped roadside props.
    """

    def __init__(
        self,
        road_width: float = 2000.0,
        camera_height: float = 1000.0,
        camera_depth: float = 0.84,
        draw_distance: int = 160,
        rumble_length: int = 3,
        lanes: int = 3,
        fog: Fog25D | None = None,
        sky_colors: tuple[tuple[int, int, int], tuple[int, int, int]] = ((22, 56, 128), (255, 152, 96)),
    ) -> None:
        self.road_width: float = float(road_width)
        self.camera_height: float = float(camera_height)
        self.camera_depth: float = float(camera_depth)
        self.draw_distance: int = max(10, int(draw_distance))
        self.rumble_length: int = max(1, int(rumble_length))
        self.lanes: int = max(1, int(lanes))
        self.fog: Fog25D = fog if fog is not None else Fog25D(enabled=True, color=sky_colors[1], near=50.0, far=float(draw_distance))
        self.sky_colors = sky_colors
        self._sky_cache_key: tuple | None = None
        self._sky_cache_surf: pygame.Surface | None = None

    def _draw_sky(self, screen: pygame.Surface, horizon_y: int) -> None:
        sw, sh = screen.get_size()
        h_y = max(0, min(sh, int(horizon_y)))
        key = (sw, sh, h_y, self.sky_colors)
        if self._sky_cache_key != key or self._sky_cache_surf is None:
            surf = pygame.Surface((sw, sh))
            top_c, hor_c = self.sky_colors
            step = 3
            for y in range(0, h_y + step, step):
                t = min(1.0, y / max(1.0, float(h_y)))
                c = (
                    int(top_c[0] + (hor_c[0] - top_c[0]) * t),
                    int(top_c[1] + (hor_c[1] - top_c[1]) * t),
                    int(top_c[2] + (hor_c[2] - top_c[2]) * t),
                )
                pygame.draw.rect(surf, c, (0, y, sw, step))
            if h_y < sh:
                pygame.draw.rect(surf, (46, 118, 52), (0, h_y, sw, sh - h_y))
            # Stylized retro horizon sun
            sun_r = max(16, int(sh * 0.10))
            pygame.draw.circle(surf, (255, 224, 128), (int(sw * 0.68), max(sun_r, h_y - sun_r // 3)), sun_r)
            self._sky_cache_key = key
            self._sky_cache_surf = surf
        screen.blit(self._sky_cache_surf, (0, 0))

    @staticmethod
    def _draw_quad(
        screen: pygame.Surface,
        color: tuple[int, int, int],
        x1: float,
        y1: float,
        w1: float,
        x2: float,
        y2: float,
        w2: float,
    ) -> None:
        pts = [
            (int(x1 - w1), int(y1)),
            (int(x2 - w2), int(y2)),
            (int(x2 + w2), int(y2)),
            (int(x1 + w1), int(y1)),
        ]
        pygame.draw.polygon(screen, color, pts)

    def render(
        self,
        screen: pygame.Surface,
        track: RoadTrack,
        camera_z: float,
        player_x: float = 0.0,
        camera_y_offset: float = 0.0,
    ) -> dict[str, int]:
        validate_finite(
            "PseudoRoadRenderer.render",
            camera_z=camera_z,
            player_x=player_x,
            camera_y_offset=camera_y_offset,
            road_width=self.road_width,
        )
        sw, sh = screen.get_size()
        half_w = sw * 0.5
        half_h = sh * 0.5
        n_segs = len(track.segments)
        if n_segs < 2:
            self._draw_sky(screen, int(half_h))
            return {"segments_drawn": 0, "props_drawn": 0}

        seg_len = track.segment_length
        total_len = track.total_length
        cam_z = float(camera_z) % total_len
        base_idx = int(math.floor(cam_z / seg_len)) % n_segs
        base_pct = (cam_z % seg_len) / seg_len

        base_seg = track.segments[base_idx]
        next_seg = track.segments[(base_idx + 1) % n_segs]
        player_y = base_seg.elevation + (next_seg.elevation - base_seg.elevation) * base_pct
        cam_y = player_y + self.camera_height + float(camera_y_offset)
        width_scale = max(0.05, float(self.road_width) / 2000.0)

        self._draw_sky(screen, int(half_h))

        # Pass 1: Project segments front-to-back tracking curve accumulation & hill max_y horizon clipping
        x_acc = 0.0
        dx = -(base_seg.curve * base_pct)
        max_y = float(sh)
        projected: list[tuple] = []
        draw_n = min(self.draw_distance, n_segs - 1)

        def _project(wx: float, wy: float, wz: float, rw_seg: float) -> tuple[float, float, float, float]:
            dz = max(1.0, wz)
            scale = self.camera_depth / dz
            sx = half_w + scale * wx * half_w
            sy = half_h - scale * (wy - cam_y) * half_h
            sw_p = scale * rw_seg * half_w
            return sx, sy, sw_p, scale

        for n in range(draw_n):
            idx = (base_idx + n) % n_segs
            nxt_idx = (idx + 1) % n_segs
            seg = track.segments[idx]
            seg_next = track.segments[nxt_idx]

            z1 = (n - base_pct) * seg_len
            z2 = (n + 1 - base_pct) * seg_len
            if z2 <= 1.0:
                x_acc += dx
                dx += seg.curve
                continue

            eff_rw = seg.road_width * width_scale
            eff_rw_next = seg_next.road_width * width_scale
            px_world = float(player_x) * eff_rw
            sx1, sy1, sw1, sc1 = _project(-px_world - x_acc, seg.elevation, max(1.0, z1), eff_rw)
            sx2, sy2, sw2, _ = _project(-px_world - x_acc - dx, seg_next.elevation, z2, eff_rw_next)

            x_acc += dx
            dx += seg.curve

            if sy2 >= max_y:
                # Road strip is below screen bottom or behind hill crest; still keep close-range props so foreground trees don't pop out!
                if z1 > 0.0 and seg.props and sy1 >= sh:
                    projected.append((n, idx, seg, sx1, sy1, sw1, sx2, sy2, sw2, sc1, max_y, False))
                continue

            projected.append((n, idx, seg, sx1, sy1, sw1, sx2, sy2, sw2, sc1, max_y, True))
            max_y = sy2

        # Pass 2: Draw visible road polygons & roadside props back-to-front!
        fog_c = self.fog.color
        props_drawn = 0
        max_prop_w = sw * 6.5
        fade_start_w = sw * 1.5
        for n, idx, seg, sx1, sy1, sw1, sx2, sy2, sw2, sc1, clip_y, draw_road in reversed(projected):
            if draw_road:
                stripe = (idx // self.rumble_length) & 1
                grass_c = (44, 148, 56) if stripe == 0 else (34, 124, 48)
                rumble_c = (218, 48, 44) if stripe == 0 else (238, 238, 242)
                road_c = (78, 82, 92) if stripe == 0 else (68, 72, 82)
                lane_c = (242, 236, 186) if stripe == 0 else None

                fog_f = float(self.fog.factor(float(n))) if self.fog.enabled else 0.0
                grass_c = _blend_color(grass_c, fog_c, fog_f)
                rumble_c = _blend_color(rumble_c, fog_c, fog_f)
                road_c = _blend_color(road_c, fog_c, fog_f)

                y_top = int(sy2)
                y_bot = min(int(clip_y), int(sy1))
                if y_bot > y_top:
                    pygame.draw.rect(screen, grass_c, (0, y_top, sw, y_bot - y_top))
                    self._draw_quad(screen, rumble_c, sx1, sy1, sw1 * 1.18, sx2, sy2, sw2 * 1.18)
                    self._draw_quad(screen, road_c, sx1, sy1, sw1, sx2, sy2, sw2)
                    if lane_c is not None and self.lanes > 1:
                        lc = _blend_color(lane_c, fog_c, fog_f)
                        l_w1 = max(1.0, sw1 * 0.025)
                        l_w2 = max(1.0, sw2 * 0.025)
                        for ln in range(1, self.lanes):
                            frac = -1.0 + (2.0 * ln / self.lanes)
                            self._draw_quad(screen, lc, sx1 + sw1 * frac, sy1, l_w1, sx2 + sw2 * frac, sy2, l_w2)

            # Render roadside billboard props clipped cleanly above hill crests (`clip_y`) with smooth near fade
            if seg.props:
                max_vis_y = min(sh, int(clip_y))
                for prop in seg.props:
                    dest_w = int(sw1 * 0.54 * float(prop.scale))
                    dest_h = dest_w
                    if dest_w < 3 or dest_w > max_prop_w:
                        continue
                    fade = 1.0
                    if dest_w > fade_start_w:
                        fade = max(0.0, min(1.0, (max_prop_w - dest_w) / max(1.0, max_prop_w - fade_start_w)))
                    if fade <= 1e-3:
                        continue

                    px = int(sx1 + sw1 * float(prop.offset_x) - dest_w * 0.5)
                    py = int(sy1 - dest_h)
                    if py >= sh:
                        continue

                    src_surf = prop.texture.to_surface()
                    if dest_w > sw:
                        vis_x0 = max(0, px)
                        vis_x1 = min(sw, px + dest_w)
                        vis_y0 = max(0, py)
                        vis_y1 = min(max_vis_y, py + dest_h)
                        if vis_x1 <= vis_x0 or vis_y1 <= vis_y0:
                            continue
                        # Crop to visible viewport sub-rect before scaling to avoid large off-screen allocations
                        src_w, src_h = src_surf.get_size()
                        u0 = int(math.floor(((vis_x0 - px) / dest_w) * src_w))
                        u1 = int(math.ceil(((vis_x1 - px) / dest_w) * src_w))
                        v0 = int(math.floor(((vis_y0 - py) / dest_h) * src_h))
                        v1 = int(math.ceil(((vis_y1 - py) / dest_h) * src_h))
                        u0 = max(0, min(src_w - 1, u0))
                        v0 = max(0, min(src_h - 1, v0))
                        u1 = max(u0 + 1, min(src_w, u1))
                        v1 = max(v0 + 1, min(src_h, v1))
                        sub = src_surf.subsurface(pygame.Rect(u0, v0, u1 - u0, v1 - v0))
                        scaled = pygame.transform.scale(sub, (vis_x1 - vis_x0, vis_y1 - vis_y0))
                        if fade < 0.999:
                            scaled.set_alpha(max(1, int(round(255.0 * fade))))
                        screen.blit(scaled, (vis_x0, vis_y0))
                    else:
                        clip_h = min(dest_h, int(clip_y) - py)
                        if clip_h <= 1:
                            continue
                        scaled = pygame.transform.scale(src_surf, (dest_w, dest_h))
                        if fade < 0.999:
                            scaled.set_alpha(max(1, int(round(255.0 * fade))))
                        if clip_h < dest_h:
                            screen.blit(scaled, (px, py), pygame.Rect(0, 0, dest_w, clip_h))
                        else:
                            screen.blit(scaled, (px, py))
                    props_drawn += 1

        return {"segments_drawn": sum(1 for item in projected if item[11]), "props_drawn": props_drawn}
