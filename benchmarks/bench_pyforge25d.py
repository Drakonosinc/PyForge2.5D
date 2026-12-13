"""Headless FPS benchmark across all 4 PyForge2.5D engines (C99 Native vs Pure NumPy)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pyforge25d as pf


def bench(label: str, fn, frames: int = 40) -> float:
    for _ in range(3):
        fn(0)
    t0 = time.perf_counter()
    for i in range(frames):
        fn(i)
    dt = max(1e-6, time.perf_counter() - t0)
    fps = frames / dt
    print(f"{label:<46} {fps:7.1f} FPS  ({dt * 1000.0 / frames:5.2f} ms/frame)")
    return fps


def main() -> None:
    pygame.init()
    screen = pygame.Surface((960, 540))

    # 1. Raycaster setup (walls + doors + floor/ceiling + 2 lights + sprites)
    raw = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 2, 0, 1],
        [1, 1, 0, 1, 1, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    gmap = pf.GridMap(raw, default_floor_id=3, default_ceiling_id=4)
    gmap.add_door(4, 2, texture_id=5, open_amount=0.35)
    textures = {
        1: pf.ProceduralTextures.brick(64),
        2: pf.ProceduralTextures.wood(64),
        3: pf.ProceduralTextures.tile_floor(64),
        4: pf.ProceduralTextures.stone(64),
        5: pf.ProceduralTextures.door_metal(64),
    }
    sprites = [
        pf.BillboardSprite(3.2, 1.8, pf.ProceduralTextures.pillar_sprite(64), scale_w=0.65, scale_h=0.95),
        pf.BillboardSprite(2.5, 3.1, pf.ProceduralTextures.orb_sprite(64), z=0.2, scale_w=0.5, scale_h=0.5),
    ]
    orb64 = pf.ProceduralTextures.orb_sprite(64)
    many_sprites = [
        pf.BillboardSprite(1.6 + (i % 8) * 0.9, 1.6 + (i // 8) * 0.45, orb64, scale_w=0.4, scale_h=0.4)
        for i in range(100)
    ]
    lights = [
        pf.PointLight25D(2.5, 3.1, radius=5.2, intensity=1.3),
        pf.PointLight25D(6.0, 2.2, radius=5.5, intensity=1.3),
    ]
    ray_c99 = pf.RaycasterRenderer(textures, render_scale=1.0, ambient=pf.AmbientLight25D(0.35), use_native=True)
    ray_np05 = pf.RaycasterRenderer(textures, render_scale=0.5, ambient=pf.AmbientLight25D(0.35), use_native=False)
    ray_np075 = pf.RaycasterRenderer(textures, render_scale=0.75, ambient=pf.AmbientLight25D(0.35), use_native=False)

    print(f"PyForge2.5D v{pf.__version__} Benchmark @ 960x540  (HAS_NATIVE_25D={pf.HAS_NATIVE_25D})")
    print("-" * 74)
    if pf.HAS_NATIVE_25D:
        bench("Raycaster C99   (scale=1.00, 960x540)", lambda i: ray_c99.render(screen, pf.RayCamera(2.2, 2.2, 0.2 + i * 0.03), gmap, sprites, lights))
        bench("Raycaster C99   (100 sprites, 960x540)", lambda i: ray_c99.render(screen, pf.RayCamera(1.4, 1.4, 0.7 + i * 0.01), gmap, many_sprites, lights))
    bench("Raycaster NumPy (scale=0.50, 480x270)", lambda i: ray_np05.render(screen, pf.RayCamera(2.2, 2.2, 0.2 + i * 0.03), gmap, sprites, lights))
    bench("Raycaster NumPy (scale=0.75, 720x405)", lambda i: ray_np075.render(screen, pf.RayCamera(2.2, 2.2, 0.2 + i * 0.03), gmap, sprites, lights), frames=25)

    # 2. Mode-7 & OutRun
    m7_tex = pf.ProceduralTextures.road_asphalt(128)
    m7_c99 = pf.Mode7Renderer(m7_tex, render_scale=1.0, use_native=True)
    m7_np = pf.Mode7Renderer(m7_tex, render_scale=0.5, use_native=False)
    if pf.HAS_NATIVE_25D:
        bench("Mode-7    C99   (scale=1.00, 960x540)", lambda i: m7_c99.render(screen, pf.Mode7Camera(64.0 + i * 2.0, 64.0, 32.0, i * 0.03)))
    bench("Mode-7    NumPy (scale=0.50, 480x270)", lambda i: m7_np.render(screen, pf.Mode7Camera(64.0 + i * 2.0, 64.0, 32.0, i * 0.03)))

    tree_tex = pf.ProceduralTextures.tree_sprite(64)
    track = pf.RoadTrack().add_straight(40).add_curve(60, 3.2, 40.0).add_hill(40, -40.0).add_curve(60, -2.8).close(30)
    for idx in range(0, len(track.segments), 6):
        track.segments[idx].props.append(pf.RoadProp(-1.5, tree_tex))
        track.segments[idx].props.append(pf.RoadProp(1.5, tree_tex))
    road_r = pf.PseudoRoadRenderer(draw_distance=140)
    bench("OutRun PseudoRoad (140 segs, 960x540)", lambda i: road_r.render(screen, track, camera_z=i * 150.0))

    # 3. Sprite Stacking (32 rotating volumetric stacks)
    car = pf.StackPrimitives.make_car()
    tree = pf.StackPrimitives.make_tree()
    objs = [pf.StackedObject(car if k % 2 == 0 else tree, x=(k % 8 - 3.5) * 32.0, y=(k // 8 - 1.5) * 32.0, angle=k * 0.4) for k in range(32)]
    s_rend = pf.StackRenderer()
    bench("Sprite Stacking (32 objs, 960x540)", lambda i: s_rend.render(screen, pf.StackCamera(zoom=1.8, rotation=i * 0.05, tilt=0.65), objs))

    # 4. Isometric (20x20 = 400 lit textured tiles) + 15k IsoMap build & pick_tile
    imap = pf.IsoMap()
    grass = pf.ProceduralTextures.grass(32)
    stone = pf.ProceduralTextures.stone(32)
    for gx in range(20):
        for gy in range(20):
            imap.set_column(gx, gy, height=1 + ((gx + gy) % 2), top_texture=grass, side_texture=stone)
    i_cam = pf.IsoCamera(x=10.0, y=10.0, zoom=0.85)
    i_rend = pf.IsoRenderer(ambient=pf.AmbientLight25D(0.6))
    i_lights = [pf.PointLight25D(10.0, 10.0, radius=8.0, intensity=1.2)]
    bench("Isometric 2.5D  (400+ lit tiles)", lambda i: i_rend.render(screen, i_cam, imap, lights=i_lights))

    t0 = time.perf_counter()
    imap15 = pf.IsoMap()
    for gx in range(125):
        for gy in range(120):
            imap15.set_column(gx, gy, height=1, top_texture=grass, side_texture=stone)
    build_ms = (time.perf_counter() - t0) * 1000.0
    print(f"{'IsoMap 15,000 tiles build':<46} {build_ms:7.2f} ms total")
    icam15 = pf.IsoCamera(60.0, 60.0, zoom=1.0)
    bench("IsoCamera.pick_tile (15,000 tiles)", lambda i: icam15.pick_tile(480, 270, imap15, screen), frames=50)

    pygame.quit()


if __name__ == "__main__":
    main()
