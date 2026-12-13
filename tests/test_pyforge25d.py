from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame


class TestPyForge25D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()
        pygame.display.set_mode((640, 360))

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def test_01_core_textures_lighting_and_pixelbuffer(self) -> None:
        from pyforge25d.core import (
            AmbientLight25D,
            Fog25D,
            PixelBuffer,
            PointLight25D,
            ProceduralTextures,
            Texture25D,
            compute_point_lighting,
        )

        # 1. Texture25D solid & Surface roundtrip (including alpha)
        solid = Texture25D.solid(16, 16, (40, 120, 220))
        self.assertEqual(solid.width, 16)
        self.assertEqual(solid.height, 16)
        self.assertEqual(solid.rgb.dtype, np.uint8)
        self.assertEqual(tuple(solid.rgb[0, 0]), (40, 120, 220))
        self.assertFalse(solid.has_cutout)

        surf = pygame.Surface((16, 16), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))
        pygame.draw.rect(surf, (255, 64, 32, 255), (4, 4, 8, 8))
        tex_alpha = Texture25D.from_surface(surf)
        self.assertTrue(tex_alpha.has_cutout)
        self.assertIsNotNone(tex_alpha.alpha)
        self.assertEqual(int(tex_alpha.alpha[0, 0]), 0)
        self.assertEqual(int(tex_alpha.alpha[8, 8]), 255)
        self.assertEqual(tuple(tex_alpha.rgb[8, 8]), (255, 64, 32))
        rt_surf = tex_alpha.to_surface()
        self.assertEqual(rt_surf.get_size(), (16, 16))

        # 2. All 11 ProceduralTextures generators
        opaque_gens = (
            ProceduralTextures.checker,
            ProceduralTextures.brick,
            ProceduralTextures.stone,
            ProceduralTextures.wood,
            ProceduralTextures.grass,
            ProceduralTextures.tile_floor,
            ProceduralTextures.road_asphalt,
            ProceduralTextures.door_metal,
        )
        for gen in opaque_gens:
            t = gen(32)
            self.assertEqual((t.height, t.width, 3), t.rgb.shape)
            self.assertEqual(t.rgb.dtype, np.uint8)

        sprite_gens = (
            ProceduralTextures.pillar_sprite,
            ProceduralTextures.orb_sprite,
            ProceduralTextures.tree_sprite,
        )
        for gen in sprite_gens:
            t = gen(32)
            self.assertEqual((t.height, t.width, 3), t.rgb.shape)
            self.assertTrue(t.has_cutout)

        # 3. Fog25D factor & RGB blend
        fog = Fog25D(enabled=True, color=(10, 20, 30), near=2.0, far=12.0)
        self.assertAlmostEqual(float(fog.factor(0.0)), 0.0)
        self.assertAlmostEqual(float(fog.factor(7.0)), 0.5)
        self.assertAlmostEqual(float(fog.factor(20.0)), 1.0)
        blended = fog.apply_rgb(np.array([[[210, 120, 30]]], dtype=np.uint8), np.array([[7.0]], dtype=np.float32))
        self.assertEqual(tuple(blended[0, 0]), (110, 70, 30))

        # 4. AmbientLight25D + PointLight25D radial falloff math
        amb = AmbientLight25D(intensity=0.25, color=(255, 255, 255))
        light = PointLight25D(x=4.0, y=4.0, radius=4.0, intensity=1.0, color=(255, 200, 100))
        wx = np.array([4.0, 6.0, 10.0], dtype=np.float32)
        wy = np.array([4.0, 4.0, 4.0], dtype=np.float32)
        mult = compute_point_lighting(wx, wy, amb, [light])
        self.assertEqual(mult.shape, (3, 3))
        # At center (d=0): falloff = 1.0 -> R = 0.25 + 1.0 = 1.25
        self.assertAlmostEqual(float(mult[0, 0]), 1.25, places=3)
        # At half radius (d=2, r=4): falloff = (1 - 0.5)^2 = 0.25 -> R = 0.25 + 0.25 = 0.50
        self.assertAlmostEqual(float(mult[1, 0]), 0.50, places=3)
        # Outside radius (d=6 > 4): ambient only = 0.25
        self.assertAlmostEqual(float(mult[2, 0]), 0.25, places=3)

        # 5. PixelBuffer blit at 1:1 and scaled target sizes
        pb = PixelBuffer(160, 90)
        pb.clear((30, 60, 90))
        pb.rgb[45, 80] = (250, 180, 40)
        target_same = pygame.Surface((160, 90))
        pb.blit_to(target_same)
        self.assertEqual(target_same.get_at((80, 45))[:3], (250, 180, 40))
        target_big = pygame.Surface((320, 180))
        pb.blit_to(target_big)
        self.assertEqual(target_big.get_at((160, 90))[:3], (250, 180, 40))

    def test_02_raycaster_dda_doors_collision_and_billboards(self) -> None:
        from pyforge25d.core import AmbientLight25D, Fog25D, PointLight25D, ProceduralTextures, Texture25D
        from pyforge25d.raycaster import (
            BillboardSprite,
            FirstPerson25DController,
            GridMap,
            RayCamera,
            RaycasterRenderer,
        )

        # 7x7 dungeon room with dividing wall & sliding door at (3, 3)
        raw = [
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]
        gmap = GridMap(raw, default_floor_id=3, default_ceiling_id=4)
        gmap.add_door(3, 3, texture_id=2, open_amount=0.0, speed=2.0)

        # 1. Review Focus #1: axis-aligned rays (dx=0, dy=0), exact integer origin, and origin inside solid cell
        hit_x = gmap.raycast_2d(1.5, 1.5, 1.0, 0.0)
        self.assertIsNotNone(hit_x)
        self.assertEqual((hit_x.cell_x, hit_x.cell_y), (3, 1))
        self.assertAlmostEqual(hit_x.distance, 1.5, places=3)

        hit_y = gmap.raycast_2d(2.0, 2.0, 0.0, -1.0)
        self.assertIsNotNone(hit_y)
        self.assertEqual((hit_y.cell_x, hit_y.cell_y), (2, 0))
        self.assertAlmostEqual(hit_y.distance, 1.0, places=3)

        hit_inside = gmap.raycast_2d(0.5, 0.5, 1.0, 0.0)
        self.assertIsNotNone(hit_inside)
        self.assertEqual((hit_inside.cell_x, hit_inside.cell_y), (0, 0))

        # 2. Review Focus #2: sliding door closed -> half-open -> open (>= 0.75) pass-through
        self.assertTrue(gmap.is_solid(3.5, 3.5))
        door_hit_closed = gmap.raycast_2d(1.5, 3.5, 1.0, 0.0)
        self.assertIsNotNone(door_hit_closed)
        self.assertTrue(door_hit_closed.is_door)
        self.assertAlmostEqual(door_hit_closed.distance, 2.0, places=3)  # recessed midpoint x=3.5

        # Half-open door (open_amount=0.5): upper half (y=3.2) passes through to far wall x=6, lower half (y=3.8) hits door!
        gmap.doors[(3, 3)].open_amount = 0.5
        self.assertTrue(gmap.is_solid(3.5, 3.5))
        hit_open_gap = gmap.raycast_2d(1.5, 3.2, 1.0, 0.0)
        self.assertIsNotNone(hit_open_gap)
        self.assertEqual((hit_open_gap.cell_x, hit_open_gap.cell_y), (6, 3))
        hit_solid_half = gmap.raycast_2d(1.5, 3.8, 1.0, 0.0)
        self.assertIsNotNone(hit_solid_half)
        self.assertTrue(hit_solid_half.is_door)

        # Toggle door & animate until open_amount >= 0.75 -> passable!
        gmap.toggle_door(3, 3)
        gmap.update_doors(0.5)
        self.assertGreaterEqual(gmap.doors[(3, 3)].open_amount, 0.75)
        self.assertFalse(gmap.is_solid(3.5, 3.5))

        # 3. Sliding wall collision & walking through open door
        cam = RayCamera(x=1.5, y=3.5, angle=0.0, pitch=0.0, z_height=0.5, fov=66.0)
        ctrl = FirstPerson25DController(cam, move_speed=4.0, collision_radius=0.22)
        # Try ramming left wall at x=1.0 -> clamped safely >= 1.22
        ctrl.move(gmap, dt=0.5, forward=-1.0)
        self.assertGreaterEqual(cam.x, 1.21)
        # Walk forward right through the open door at x=3.5
        cam.x, cam.y, cam.angle = 2.6, 3.5, 0.0
        for _ in range(10):
            ctrl.move(gmap, dt=0.05, forward=1.0)
        self.assertGreater(cam.x, 3.8)

        # 4. 4-directional BillboardSprite angle selection
        dirs = [
            Texture25D.solid(8, 8, (255, 0, 0)),
            Texture25D.solid(8, 8, (0, 255, 0)),
            Texture25D.solid(8, 8, (0, 0, 255)),
            Texture25D.solid(8, 8, (255, 255, 0)),
        ]
        bs = BillboardSprite(x=5.0, y=3.5, texture=dirs[0], directional_textures=dirs, facing_angle=0.0)
        chosen = {
            tuple(bs.select_texture(7.0, 3.5).rgb[0, 0]),
            tuple(bs.select_texture(5.0, 5.5).rgb[0, 0]),
            tuple(bs.select_texture(3.0, 3.5).rgb[0, 0]),
            tuple(bs.select_texture(5.0, 1.5).rgb[0, 0]),
        }
        self.assertEqual(len(chosen), 4)

        # 5. Full NumPy render (walls + floor/ceiling + dynamic PointLight + Z-buffered sprites + minimap)
        tex = {
            1: ProceduralTextures.brick(32),
            2: ProceduralTextures.door_metal(32),
            3: ProceduralTextures.tile_floor(32),
            4: ProceduralTextures.stone(32),
        }
        gmap.doors[(3, 3)].open_amount = 0.0
        cam.x, cam.y, cam.angle = 1.5, 3.5, 0.0
        vis_sprite = BillboardSprite(x=2.4, y=3.5, texture=ProceduralTextures.orb_sprite(32), scale_w=0.6, scale_h=0.6)
        occluded_sprite = BillboardSprite(x=5.0, y=3.5, texture=ProceduralTextures.pillar_sprite(32))

        surf_dark = pygame.Surface((320, 180))
        surf_lit = pygame.Surface((320, 180))
        renderer = RaycasterRenderer(
            textures=tex,
            render_scale=0.5,
            fog=Fog25D(enabled=True, near=2.0, far=12.0),
            ambient=AmbientLight25D(intensity=0.25),
            floor_casting=True,
            ceiling_casting=True,
            use_native=False,
        )
        stats_dark = renderer.render(surf_dark, cam, gmap, sprites=[vis_sprite, occluded_sprite], lights=[])
        stats_lit = renderer.render(
            surf_lit,
            cam,
            gmap,
            sprites=[vis_sprite, occluded_sprite],
            lights=[PointLight25D(x=2.0, y=3.5, radius=4.5, intensity=1.4, color=(255, 220, 140))],
        )
        self.assertGreater(stats_dark["columns"], 0)
        self.assertGreaterEqual(stats_dark["sprites_drawn"], 1)
        self.assertGreater(stats_lit["columns"], 0)
        self.assertGreaterEqual(stats_lit["sprites_drawn"], 1)
        # Dynamic point light must measurably brighten the scene!
        mean_dark = float(pygame.surfarray.array3d(surf_dark).mean())
        mean_lit = float(pygame.surfarray.array3d(surf_lit).mean())
        self.assertGreater(mean_lit, mean_dark + 10.0)

        # Minimap overlay draws cleanly onto screen
        renderer.draw_minimap(surf_lit, cam, gmap, pygame.Rect(6, 6, 84, 84), sprites=[vis_sprite])

    def test_03_sprite_stacking_cache_camera_and_render(self) -> None:
        from pyforge25d.stacking import (
            StackCamera,
            StackedObject,
            StackPrimitives,
            StackRenderer,
            VoxelSliceStack,
        )

        # 1. Spritesheet extraction (horizontal & vertical)
        sheet_h = pygame.Surface((48, 16), pygame.SRCALPHA)
        for i, col in enumerate(((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255))):
            pygame.draw.rect(sheet_h, col, (i * 16, 0, 16, 16))
        st_h = VoxelSliceStack.from_spritesheet(sheet_h, 16, 16, horizontal=True)
        self.assertEqual(len(st_h.slices), 3)
        self.assertEqual(st_h.slices[1].get_at((8, 8))[:3], (0, 255, 0))

        sheet_v = pygame.Surface((16, 64), pygame.SRCALPHA)
        for i in range(4):
            pygame.draw.rect(sheet_v, (40 + i * 50, 100, 180, 255), (0, i * 16, 16, 16))
        st_v = VoxelSliceStack.from_spritesheet(sheet_v, 16, 16, horizontal=False)
        self.assertEqual(len(st_v.slices), 4)

        # 2. StackCamera world_to_screen <-> screen_to_world exact roundtrip
        cam = StackCamera(x=12.0, y=-8.0, zoom=2.2, rotation=0.73, tilt=0.62)
        sx, sy = cam.world_to_screen(28.5, 14.2, z=0.0, screen_size=(640, 360))
        rx, ry = cam.screen_to_world(sx, sy, screen_size=(640, 360))
        self.assertAlmostEqual(rx, 28.5, places=3)
        self.assertAlmostEqual(ry, 14.2, places=3)

        # 3. Review Focus #3: angle wrapping, empty stack, non-positive scale, and LRU cache cap
        empty = VoxelSliceStack([])
        self.assertEqual(empty.get_rotated_slices(-3.14, 1.0), [])
        car = StackPrimitives.make_car()
        self.assertEqual(car.get_rotated_slices(0.0, 0.0), [])
        self.assertEqual(len(car.get_rotated_slices(-3.14159, 1.5)), len(car.slices))
        self.assertEqual(len(car.get_rotated_slices(10.0 * math.pi, 1.5)), len(car.slices))

        bounded = VoxelSliceStack(car.slices, angle_steps=360, max_cache_entries=32)
        for k in range(200):
            bounded.get_rotated_slices(k * 0.07, 1.0 + (k % 3) * 0.25)
        self.assertLessEqual(len(bounded._cache), 32)

        # 4. Depth sorting (foreground red stack occludes background blue stack) + full render
        red_stack = VoxelSliceStack([pygame.Surface((16, 16), pygame.SRCALPHA) for _ in range(6)])
        blue_stack = VoxelSliceStack([pygame.Surface((16, 16), pygame.SRCALPHA) for _ in range(6)])
        for s in red_stack.slices:
            s.fill((230, 40, 40, 255))
        for s in blue_stack.slices:
            s.fill((40, 70, 230, 255))

        cam_flat = StackCamera(x=0.0, y=0.0, zoom=2.0, rotation=0.0, tilt=0.7)
        obj_bg = StackedObject(blue_stack, x=0.0, y=-2.0, angle=0.0, scale=1.0)
        obj_fg = StackedObject(red_stack, x=0.0, y=2.0, angle=0.0, scale=1.0)
        surf = pygame.Surface((320, 180))
        renderer = StackRenderer(ground_color=(30, 36, 48), grid_enabled=True)
        stats = renderer.render(surf, cam_flat, [obj_fg, obj_bg, StackedObject(StackPrimitives.make_tree(), x=45.0, y=0.0), StackedObject(StackPrimitives.make_house(), x=-55.0, y=0.0), StackedObject(StackPrimitives.make_crate(), x=20.0, y=25.0)])
        self.assertEqual(stats["objects_drawn"], 5)
        # Center overlaps both bg & fg -> foreground red must be on top!
        cx_px = surf.get_at((160, 90))[:3]
        self.assertGreater(cx_px[0], cx_px[2] + 80)

    def test_04_mode7_plane_and_outrun_pseudo_road(self) -> None:
        from pyforge25d.core import Fog25D, ProceduralTextures
        from pyforge25d.mode7 import (
            Mode7Camera,
            Mode7Renderer,
            Mode7Sprite,
            PseudoRoadRenderer,
            RoadProp,
            RoadTrack,
        )

        # 1. Mode-7 Perspective Ground Plane + Sprites + Review Focus #4 (extreme pitch/horizon)
        ground_tex = ProceduralTextures.checker(64, (220, 224, 232), (48, 136, 72), cells=4)
        m7_rend = Mode7Renderer(
            ground_texture=ground_tex,
            render_scale=0.5,
            wrap=True,
            fog=Fog25D(enabled=True, color=(150, 195, 240), near=80.0, far=420.0),
            sky_colors=((28, 72, 160), (150, 195, 240)),
            use_native=False,
        )
        cam = Mode7Camera(x=32.0, y=32.0, height=28.0, angle=0.0, pitch=0.0, fov=70.0, horizon_ratio=0.45)
        spr = Mode7Sprite(x=96.0, y=32.0, texture=ProceduralTextures.tree_sprite(32), z=0.0, scale=28.0)
        surf = pygame.Surface((320, 180))
        stats = m7_rend.render(surf, cam, sprites=[spr])
        self.assertEqual(stats["sprites_drawn"], 1)
        # Sky pixel near top must look blue, ground pixel near bottom distinct from sky
        top_px = surf.get_at((160, 8))[:3]
        self.assertGreater(top_px[2], top_px[0] + 40)

        # Extreme pitch pushing horizon above & below viewport must never crash!
        for ext_pitch in (-2.0, 2.0):
            cam.pitch = ext_pitch
            m7_rend.render(surf, cam, sprites=[spr])
        cam.pitch = 0.0

        # 2. OutRun Segmented Pseudo-3D Curved & Hilly Road + Review Focus #4 (negative & wrap-around z)
        tree_tex = ProceduralTextures.tree_sprite(32)
        track = RoadTrack(segment_length=200.0)
        track.add_straight(40)
        track.add_curve(60, curve=3.2, hill=40.0)
        track.add_hill(40, height=-30.0)
        track.add_curve(60, curve=-2.8, hill=0.0)
        for idx in range(0, len(track.segments), 6):
            track.segments[idx].props.append(RoadProp(offset_x=-1.45, texture=tree_tex, scale=1.0))
            track.segments[idx].props.append(RoadProp(offset_x=1.45, texture=tree_tex, scale=1.0))
        self.assertEqual(len(track.segments), 200)
        self.assertAlmostEqual(track.total_length, 200 * 200.0)

        road_rend = PseudoRoadRenderer(draw_distance=140, fog=Fog25D(enabled=True, color=(255, 162, 108), near=40.0, far=140.0))
        for z_test in (-500.0, 0.0, track.total_length * 2.5 + 120.0):
            r_stats = road_rend.render(surf, track, camera_z=z_test, player_x=0.15)
            self.assertGreater(r_stats["segments_drawn"], 20)
        # Road center near bottom of screen must be dark asphalt (not sky)
        road_px = surf.get_at((160, 170))[:3]
        self.assertLess(road_px[0], 140)

    def test_05_isometric_projection_picking_elevation_and_lighting(self) -> None:
        from pyforge25d.core import AmbientLight25D, PointLight25D, ProceduralTextures
        from pyforge25d.isometric import IsoCamera, IsoEntity, IsoMap, IsoRenderer, IsoTile

        # 1. Exact grid_to_screen <-> screen_to_grid roundtrip (including fractional & z > 0)
        cam = IsoCamera(x=3.0, y=3.0, zoom=1.2, tile_w=64, tile_h=32, elevation_px=24)
        for gx, gy, z in ((0.0, 0.0, 0.0), (4.5, 2.25, 0.0), (5.0, 3.0, 2.0)):
            sx, sy = cam.grid_to_screen(gx, gy, z=z, screen_size=(640, 360))
            rx, ry = cam.screen_to_grid(sx, sy, z=z, screen_size=(640, 360))
            self.assertAlmostEqual(rx, gx, places=3)
            self.assertAlmostEqual(ry, gy, places=3)

        # 2. Unit-stacked elevation columns + bridge overhang + get_highest_tile
        imap = IsoMap()
        grass = ProceduralTextures.grass(32)
        stone = ProceduralTextures.stone(32)
        wood = ProceduralTextures.wood(32)
        for gx in range(6):
            for gy in range(6):
                imap.set_column(gx, gy, height=1, top_texture=grass, side_texture=stone)
        imap.set_column(3, 3, height=3, top_texture=stone, side_texture=stone)
        # Sparse elevated bridge block leaving z=1 empty underneath!
        imap.set_tile(2, 3, 2, IsoTile(2, 3, 2, top_texture=wood, side_left_texture=wood, side_right_texture=wood))
        self.assertEqual(imap.get_highest_tile(3, 3).z, 2)
        self.assertIsNone(imap.get_tile(2, 3, 1))
        self.assertIsNotNone(imap.get_tile(2, 3, 2))

        # 3. Review Focus #5: Elevated foreground tile picking wins over lower tile behind it; empty sky -> None
        # Top center of tile (3,3,z=2) sits at grid (3.5, 3.5, z=3.0)
        pick_sx, pick_sy = cam.grid_to_screen(3.5, 3.5, z=3.0, screen_size=(640, 360))
        picked = cam.pick_tile(pick_sx, pick_sy, imap, screen_size=(640, 360))
        self.assertIsNotNone(picked)
        self.assertEqual((picked.gx, picked.gy, picked.z), (3, 3, 2))
        self.assertIsNone(cam.pick_tile(2.0, 2.0, imap, screen_size=(640, 360)))

        # 4. Cached textured IsoRenderer with fractional IsoEntity, AmbientLight25D, PointLight25D & highlight
        ent = IsoEntity(gx=1.35, gy=2.75, z=1.0, texture=ProceduralTextures.orb_sprite(32), scale=0.85)
        surf_dark = pygame.Surface((320, 180))
        surf_lit = pygame.Surface((320, 180))
        renderer = IsoRenderer(bg_color=(14, 18, 28), ambient=AmbientLight25D(intensity=0.25))
        s_dark = renderer.render(surf_dark, cam, imap, entities=[ent], lights=[], highlight_tile=picked)
        s_lit = renderer.render(
            surf_lit,
            cam,
            imap,
            entities=[ent],
            lights=[PointLight25D(x=3.5, y=3.5, radius=5.0, intensity=1.4, color=(255, 220, 140))],
            highlight_tile=picked,
        )
        self.assertGreater(s_dark["tiles_drawn"], 30)
        self.assertEqual(s_dark["entities_drawn"], 1)
        self.assertGreater(s_lit["tiles_drawn"], 30)
        self.assertEqual(s_lit["entities_drawn"], 1)
        self.assertGreater(len(renderer._face_cache), 0)
        mean_dark = float(pygame.surfarray.array3d(surf_dark).mean())
        mean_lit = float(pygame.surfarray.array3d(surf_lit).mean())
        self.assertGreater(mean_lit, mean_dark + 5.0)

    def test_06_native_c99_vs_numpy_parity_and_public_exports(self) -> None:
        import pyforge25d
        from pyforge25d.core import HAS_NATIVE_25D, build_native_25d

        # 1. Verify clean top-level re-exports
        self.assertEqual(pyforge25d.__version__, "1.0.0")
        for sym in (
            "Texture25D",
            "ProceduralTextures",
            "Fog25D",
            "AmbientLight25D",
            "PointLight25D",
            "PixelBuffer",
            "HAS_NATIVE_25D",
            "GridMap",
            "RayCamera",
            "FirstPerson25DController",
            "BillboardSprite",
            "RaycasterRenderer",
            "VoxelSliceStack",
            "StackPrimitives",
            "StackCamera",
            "StackedObject",
            "StackRenderer",
            "Mode7Camera",
            "Mode7Sprite",
            "Mode7Renderer",
            "RoadTrack",
            "PseudoRoadRenderer",
            "IsoTile",
            "IsoEntity",
            "IsoMap",
            "IsoCamera",
            "IsoRenderer",
        ):
            self.assertTrue(hasattr(pyforge25d, sym), f"Missing top-level export: {sym}")

        # 2. C99 vs NumPy visual parity check (<= 6.0 mean abs RGB diff out of 255) when native is active!
        if not HAS_NATIVE_25D:
            build_native_25d(force=False)

        if pyforge25d.HAS_NATIVE_25D:
            # 2a. Raycaster parity (walls + sliding door + floor/ceiling + dynamic point light + fog)
            raw = [
                [1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 0, 1],
                [1, 0, 0, 1, 0, 1],
                [1, 0, 0, 0, 0, 1],
                [1, 1, 1, 1, 1, 1],
            ]
            gmap = pyforge25d.GridMap(raw, default_floor_id=3, default_ceiling_id=4)
            gmap.add_door(3, 3, texture_id=2, open_amount=0.35)
            tex = {
                1: pyforge25d.ProceduralTextures.brick(32),
                2: pyforge25d.ProceduralTextures.door_metal(32),
                3: pyforge25d.ProceduralTextures.tile_floor(32),
                4: pyforge25d.ProceduralTextures.stone(32),
            }
            cam = pyforge25d.RayCamera(x=1.6, y=2.7, angle=0.35, pitch=0.05, z_height=0.5, fov=66.0)
            fog = pyforge25d.Fog25D(enabled=True, color=(18, 22, 34), near=2.0, far=12.0)
            amb = pyforge25d.AmbientLight25D(intensity=0.35)
            lights = [pyforge25d.PointLight25D(x=2.4, y=2.5, radius=4.5, intensity=1.2, color=(255, 210, 140))]

            s_np = pygame.Surface((320, 180))
            s_c99 = pygame.Surface((320, 180))
            r_np = pyforge25d.RaycasterRenderer(tex, render_scale=0.5, fog=fog, ambient=amb, use_native=False)
            r_c99 = pyforge25d.RaycasterRenderer(tex, render_scale=0.5, fog=fog, ambient=amb, use_native=True)
            st_np = r_np.render(s_np, cam, gmap, lights=lights)
            st_c99 = r_c99.render(s_c99, cam, gmap, lights=lights)
            self.assertFalse(st_np["native"])
            self.assertTrue(st_c99["native"])
            diff_ray = float(np.abs(pygame.surfarray.array3d(s_np).astype(np.float32) - pygame.surfarray.array3d(s_c99).astype(np.float32)).mean())
            self.assertLessEqual(diff_ray, 6.0, f"Raycaster C99 vs NumPy mean diff too high: {diff_ray:.2f}")

            # 2b. Mode-7 parity (wrapped plane + fog)
            g_tex = pyforge25d.ProceduralTextures.checker(64)
            m7_cam = pyforge25d.Mode7Camera(x=40.0, y=24.0, height=30.0, angle=0.42, pitch=0.04, fov=70.0)
            m7_fog = pyforge25d.Fog25D(enabled=True, color=(150, 195, 240), near=80.0, far=380.0)
            m_np = pyforge25d.Mode7Renderer(g_tex, render_scale=0.5, wrap=True, fog=m7_fog, use_native=False)
            m_c99 = pyforge25d.Mode7Renderer(g_tex, render_scale=0.5, wrap=True, fog=m7_fog, use_native=True)
            ms_np = m_np.render(s_np, m7_cam)
            ms_c99 = m_c99.render(s_c99, m7_cam)
            self.assertFalse(ms_np["native"])
            self.assertTrue(ms_c99["native"])
            diff_m7 = float(np.abs(pygame.surfarray.array3d(s_np).astype(np.float32) - pygame.surfarray.array3d(s_c99).astype(np.float32)).mean())
            self.assertLessEqual(diff_m7, 6.0, f"Mode-7 C99 vs NumPy mean diff too high: {diff_m7:.2f}")

    def test_07_final_review_important_fixes(self) -> None:
        import pyforge25d as pf

        # Fix 1: Horizon row (y == horizon) must never retain stale previous-frame pixels on open/unwalled maps!
        open_map = pf.GridMap([[0] * 6 for _ in range(6)], default_floor_id=1, default_ceiling_id=2)
        tex = {1: pf.ProceduralTextures.tile_floor(32), 2: pf.ProceduralTextures.stone(32)}
        cam = pf.RayCamera(x=3.0, y=3.0, angle=0.0, pitch=0.0, z_height=0.5, fov=66.0)
        fog = pf.Fog25D(enabled=True, color=(14, 24, 42), near=1.0, far=6.0)
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            rend = pf.RaycasterRenderer(tex, render_scale=0.5, fog=fog, floor_casting=True, ceiling_casting=True, use_native=use_nat)
            surf = pygame.Surface((320, 180))
            rend._fb.resize(160, 90)
            rend._fb.clear((255, 0, 255))  # bright magenta poison from previous frame!
            rend.render(surf, cam, open_map)
            horizon_row = rend._fb.rgb[45, :, :]
            self.assertFalse(np.any((horizon_row[:, 0] == 255) & (horizon_row[:, 2] == 255)), f"Stale magenta pixel on horizon row (native={use_nat})")

        # Fix 2: GridMap.floor_grid and ceiling_grid per-tile textures must actually render differently!
        raw_room = [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
        fgrid_a = [[3] * 5 for _ in range(5)]
        fgrid_b = [[4] * 5 for _ in range(5)]
        gm_a = pf.GridMap(raw_room, default_floor_id=3, default_ceiling_id=3, floor_grid=fgrid_a, ceiling_grid=fgrid_a)
        gm_b = pf.GridMap(raw_room, default_floor_id=3, default_ceiling_id=3, floor_grid=fgrid_b, ceiling_grid=fgrid_b)
        tex_fg = {
            1: pf.Texture25D.solid(16, 16, (100, 100, 100)),
            3: pf.Texture25D.solid(16, 16, (220, 40, 40)),
            4: pf.Texture25D.solid(16, 16, (40, 40, 220)),
        }
        cam_r = pf.RayCamera(x=2.5, y=2.5, angle=0.0)
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            r = pf.RaycasterRenderer(tex_fg, render_scale=0.5, fog=pf.Fog25D(enabled=False), use_native=use_nat)
            sa = pygame.Surface((240, 140))
            sb = pygame.Surface((240, 140))
            r.render(sa, cam_r, gm_a)
            r.render(sb, cam_r, gm_b)
            diff_fg = float(np.abs(pygame.surfarray.array3d(sa).astype(np.float32) - pygame.surfarray.array3d(sb).astype(np.float32)).mean())
            self.assertGreater(diff_fg, 10.0, f"floor_grid/ceiling_grid ignored (native={use_nat})")
            # Direct floor & ceiling pixel verification (red vs blue per-tile textures)
            fl_a, fl_b = sa.get_at((120, 136)), sb.get_at((120, 136))
            cl_a, cl_b = sa.get_at((120, 4)), sb.get_at((120, 4))
            self.assertGreater(fl_a.r - fl_a.b, 80, f"Expected red floor in gm_a, got {fl_a} (native={use_nat})")
            self.assertGreater(fl_b.b - fl_b.r, 80, f"Expected blue floor in gm_b, got {fl_b} (native={use_nat})")
            self.assertGreater(cl_a.r - cl_a.b, 80, f"Expected red ceiling in gm_a, got {cl_a} (native={use_nat})")
            self.assertGreater(cl_b.b - cl_b.r, 80, f"Expected blue ceiling in gm_b, got {cl_b} (native={use_nat})")

        # Fix 3: C99 missing texture ID fallback must match NumPy _fallback_tex parity!
        if pf.HAS_NATIVE_25D:
            miss_map = pf.GridMap([[99, 99, 99], [99, 0, 99], [99, 99, 99]], default_floor_id=98, default_ceiling_id=97)
            s_np = pygame.Surface((240, 140))
            s_c99 = pygame.Surface((240, 140))
            r_np = pf.RaycasterRenderer({}, render_scale=0.5, fog=pf.Fog25D(enabled=False), use_native=False)
            r_c99 = pf.RaycasterRenderer({}, render_scale=0.5, fog=pf.Fog25D(enabled=False), use_native=True)
            r_c99._fb.resize(120, 70)
            r_c99._fb.clear((255, 0, 255))
            r_np.render(s_np, pf.RayCamera(1.5, 1.5, 0.2), miss_map)
            r_c99.render(s_c99, pf.RayCamera(1.5, 1.5, 0.2), miss_map)
            diff_miss = float(np.abs(pygame.surfarray.array3d(s_np).astype(np.float32) - pygame.surfarray.array3d(s_c99).astype(np.float32)).mean())
            self.assertLessEqual(diff_miss, 3.0, f"C99 missing-texture fallback diverges from NumPy: {diff_miss:.2f}")

        # Fix 4: Ray starting inside a door cell looking toward door midpoint must hit the door panel!
        dmap = pf.GridMap([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]])
        dmap.add_door(2, 1, texture_id=2, open_amount=0.0)
        hit_d = dmap.raycast_2d(2.2, 1.5, 1.0, 0.0)
        self.assertIsNotNone(hit_d)
        self.assertTrue(hit_d.is_door)
        self.assertAlmostEqual(hit_d.distance, 0.3, places=3)

        # Fix 5: OutRun close-range RoadProp must stay visible even after its segment bottom drops past screen bottom!
        tree_t = pf.ProceduralTextures.tree_sprite(32)
        trk = pf.RoadTrack(segment_length=200.0).add_straight(30)
        trk.segments[4].props.append(pf.RoadProp(offset_x=1.25, texture=tree_t, scale=1.0))
        rr = pf.PseudoRoadRenderer(draw_distance=25, fog=pf.Fog25D(enabled=False))
        surf_road = pygame.Surface((320, 180))
        st_close = rr.render(surf_road, trk, camera_z=200.0)
        self.assertGreaterEqual(st_close["props_drawn"], 1)

    def test_08_deferred_minor_improvements(self) -> None:
        import pyforge25d as pf
        from pyforge25d.core import native_bridge

        # Minor 1: demo_25d_showcase.py must NOT dual-bind K_e to toggle doors and must reuse iso click textures
        demo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_25d_showcase.py")
        with open(demo_path, "r", encoding="utf-8") as fh:
            demo_src = fh.read()
        self.assertNotIn("(pygame.K_SPACE, pygame.K_e)", demo_src)
        self.assertNotIn("top_texture=pf.ProceduralTextures.wood(32)", demo_src)

        # Minor 2: StackRenderer ground grid must adapt spacing by powers of 2 at low zoom (no blank right half)
        s_grid = pygame.Surface((960, 540))
        s_cam = pf.StackCamera(x=0.0, y=0.0, zoom=0.25, rotation=0.0, tilt=0.6)
        s_rend = pf.StackRenderer(ground_color=(10, 10, 10), grid_enabled=True, grid_spacing=32.0, grid_color=(220, 220, 220))
        s_rend.render(s_grid, s_cam, [])
        arr_grid = pygame.surfarray.array3d(s_grid)  # (W, H, 3)
        right_quad = arr_grid[700:950, 340:530, 0]
        self.assertTrue(np.any(right_quad > 150), "Ground grid truncated before covering right/bottom viewport at zoom=0.25")

        # Minor 3a: Raycaster billboard sorting must use perpendicular depth trans_y, not Euclidean distance
        # Camera at (1, 1), angle=0, fov=110 (plane_len=1.428):
        # Sprite A (RED): dx=2.0, dy=2.2 -> trans_y=2.00 (CLOSER!), dist^2=8.84 (FARTHER Euclidean!)
        # Sprite B (BLUE): dx=2.25, dy=1.6 -> trans_y=2.25 (FARTHER!), dist^2=7.62 (CLOSER Euclidean!)
        rmap = pf.GridMap(
            [[1 if (r in (0, 7) or c in (0, 7)) else 0 for c in range(8)] for r in range(8)],
            default_floor_id=1,
            default_ceiling_id=1,
        )
        t_wall = pf.Texture25D.solid(16, 16, (30, 30, 30))
        t_red = pf.Texture25D.solid(16, 16, (230, 20, 20, 255))
        t_blue = pf.Texture25D.solid(16, 16, (20, 20, 230, 255))
        sp_a = pf.BillboardSprite(3.0, 3.2, t_red, scale_w=1.8, scale_h=1.2, emissive=1.0)
        sp_b = pf.BillboardSprite(3.25, 2.6, t_blue, scale_w=1.8, scale_h=1.2, emissive=1.0)
        cam_sp = pf.RayCamera(x=1.0, y=1.0, angle=0.0, fov=110.0)
        r_sp = pf.RaycasterRenderer({1: t_wall}, render_scale=1.0, fog=pf.Fog25D(enabled=False), use_native=False)
        s_sp = pygame.Surface((320, 180))
        r_sp.render(s_sp, cam_sp, rmap, sprites=[sp_a, sp_b])
        overlap_px = s_sp.get_at((260, 90))
        self.assertGreater(overlap_px.r, overlap_px.b + 100, f"Closer trans_y RED billboard occluded by farther BLUE: {overlap_px}")

        # Minor 3b: Wide-FOV (140 deg) rays must not terminate early before reaching walls within max_dist!
        wide_raw = [[0] * 26 for _ in range(82)]
        for r in range(82):
            wide_raw[r][0] = 1
            wide_raw[r][24] = 1
            wide_raw[r][25] = 1
        for c in range(26):
            wide_raw[0][c] = 1
            wide_raw[80][c] = 1
            wide_raw[81][c] = 1
        wide_map = pf.GridMap(wide_raw, default_floor_id=1, default_ceiling_id=1)
        cam_wide = pf.RayCamera(x=2.5, y=10.5, angle=0.0, fov=140.0)
        fog_wide = pf.Fog25D(enabled=True, near=1.0, far=22.0)  # max_dist = 26.0; wall at x=24 is t=21.5 (<26) but ~81 DDA steps!
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            r_wide = pf.RaycasterRenderer({1: t_wall}, render_scale=0.5, fog=fog_wide, use_native=use_nat)
            s_wide = pygame.Surface((240, 120))
            r_wide.render(s_wide, cam_wide, wide_map)
            self.assertLess(float(r_wide._z_buffer[-1]), 25.0, f"Wide-FOV 140 deg edge ray truncated early (native={use_nat}, z={r_wide._z_buffer[-1]})")

        # Minor 4: IsoMap.set_column must clear upper tiles when shrinking, and IsoRenderer caches shadow/entity surfaces
        imap = pf.IsoMap()
        imap.set_column(2, 2, height=4)
        imap.set_column(2, 2, height=1)
        self.assertFalse(imap.has_tile(2, 2, 1))
        self.assertFalse(imap.has_tile(2, 2, 3))
        self.assertEqual(imap.get_highest_tile(2, 2).z, 0)
        imap.set_column(2, 2, height=0)
        self.assertIsNone(imap.get_highest_tile(2, 2))

        imap.set_column(1, 1, height=1)
        iso_cam = pf.IsoCamera(x=1.0, y=1.0, zoom=1.0)
        iso_rend = pf.IsoRenderer()
        iso_ent = pf.IsoEntity(1.5, 1.5, 1.0, pf.ProceduralTextures.orb_sprite(32), cast_shadow=True)
        iso_s = pygame.Surface((320, 200))
        iso_rend.render(iso_s, iso_cam, imap, entities=[iso_ent])
        self.assertTrue(hasattr(iso_rend, "_shadow_cache") and len(iso_rend._shadow_cache) >= 1)
        self.assertTrue(hasattr(iso_rend, "_entity_cache") and len(iso_rend._entity_cache) >= 1)

        # Minor 5: PixelBuffer drops unused _surface and Texture25D validates explicit alpha shape
        pb = pf.PixelBuffer(32, 32)
        self.assertFalse(hasattr(pb, "_surface"))
        pb.resize(64, 48)
        self.assertFalse(hasattr(pb, "_surface"))
        with self.assertRaises(ValueError):
            pf.Texture25D(np.zeros((16, 16, 3), dtype=np.uint8), alpha=np.zeros((8, 8), dtype=np.uint8))

        # Minor 6: build_native_25d(force=True) works even when DLL is already loaded, and negative texture keys don't crash
        if pf.HAS_NATIVE_25D:
            rebuilt = pf.build_native_25d(force=True)
            self.assertTrue(rebuilt, f"build_native_25d(force=True) failed: {native_bridge.NATIVE_BUILD_ERROR}")
            self.assertIsNone(native_bridge.NATIVE_BUILD_ERROR)
            r_neg = pf.RaycasterRenderer({-5: t_wall, 1: t_wall}, render_scale=0.5, use_native=True)
            s_neg = pygame.Surface((160, 100))
            st_neg = r_neg.render(s_neg, pf.RayCamera(1.5, 1.5, 0.0), rmap)
            self.assertTrue(st_neg["native"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
