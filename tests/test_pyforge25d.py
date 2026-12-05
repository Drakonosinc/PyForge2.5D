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
        # Dynamic point light must measurably brighten the scene!
        mean_dark = float(pygame.surfarray.array3d(surf_dark).mean())
        mean_lit = float(pygame.surfarray.array3d(surf_lit).mean())
        self.assertGreater(mean_lit, mean_dark + 10.0)

        # Minimap overlay draws cleanly onto screen
        renderer.draw_minimap(surf_lit, cam, gmap, pygame.Rect(6, 6, 84, 84), sprites=[vis_sprite])


if __name__ == "__main__":
    unittest.main(verbosity=2)
