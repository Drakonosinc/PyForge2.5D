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


if __name__ == "__main__":
    unittest.main(verbosity=2)
