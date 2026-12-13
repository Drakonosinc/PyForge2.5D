from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import os
import random
import re
import subprocess
import sys
import time
import unittest
import warnings

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame


def _require_native() -> bool:
    return os.environ.get("PYFORGE25D_REQUIRE_NATIVE", "").strip().lower() in ("1", "true", "yes")


class TestRegressionsAndFuzz(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()
        pygame.display.set_mode((640, 360))

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def test_01_gridmap_plane_grid_validation_and_c99_safety(self) -> None:
        import pyforge25d as pf

        raw = [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
        with self.assertRaises(ValueError):
            pf.GridMap([1, 2, 3])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pf.GridMap(raw, floor_grid=[[1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            pf.GridMap(raw, ceiling_grid=[[1, 1, 1]])

        gm = pf.GridMap(raw, default_floor_id=1, default_ceiling_id=1)
        gm.floor_grid = np.ones((2, 2), dtype=np.int32)  # invalid post-init mutation
        tex = {1: pf.ProceduralTextures.brick(16)}
        surf = pygame.Surface((160, 100))
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            rend = pf.RaycasterRenderer(tex, use_native=use_nat)
            with self.assertRaises(ValueError):
                rend.render(surf, pf.RayCamera(1.5, 1.5), gm)

    def test_02_door_closing_with_player_inside_never_traps(self) -> None:
        import pyforge25d as pf

        raw = [
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]
        gmap = pf.GridMap(raw)
        gmap.add_door(3, 2, texture_id=2, open_amount=0.0)

        # Player inside closed door cell (3, 2) must be able to escape BOTH forward and backward
        for direction, target_check in ((1.0, lambda x: x > 4.25), (-1.0, lambda x: x < 2.75)):
            cam = pf.RayCamera(x=3.5, y=2.5, angle=0.0)
            ctrl = pf.FirstPerson25DController(cam, move_speed=4.0, collision_radius=0.22)
            for _ in range(15):
                ctrl.move(gmap, dt=0.05, forward=direction)
            self.assertTrue(target_check(cam.x), f"Player trapped inside door moving dir={direction}: x={cam.x}")
            # Once fully outside, cannot walk back through the closed door!
            for _ in range(15):
                ctrl.move(gmap, dt=0.05, forward=-direction)
            if direction > 0:
                self.assertGreaterEqual(cam.x, 4.21)
            else:
                self.assertLessEqual(cam.x, 2.79)

        # update_doors with blocked_positions holds doorway >= 0.75 while occupied
        gmap.doors[(3, 2)].open_amount = 1.0
        gmap.doors[(3, 2)].opening = False
        gmap.update_doors(1.0, blocked_positions=[(3.5, 2.5, 0.22)])
        self.assertGreaterEqual(gmap.doors[(3, 2)].open_amount, 0.75)

    def test_03_content_versioned_texture_caches_no_id_aliasing(self) -> None:
        import pyforge25d as pf

        tex = pf.Texture25D.solid(16, 16, (220, 20, 20))
        s1 = tex.to_surface()
        self.assertEqual(s1.get_at((8, 8))[:3], (220, 20, 20))
        tex.rgb[:, :] = (20, 220, 40)
        s2 = tex.to_surface()
        self.assertEqual(s2.get_at((8, 8))[:3], (20, 220, 40))

        # C99 & NumPy raycaster must reflect in-place texture edits immediately
        rmap = pf.GridMap([[1, 1, 1], [1, 0, 1], [1, 1, 1]], default_floor_id=1, default_ceiling_id=1)
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            t_mut = pf.Texture25D.solid(16, 16, (220, 20, 20))
            rend = pf.RaycasterRenderer({1: t_mut}, render_scale=0.5, fog=pf.Fog25D(enabled=False), use_native=use_nat)
            sf = pygame.Surface((160, 100))
            rend.render(sf, pf.RayCamera(1.5, 1.5, 0.0), rmap)
            px_before = sf.get_at((80, 50))[:3]
            self.assertGreater(px_before[0], px_before[1] + 100)

            t_mut.rgb[:, :] = (20, 20, 220)
            rend.render(sf, pf.RayCamera(1.5, 1.5, 0.0), rmap)
            px_after = sf.get_at((80, 50))[:3]
            self.assertGreater(px_after[2], px_after[0] + 100)

        # Transient Texture25D objects allocated & freed in IsoRenderer must never suffer id() collision
        irend = pf.IsoRenderer(ambient=pf.AmbientLight25D(1.0))
        icam = pf.IsoCamera(0.5, 0.5, zoom=1.0)
        sf_iso = pygame.Surface((160, 120))
        for k in range(40):
            col = (40 + (k * 5) % 200, 200 - (k * 3) % 150, 30 + (k * 7) % 180)
            t_tmp = pf.Texture25D.solid(16, 16, col)
            im = pf.IsoMap()
            im.set_tile(0, 0, 0, pf.IsoTile(0, 0, 0, top_texture=t_tmp, side_left_texture=t_tmp, side_right_texture=t_tmp))
            irend.render(sf_iso, icam, im)
            top_sx, top_sy = icam.grid_to_screen(0.5, 0.5, z=1.0, screen_size=(160, 120))
            top_px = sf_iso.get_at((int(round(top_sx)), int(round(top_sy))))[:3]
            self.assertEqual(top_px, col)

    def test_04_isometric_pointlight_brightens_at_default_ambient(self) -> None:
        import pyforge25d as pf

        imap = pf.IsoMap()
        tex = pf.Texture25D.solid(32, 32, (110, 90, 70))
        for gx in range(5):
            for gy in range(5):
                imap.set_column(gx, gy, height=1, top_texture=tex, side_texture=tex)
        cam = pf.IsoCamera(2.5, 2.5, zoom=1.0)
        irend = pf.IsoRenderer()  # default ambient = 1.0
        sf_base = pygame.Surface((240, 160))
        sf_lit = pygame.Surface((240, 160))
        irend.render(sf_base, cam, imap, lights=[])
        irend.render(sf_lit, cam, imap, lights=[pf.PointLight25D(2.5, 2.5, z=0.5, radius=5.0, intensity=1.5)])
        mean_base = float(pygame.surfarray.array3d(sf_base).mean())
        mean_lit = float(pygame.surfarray.array3d(sf_lit).mean())
        self.assertGreater(mean_lit, mean_base + 10.0)

    def test_05_texture_from_surface_colorkey_32bit(self) -> None:
        import pyforge25d as pf

        s32 = pygame.Surface((16, 16), depth=32)
        s32.fill((255, 0, 255))
        pygame.draw.rect(s32, (10, 200, 30), (4, 4, 8, 8))
        s32.set_colorkey((255, 0, 255))
        tex = pf.Texture25D.from_surface(s32)
        self.assertTrue(tex.has_cutout)
        self.assertIsNotNone(tex.alpha)
        assert tex.alpha is not None
        self.assertEqual(int(tex.alpha[0, 0]), 0)
        self.assertEqual(int(tex.alpha[8, 8]), 255)

        s_srcalpha = pygame.Surface((16, 16), pygame.SRCALPHA)
        s_srcalpha.fill((255, 0, 255, 255))
        pygame.draw.rect(s_srcalpha, (10, 200, 30, 255), (4, 4, 8, 8))
        s_srcalpha.set_colorkey((255, 0, 255))
        tex2 = pf.Texture25D.from_surface(s_srcalpha)
        self.assertTrue(tex2.has_cutout)
        assert tex2.alpha is not None
        self.assertEqual(int(tex2.alpha[0, 0]), 0)
        self.assertEqual(int(tex2.alpha[8, 8]), 255)

    def test_06_19_native_bridge_msvc_tag_lock_and_fallback(self) -> None:
        from pyforge25d.core import native_bridge

        cmds = native_bridge._build_compile_commands("cl.exe", "src.c", "out.dll")
        self.assertEqual(len(cmds), 1)
        self.assertIn("/LD", cmds[0])
        self.assertIn("/Fe:out.dll", cmds[0])

        tag = native_bridge._abi_tag()
        self.assertIn(sys.platform, tag)
        self.assertIn("bit_", tag)
        self.assertEqual(len(tag.split("_")[-1]), 12)
        self.assertIn(tag, native_bridge._get_cache_lib_path())

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: native_bridge.build_native_25d(force=False), range(4)))
        self.assertTrue(all(r == results[0] for r in results))

        env = os.environ.copy()
        env["PYFORGE25D_NO_NATIVE"] = "1"
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import pyforge25d as pf; assert not pf.HAS_NATIVE_25D; print('OK_FALLBACK')",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("OK_FALLBACK", res.stdout)

    def test_07_quickstart_demo_smoke_and_in_door_wall_parity(self) -> None:
        import pyforge25d as pf
        from pyforge25d._demo import main as demo_main

        if _require_native():
            self.assertTrue(pf.HAS_NATIVE_25D, f"Native extension required but missing: {pf.core.NATIVE_BUILD_ERROR}")

        # 1. README quickstart runs unmodified
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root_dir, "README.md"), "r", encoding="utf-8") as fh:
            readme = fh.read()
        m = re.search(r"## ⚡ Quickstart\s+```python\n(.*?)```", readme, re.DOTALL)
        self.assertIsNotNone(m, "Quickstart code block not found in README.md")
        assert m is not None
        exec_ns: dict[str, object] = {}
        exec(m.group(1), exec_ns)
        screen = exec_ns["screen"]
        assert isinstance(screen, pygame.Surface)
        self.assertGreater(float(pygame.surfarray.array3d(screen).std()), 1.0)
        # Restore test suite display size
        pygame.display.set_mode((640, 360))

        # 2. Demo showcase headless smoke test across all 4 engines + Mode-7
        demo_main(max_frames=12, headless=True)

        # 3. Camera inside door cell & inside solid wall: NumPy vs C99 parity
        if pf.HAS_NATIVE_25D:
            raw = [
                [1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 1, 1, 1],
            ]
            gmap = pf.GridMap(raw, default_floor_id=3, default_ceiling_id=4)
            gmap.add_door(2, 1, texture_id=2, open_amount=0.3)
            tex = {
                1: pf.ProceduralTextures.brick(32),
                2: pf.ProceduralTextures.door_metal(32),
                3: pf.ProceduralTextures.tile_floor(32),
                4: pf.ProceduralTextures.stone(32),
            }
            for cam in (pf.RayCamera(2.2, 1.5, 0.2), pf.RayCamera(0.5, 0.5, 0.4)):
                s_np = pygame.Surface((240, 140))
                s_c = pygame.Surface((240, 140))
                pf.RaycasterRenderer(tex, render_scale=0.5, use_native=False).render(s_np, cam, gmap)
                pf.RaycasterRenderer(tex, render_scale=0.5, use_native=True).render(s_c, cam, gmap)
                diff = float(
                    np.abs(
                        pygame.surfarray.array3d(s_np).astype(np.float32)
                        - pygame.surfarray.array3d(s_c).astype(np.float32)
                    ).mean()
                )
                self.assertLessEqual(diff, 6.0)

    def test_08_c99_vs_numpy_sprite_parity_and_speed(self) -> None:
        import pyforge25d as pf

        if not pf.HAS_NATIVE_25D:
            self.skipTest("C99 native library not built")

        raw = [[1 if (r in (0, 9) or c in (0, 9)) else 0 for c in range(10)] for r in range(10)]
        gmap = pf.GridMap(raw, default_floor_id=2, default_ceiling_id=3)
        gmap.add_door(4, 4, texture_id=4, open_amount=0.25)
        tex = {
            1: pf.ProceduralTextures.brick(32),
            2: pf.ProceduralTextures.tile_floor(32),
            3: pf.ProceduralTextures.stone(32),
            4: pf.ProceduralTextures.door_metal(32),
        }
        dirs = [
            pf.Texture25D.solid(16, 16, (255, 60, 60, 255)),
            pf.Texture25D.solid(16, 16, (60, 255, 60, 255)),
            pf.Texture25D.solid(16, 16, (60, 60, 255, 255)),
            pf.Texture25D.solid(16, 16, (255, 255, 60, 255)),
        ]
        sprites = [
            pf.BillboardSprite(3.2, 2.2, pf.ProceduralTextures.pillar_sprite(32), scale_w=0.65, scale_h=0.9),
            pf.BillboardSprite(2.6, 2.9, pf.ProceduralTextures.orb_sprite(32), z=0.2, scale_w=0.5, scale_h=0.5, emissive=0.9),
            pf.BillboardSprite(5.5, 3.0, pf.Texture25D.solid(16, 16, (200, 120, 40)), scale_w=0.6, scale_h=0.6),
            pf.BillboardSprite(4.2, 2.8, dirs[0], directional_textures=dirs, facing_angle=0.5),
            pf.BillboardSprite(1.75, 1.5, pf.ProceduralTextures.orb_sprite(32), scale_w=0.5, scale_h=0.5),  # near-fade
        ]
        lights = [pf.PointLight25D(2.8, 2.5, z=0.6, radius=5.0, intensity=1.3)]
        cam = pf.RayCamera(1.5, 1.5, 0.45, pitch=0.04, z_height=0.52)

        s_np = pygame.Surface((320, 180))
        s_c = pygame.Surface((320, 180))
        st_np = pf.RaycasterRenderer(tex, render_scale=0.5, use_native=False).render(s_np, cam, gmap, sprites, lights)
        st_c = pf.RaycasterRenderer(tex, render_scale=0.5, use_native=True).render(s_c, cam, gmap, sprites, lights)
        self.assertEqual(st_np["sprites_drawn"], st_c["sprites_drawn"])
        diff = float(
            np.abs(
                pygame.surfarray.array3d(s_np).astype(np.float32)
                - pygame.surfarray.array3d(s_c).astype(np.float32)
            ).mean()
        )
        self.assertLessEqual(diff, 6.0, f"Sprite C99 vs NumPy mean diff too high: {diff:.2f}")

        # 100 sprites at 960x540 C99 speed check
        orb = pf.ProceduralTextures.orb_sprite(64)
        many = [pf.BillboardSprite(1.6 + (i % 8) * 0.9, 1.6 + (i // 8) * 0.45, orb, scale_w=0.4, scale_h=0.4) for i in range(100)]
        r960 = pf.RaycasterRenderer(tex, render_scale=1.0, use_native=True)
        sf960 = pygame.Surface((960, 540))
        r960.render(sf960, cam, gmap, many, lights)
        t0 = time.perf_counter()
        for _ in range(10):
            r960.render(sf960, cam, gmap, many, lights)
        ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        self.assertLess(ms, 20.0, f"100-sprite C99 render unexpectedly slow: {ms:.2f} ms")

    def test_09_camera_screen_size_auto_and_surface(self) -> None:
        import pyforge25d as pf

        imap = pf.IsoMap()
        imap.set_column(3, 3, height=2)
        icam = pf.IsoCamera(3.0, 3.0, zoom=1.0)
        scam = pf.StackCamera(x=5.0, y=-3.0, zoom=2.0, rotation=0.4, tilt=0.6)

        big_surf = pygame.Surface((960, 540))
        pygame.display.set_mode((960, 540))
        try:
            px, py = icam.grid_to_screen(3.5, 3.5, z=2.0)  # auto-uses (960, 540)
            self.assertEqual(icam.pick_tile(px, py, imap), imap.get_tile(3, 3, 1))
            self.assertEqual(icam.pick_tile(px, py, imap, screen_size=big_surf), imap.get_tile(3, 3, 1))

            sx, sy = scam.world_to_screen(12.0, 8.0)
            wx, wy = scam.screen_to_world(sx, sy, screen_size=big_surf)
            self.assertAlmostEqual(wx, 12.0, places=3)
            self.assertAlmostEqual(wy, 8.0, places=3)
        finally:
            pygame.display.set_mode((640, 360))

    def test_10_non_finite_camera_and_inputs_raise_value_error(self) -> None:
        import pyforge25d as pf

        sf = pygame.Surface((160, 100))
        gmap = pf.GridMap([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        tex = {1: pf.ProceduralTextures.brick(16)}

        for bad in (float("nan"), float("inf"), float("-inf")):
            for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
                with self.assertRaises(ValueError):
                    pf.RaycasterRenderer(tex, use_native=use_nat).render(sf, pf.RayCamera(x=bad, y=1.5), gmap)
                with self.assertRaises(ValueError):
                    pf.Mode7Renderer(tex[1], use_native=use_nat).render(sf, pf.Mode7Camera(x=bad, y=0.0))

            with self.assertRaises(ValueError):
                pf.IsoRenderer().render(sf, pf.IsoCamera(x=bad, y=0.0), pf.IsoMap())
            with self.assertRaises(ValueError):
                pf.StackRenderer().render(sf, pf.StackCamera(x=bad, y=0.0), [])
            with self.assertRaises(ValueError):
                pf.PseudoRoadRenderer().render(sf, pf.RoadTrack().add_straight(10), camera_z=bad)
            with self.assertRaises(ValueError):
                pf.FirstPerson25DController(pf.RayCamera(1.5, 1.5)).move(gmap, dt=bad, forward=1.0)
            with self.assertRaises(ValueError):
                gmap.raycast_2d(1.5, 1.5, bad, 0.0)

    def test_11_swept_and_true_circle_collision(self) -> None:
        import pyforge25d as pf

        # 1-cell dividing wall at x=3
        raw = [
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]
        gmap = pf.GridMap(raw)
        cam = pf.RayCamera(x=2.4, y=1.5, angle=0.0)
        ctrl = pf.FirstPerson25DController(cam, move_speed=25.0, collision_radius=0.22)
        ctrl.move(gmap, dt=0.1, forward=1.0)  # 2.5 cells in one frame!
        self.assertLess(cam.x, 3.0, "Player tunneled through 1-cell thick wall!")
        self.assertLessEqual(cam.x, 2.785)

        # True circular corner clearance: (3, 1) corner is at (3.0, 2.0) when moving near row 2->3
        # Check point at distance sqrt(0.18^2 + 0.18^2)=0.254 > 0.22 from wall corner (3.0, 3.0)
        self.assertTrue(ctrl._can_occupy(gmap, 3.0 - 0.18, 3.0 + 0.18))
        # Check point at distance sqrt(0.14^2 + 0.14^2)=0.198 < 0.22 from wall corner (3.0, 3.0)
        self.assertFalse(ctrl._can_occupy(gmap, 3.0 - 0.14, 3.0 + 0.14))

    def test_12_size_aware_culling_stacking_and_isometric(self) -> None:
        import pyforge25d as pf

        # 600px wide stack placed so center is at sx=-270 (30px visible on left edge)
        sl = pygame.Surface((300, 300), pygame.SRCALPHA)
        sl.fill((240, 40, 40, 255))
        big_stack = pf.VoxelSliceStack([sl, sl])
        scam = pf.StackCamera(x=0.0, y=0.0, zoom=2.0, rotation=0.0, tilt=0.65)  # combined width = 600px
        # screen_size=(320, 180): sx = 160 + x*2. Want sx = -270 => x = -215
        obj = pf.StackedObject(big_stack, x=-215.0, y=0.0, cast_shadow=False)
        sf = pygame.Surface((320, 180))
        st = pf.StackRenderer(ground_color=(10, 10, 10), grid_enabled=False).render(sf, scam, [obj])
        self.assertEqual(st["objects_drawn"], 1)
        self.assertGreater(sf.get_at((10, 90)).r, 200)

        # Large IsoEntity near edge is not culled
        imap = pf.IsoMap()
        icam = pf.IsoCamera(0.0, 0.0, zoom=1.0)
        # Put entity at gx=3.2, gy=-3.2 -> sx = 160 + 6.4*32 = 364.8 (beyond sw=320, but scale=6.0 -> dw~276px!)
        ent = pf.IsoEntity(3.2, -3.2, 0.0, pf.Texture25D.solid(32, 32, (240, 50, 50, 255)), scale=6.0, cast_shadow=False)
        st_iso = pf.IsoRenderer(bg_color=(10, 10, 10)).render(sf, icam, imap, entities=[ent])
        self.assertEqual(st_iso["entities_drawn"], 1)

    def test_13_isometric_zero_seams_across_fractional_zooms(self) -> None:
        import pyforge25d as pf

        imap = pf.IsoMap()
        for gx in range(8):
            for gy in range(8):
                imap.set_column(gx, gy, height=3)
        irend = pf.IsoRenderer(bg_color=(255, 0, 255), ambient=pf.AmbientLight25D(1.0))
        for zoom in (0.5, 0.6, 0.73, 0.85, 1.0, 1.1, 1.33):
            ic = pf.IsoCamera(4.0, 4.0, zoom=zoom)
            sf = pygame.Surface((640, 360))
            irend.render(sf, ic, imap)
            arr = pygame.surfarray.array3d(sf)
            is_bg = (arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)
            holes = 0
            for x in range(1, 639):
                non_bg = np.flatnonzero(~is_bg[x])
                if non_bg.size >= 2:
                    holes += int(np.sum(is_bg[x, int(non_bg[0]) : int(non_bg[-1]) + 1]))
            self.assertEqual(holes, 0, f"Found {holes} enclosed seam pixels at zoom={zoom}")

    def test_14_add_door_bounds_and_wall_warning(self) -> None:
        import pyforge25d as pf

        gmap = pf.GridMap([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        with self.assertRaises(ValueError):
            gmap.add_door(-1, 1, texture_id=2)
        with self.assertRaises(ValueError):
            gmap.add_door(3, 1, texture_id=2)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            gmap.add_door(1, 0, texture_id=2)  # overwrites solid wall 1
        self.assertTrue(any(issubclass(w.category, UserWarning) for w in rec))
        self.assertEqual(gmap.get_cell(1, 0), 0)

    def test_15_roadtrack_close_eliminates_elevation_jump(self) -> None:
        import pyforge25d as pf

        track = pf.RoadTrack().add_straight(20).add_hill(40, height=35.0)
        self.assertFalse(track.is_closed)
        track.close(30)
        self.assertTrue(track.is_closed)
        self.assertLess(abs(track.segments[-1].elevation - track.segments[0].elevation), 1e-3)

    def test_16_smooth_near_camera_fade(self) -> None:
        import pyforge25d as pf

        rmap = pf.GridMap([[1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]])
        tex = {1: pf.Texture25D.solid(16, 16, (20, 20, 20))}
        sp_tex = pf.Texture25D.solid(16, 16, (240, 240, 240))
        cam = pf.RayCamera(1.5, 1.5, 0.0)
        sf_near = pygame.Surface((160, 100))
        sf_far = pygame.Surface((160, 100))
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            rend = pf.RaycasterRenderer(tex, render_scale=1.0, fog=pf.Fog25D(enabled=False), use_native=use_nat)
            rend.render(sf_near, cam, rmap, sprites=[pf.BillboardSprite(1.64, 1.5, sp_tex, emissive=1.0)])
            rend.render(sf_far, cam, rmap, sprites=[pf.BillboardSprite(2.0, 1.5, sp_tex, emissive=1.0)])
            c_near = sf_near.get_at((80, 50)).r
            c_far = sf_far.get_at((80, 50)).r
            self.assertGreater(c_near, 30)
            self.assertLess(c_near, c_far)

        # OutRun very close prop does not crash and blends smoothly
        trk = pf.RoadTrack(segment_length=200.0).add_straight(20)
        trk.segments[1].props.append(pf.RoadProp(0.0, pf.Texture25D.solid(32, 32, (40, 220, 40)), scale=2.5))
        rr = pf.PseudoRoadRenderer(draw_distance=15, fog=pf.Fog25D(enabled=False))
        sf_r = pygame.Surface((320, 180))
        st_r = rr.render(sf_r, trk, camera_z=10.0)
        self.assertGreaterEqual(st_r["props_drawn"], 1)

    def test_17_z_lights_road_width_warnings_and_no_camera_mutation(self) -> None:
        import pyforge25d as pf

        # PointLight25D.z affects Raycaster (C99 & NumPy) and IsoRenderer
        rmap = pf.GridMap([[1, 1, 1], [1, 0, 1], [1, 1, 1]], default_floor_id=1, default_ceiling_id=1)
        tex = {1: pf.Texture25D.solid(16, 16, (180, 180, 180))}
        cam = pf.RayCamera(1.5, 1.5, 0.0, pitch=1.2, z_height=0.05)  # out of range to verify NO mutation!
        for use_nat in ([False, True] if pf.HAS_NATIVE_25D else [False]):
            rend = pf.RaycasterRenderer(tex, render_scale=0.5, fog=pf.Fog25D(enabled=False), ambient=pf.AmbientLight25D(0.1), use_native=use_nat)
            sf_low = pygame.Surface((160, 100))
            sf_high = pygame.Surface((160, 100))
            rend.render(sf_low, cam, rmap, lights=[pf.PointLight25D(1.5, 1.5, z=0.5, radius=1.6, intensity=1.5)])
            rend.render(sf_high, cam, rmap, lights=[pf.PointLight25D(1.5, 1.5, z=1.9, radius=1.6, intensity=1.5)])
            self.assertAlmostEqual(cam.pitch, 1.2)
            self.assertAlmostEqual(cam.z_height, 0.05)
            self.assertGreater(float(pygame.surfarray.array3d(sf_low).mean()), float(pygame.surfarray.array3d(sf_high).mean()) + 5.0)

        # PseudoRoadRenderer(road_width=...) actually changes rendered road width
        trk = pf.RoadTrack().add_straight(20)
        sf_narrow = pygame.Surface((320, 180))
        sf_wide = pygame.Surface((320, 180))
        pf.PseudoRoadRenderer(road_width=1000.0, fog=pf.Fog25D(enabled=False)).render(sf_narrow, trk, camera_z=0.0)
        pf.PseudoRoadRenderer(road_width=3200.0, fog=pf.Fog25D(enabled=False)).render(sf_wide, trk, camera_z=0.0)
        arr_n = pygame.surfarray.array3d(sf_narrow)[:, 165, :]
        arr_w = pygame.surfarray.array3d(sf_wide)[:, 165, :]
        # Asphalt road pixels have R < 100, G < 100, B < 100 (grass has G > 110)
        road_px_n = int(np.sum(arr_n[:, 1] < 100))
        road_px_w = int(np.sum(arr_w[:, 1] < 100))
        self.assertGreater(road_px_w, road_px_n + 40)

        # >16 lights warning + nearest-16 selection; missing texture warning emitted once
        many_lights = [pf.PointLight25D(50.0 + i, 50.0, radius=3.0, intensity=1.0) for i in range(18)]
        many_lights.append(pf.PointLight25D(1.5, 1.5, radius=3.0, intensity=1.5))  # nearest!
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            rend_w = pf.RaycasterRenderer({}, use_native=False)
            rend_w.render(pygame.Surface((120, 80)), pf.RayCamera(1.5, 1.5), rmap, lights=many_lights)
            rend_w.render(pygame.Surface((120, 80)), pf.RayCamera(1.5, 1.5), rmap, lights=many_lights)
        light_warns = [w for w in rec if "16 closest" in str(w.message)]
        tex_warns = [w for w in rec if "texture ID 1" in str(w.message)]
        self.assertEqual(len(light_warns), 1)
        self.assertEqual(len(tex_warns), 1)

    def test_18_isomap_performance_and_pick_tile_equivalence(self) -> None:
        import pyforge25d as pf

        t0 = time.perf_counter()
        imap15 = pf.IsoMap()
        g = pf.ProceduralTextures.grass(16)
        s = pf.ProceduralTextures.stone(16)
        for gx in range(125):
            for gy in range(120):
                imap15.set_column(gx, gy, height=1, top_texture=g, side_texture=s)
        build_s = time.perf_counter() - t0
        self.assertLess(build_s, 0.5, f"15k IsoMap build too slow: {build_s:.3f}s")

        icam15 = pf.IsoCamera(60.0, 60.0, zoom=1.0)
        t0 = time.perf_counter()
        for _ in range(50):
            icam15.pick_tile(480, 270, imap15, (960, 540))
        pick_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        self.assertLess(pick_ms, 2.0, f"15k pick_tile too slow: {pick_ms:.3f}ms")

        # Equivalence against brute-force front-to-back check on uneven map + bridge overhangs
        rng = random.Random(12345)
        imap = pf.IsoMap()
        for gx in range(12):
            for gy in range(12):
                imap.set_column(gx, gy, height=rng.randint(1, 4))
        for bx in range(3, 9):
            imap.set_tile(bx, 6, 4, pf.IsoTile(bx, 6, 4))  # overhang bridge!

        def _brute_pick(cam: pf.IsoCamera, sx: float, sy: float, screen_size: tuple[int, int]) -> pf.IsoTile | None:
            zoom = max(0.1, float(cam.zoom))
            tw, th, eh = cam.tile_w * zoom, cam.tile_h * zoom, cam.elevation_px * zoom
            half_tw, half_th = tw * 0.5, th * 0.5
            for tile in sorted(imap.iter_tiles(), key=lambda t: (t.gx + t.gy, t.z), reverse=True):
                rx, ry = cam.screen_to_grid(sx, sy, z=float(tile.z + 1), screen_size=screen_size)
                if tile.gx <= rx < tile.gx + 1.0 and tile.gy <= ry < tile.gy + 1.0:
                    return tile
                top_x, top_y = cam.grid_to_screen(tile.gx, tile.gy, z=float(tile.z + 1), screen_size=screen_size)
                dx_px = sx - top_x
                if -half_tw <= dx_px <= half_tw:
                    if dx_px <= 0.0:
                        edge_top = top_y + half_th + ((dx_px + half_tw) / max(1e-5, half_tw)) * half_th
                    else:
                        edge_top = top_y + th - (dx_px / max(1e-5, half_tw)) * half_th
                    if edge_top <= sy <= edge_top + eh:
                        return tile
            return None

        for zoom in (0.7, 1.0, 1.4):
            cam = pf.IsoCamera(6.0, 6.0, zoom=zoom)
            for _ in range(100):
                sx = rng.uniform(0, 640)
                sy = rng.uniform(0, 360)
                got = cam.pick_tile(sx, sy, imap, (640, 360))
                exp = _brute_pick(cam, sx, sy, (640, 360))
                self.assertEqual(got, exp, f"Mismatch at zoom={zoom}, ({sx:.2f}, {sy:.2f})")

    def test_19_20_py_typed_and_public_api_signatures(self) -> None:
        import pyforge25d as pf

        pkg_dir = os.path.dirname(pf.__file__)
        self.assertTrue(os.path.exists(os.path.join(pkg_dir, "py.typed")))

        # Signature freeze assertions for core entrypoints
        self.assertEqual(
            list(inspect.signature(pf.RaycasterRenderer.render).parameters.keys()),
            ["self", "screen", "camera", "grid_map", "sprites", "lights"],
        )
        self.assertEqual(
            list(inspect.signature(pf.IsoRenderer.render).parameters.keys()),
            ["self", "screen", "camera", "iso_map", "entities", "lights", "highlight_tile"],
        )
        self.assertEqual(
            list(inspect.signature(pf.Mode7Renderer.render).parameters.keys()),
            ["self", "screen", "camera", "sprites"],
        )
        self.assertEqual(
            list(inspect.signature(pf.PseudoRoadRenderer.render).parameters.keys()),
            ["self", "screen", "track", "camera_z", "player_x", "camera_y_offset"],
        )
        self.assertEqual(
            list(inspect.signature(pf.StackRenderer.render).parameters.keys()),
            ["self", "screen", "camera", "objects"],
        )

    def test_21_c99_vs_numpy_differential_fuzzing(self) -> None:
        import pyforge25d as pf

        if not pf.HAS_NATIVE_25D:
            self.skipTest("C99 native library not built")

        rng = random.Random(20261213)
        raw = [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 2, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 2, 0, 0, 2, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        fgrid = [[3 if (r + c) % 2 == 0 else 4 for c in range(8)] for r in range(6)]
        cgrid = [[4 if (r * c) % 3 == 0 else 3 for c in range(8)] for r in range(6)]
        gmap = pf.GridMap(raw, default_floor_id=3, default_ceiling_id=4, floor_grid=fgrid, ceiling_grid=cgrid)
        gmap.add_door(4, 2, texture_id=5, open_amount=0.4)
        tex = {
            1: pf.ProceduralTextures.brick(32),
            2: pf.ProceduralTextures.wood(32),
            3: pf.ProceduralTextures.tile_floor(32),
            4: pf.ProceduralTextures.stone(32),
            5: pf.ProceduralTextures.door_metal(32),
        }
        sp_texs = [pf.ProceduralTextures.pillar_sprite(32), pf.ProceduralTextures.orb_sprite(32)]
        s_np = pygame.Surface((160, 100))
        s_c = pygame.Surface((160, 100))

        for case_idx in range(80):
            cam = pf.RayCamera(
                x=rng.uniform(1.1, 6.9),
                y=rng.uniform(1.1, 4.9),
                angle=rng.uniform(0.0, math.tau),
                pitch=rng.uniform(-0.45, 0.45),
                z_height=rng.uniform(0.15, 0.85),
                fov=rng.uniform(25.0, 135.0),
            )
            gmap.doors[(4, 2)].open_amount = rng.choice([0.0, 0.35, 0.8, 1.0])
            fog = pf.Fog25D(enabled=rng.choice([True, False]), near=rng.uniform(1.0, 3.0), far=rng.uniform(5.0, 14.0))
            amb = pf.AmbientLight25D(intensity=rng.uniform(0.15, 0.9))
            lights = [
                pf.PointLight25D(rng.uniform(1.0, 7.0), rng.uniform(1.0, 5.0), z=rng.uniform(0.1, 0.9), radius=rng.uniform(2.0, 6.0), intensity=rng.uniform(0.4, 1.5))
                for _ in range(rng.randint(0, 5))
            ]
            sprites = [
                pf.BillboardSprite(rng.uniform(1.2, 6.8), rng.uniform(1.2, 4.8), rng.choice(sp_texs), z=rng.uniform(0.0, 0.3), scale_w=rng.uniform(0.4, 0.9), scale_h=rng.uniform(0.4, 0.9))
                for _ in range(rng.randint(0, 5))
            ]
            fc = rng.choice([True, False])
            cc = rng.choice([True, False])
            pf.RaycasterRenderer(tex, render_scale=0.5, fog=fog, ambient=amb, floor_casting=fc, ceiling_casting=cc, use_native=False).render(s_np, cam, gmap, sprites, lights)
            pf.RaycasterRenderer(tex, render_scale=0.5, fog=fog, ambient=amb, floor_casting=fc, ceiling_casting=cc, use_native=True).render(s_c, cam, gmap, sprites, lights)
            diff = float(
                np.abs(
                    pygame.surfarray.array3d(s_np).astype(np.float32)
                    - pygame.surfarray.array3d(s_c).astype(np.float32)
                ).mean()
            )
            self.assertLessEqual(diff, 6.0, f"Fuzz Raycaster case {case_idx} diverged: {diff:.2f}")

        m7_tex = pf.ProceduralTextures.checker(64)
        for case_idx in range(40):
            m7_cam = pf.Mode7Camera(
                x=rng.uniform(-50.0, 150.0),
                y=rng.uniform(-50.0, 150.0),
                height=rng.uniform(5.0, 60.0),
                angle=rng.uniform(0.0, math.tau),
                pitch=rng.uniform(-0.3, 0.3),
                fov=rng.uniform(35.0, 120.0),
            )
            wrap = rng.choice([True, False])
            fog = pf.Fog25D(enabled=rng.choice([True, False]), near=40.0, far=280.0)
            pf.Mode7Renderer(m7_tex, render_scale=0.5, wrap=wrap, fog=fog, use_native=False).render(s_np, m7_cam)
            pf.Mode7Renderer(m7_tex, render_scale=0.5, wrap=wrap, fog=fog, use_native=True).render(s_c, m7_cam)
            diff = float(
                np.abs(
                    pygame.surfarray.array3d(s_np).astype(np.float32)
                    - pygame.surfarray.array3d(s_c).astype(np.float32)
                ).mean()
            )
            self.assertLessEqual(diff, 6.0, f"Fuzz Mode7 case {case_idx} diverged: {diff:.2f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
