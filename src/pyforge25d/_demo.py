"""
PyForge2.5D — Interactive 4-in-1 2.5D Engine Showcase

Switch live between all 4 engines at 60 FPS:
  [1] Raycaster Dungeon   (WASD move, Q/E turn, SPACE toggle sliding doors)
  [2] Sprite Stacking     (WASD drive car, Q/E rotate camera, R/F adjust tilt)
  [3] Mode-7 / OutRun     (W/S speed, A/D steer, M switch OutRun <-> Mode-7)
  [4] Isometric Highlands (WASD pan, mouse hover/click to raise/lower tiles!)
  [N] Toggle C99 Native vs Pure NumPy backend
  [ESC] Quit
"""

from __future__ import annotations

import math
import pygame
import pyforge25d as pf


def build_raycaster_scene():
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
    gmap.add_door(4, 2, texture_id=5, open_amount=0.0, speed=1.4)
    gmap.add_door(2, 4, texture_id=5, open_amount=0.35, speed=1.4)
    textures = {
        1: pf.ProceduralTextures.brick(64),
        2: pf.ProceduralTextures.wood(64),
        3: pf.ProceduralTextures.tile_floor(64),
        4: pf.ProceduralTextures.stone(64),
        5: pf.ProceduralTextures.door_metal(64),
    }
    cam = pf.RayCamera(x=2.2, y=2.2, angle=0.18, pitch=0.0, z_height=0.5, fov=66.0)
    ctrl = pf.FirstPerson25DController(cam, move_speed=3.8, rot_speed=2.4)
    sprites = [
        pf.BillboardSprite(3.2, 1.8, pf.ProceduralTextures.pillar_sprite(64), scale_w=0.65, scale_h=0.95),
        pf.BillboardSprite(2.5, 3.1, pf.ProceduralTextures.orb_sprite(64, (56, 224, 255)), z=0.22, scale_w=0.48, scale_h=0.48, emissive=0.95),
        pf.BillboardSprite(6.4, 2.2, pf.ProceduralTextures.orb_sprite(64, (255, 168, 56)), z=0.25, scale_w=0.52, scale_h=0.52, emissive=0.95),
        pf.BillboardSprite(7.8, 5.5, pf.ProceduralTextures.pillar_sprite(64), scale_w=0.70, scale_h=0.95),
    ]
    lights = [
        pf.PointLight25D(2.5, 3.1, radius=5.2, intensity=1.35, color=(96, 226, 255)),
        pf.PointLight25D(6.4, 2.2, radius=5.8, intensity=1.45, color=(255, 192, 96)),
    ]
    renderer = pf.RaycasterRenderer(
        textures=textures,
        render_scale=1.0 if pf.HAS_NATIVE_25D else 0.5,
        fog=pf.Fog25D(enabled=True, color=(12, 16, 28), near=2.5, far=12.0),
        ambient=pf.AmbientLight25D(intensity=0.35),
        use_native=True,
    )
    return gmap, cam, ctrl, sprites, lights, renderer


def build_stacking_scene():
    car_red = pf.StackPrimitives.make_car((236, 58, 66))
    car_blue = pf.StackPrimitives.make_car((52, 152, 242))
    tree = pf.StackPrimitives.make_tree()
    house = pf.StackPrimitives.make_house()
    crate = pf.StackPrimitives.make_crate()

    player_car = pf.StackedObject(car_red, x=0.0, y=0.0, angle=0.3, scale=1.35)
    objs = [
        player_car,
        pf.StackedObject(car_blue, x=52.0, y=-18.0, angle=2.4, scale=1.3),
        pf.StackedObject(house, x=-62.0, y=-44.0, angle=0.15, scale=1.65),
        pf.StackedObject(house, x=64.0, y=-54.0, angle=-0.25, scale=1.55),
        pf.StackedObject(crate, x=-24.0, y=32.0, angle=0.5, scale=1.25),
        pf.StackedObject(crate, x=-38.0, y=36.0, angle=0.1, scale=1.2),
    ]
    for tx, ty in ((-88, 12), (-74, 48), (44, 42), (82, 18), (18, -72), (-20, -76), (94, -22)):
        objs.append(pf.StackedObject(tree, x=float(tx), y=float(ty), angle=0.2 * tx, scale=1.4))
    cam = pf.StackCamera(x=0.0, y=0.0, zoom=2.4, rotation=0.25, tilt=0.62)
    renderer = pf.StackRenderer(ground_color=(42, 54, 66), grid_enabled=True, grid_spacing=32.0)
    return player_car, objs, cam, renderer


def build_mode7_and_road_scene():
    # OutRun Highway (cleanly closed loop)
    tree_tex = pf.ProceduralTextures.tree_sprite(64)
    orb_tex = pf.ProceduralTextures.orb_sprite(64, (255, 224, 96))
    track = pf.RoadTrack(segment_length=200.0)
    track.add_straight(35)
    track.add_curve(65, curve=3.4, hill=46.0)
    track.add_hill(45, height=-36.0)
    track.add_curve(65, curve=-3.0, hill=26.0)
    track.close(40)
    for i in range(0, len(track.segments), 5):
        track.segments[i].props.append(pf.RoadProp(-1.55, tree_tex, scale=1.15))
        track.segments[i].props.append(pf.RoadProp(1.55, tree_tex, scale=1.15))
        if i % 20 == 0:
            track.segments[i].props.append(pf.RoadProp(-1.18, orb_tex, scale=0.42))
            track.segments[i].props.append(pf.RoadProp(1.18, orb_tex, scale=0.42))
    road_rend = pf.PseudoRoadRenderer(
        draw_distance=150,
        fog=pf.Fog25D(enabled=True, color=(255, 152, 96), near=55.0, far=150.0),
    )

    # SNES Mode-7 Ground Plane
    m7_tex = pf.ProceduralTextures.road_asphalt(128)
    m7_cam = pf.Mode7Camera(x=64.0, y=64.0, height=34.0, angle=0.0, fov=72.0)
    m7_sprites = [
        pf.Mode7Sprite(180.0, 42.0, tree_tex, scale=36.0),
        pf.Mode7Sprite(180.0, 96.0, tree_tex, scale=36.0),
        pf.Mode7Sprite(290.0, 64.0, orb_tex, z=6.0, scale=24.0),
    ]
    m7_rend = pf.Mode7Renderer(
        ground_texture=m7_tex,
        render_scale=1.0 if pf.HAS_NATIVE_25D else 0.5,
        wrap=True,
        fog=pf.Fog25D(enabled=True, color=(168, 214, 255), near=110.0, far=480.0),
        use_native=True,
    )
    return track, road_rend, m7_cam, m7_sprites, m7_rend


def build_isometric_scene():
    imap = pf.IsoMap()
    grass = pf.ProceduralTextures.grass(32)
    stone = pf.ProceduralTextures.stone(32)
    wood = pf.ProceduralTextures.wood(32)
    brick = pf.ProceduralTextures.brick(32)

    for gx in range(10):
        for gy in range(10):
            dist_c = math.hypot(gx - 4.5, gy - 4.5)
            h = 3 if dist_c < 2.2 else (2 if dist_c < 3.6 else 1)
            top_t = brick if h == 3 else (stone if h == 2 else grass)
            imap.set_column(gx, gy, height=h, top_texture=top_t, side_texture=stone)
    # Elevated wooden sky-bridge spanning air gap at z=2!
    for bx in (2, 3, 7, 8):
        imap.set_tile(bx, 5, 2, pf.IsoTile(bx, 5, 2, top_texture=wood, side_left_texture=wood, side_right_texture=wood))

    entities = [
        pf.IsoEntity(4.5, 4.5, 3.0, pf.ProceduralTextures.orb_sprite(48, (56, 224, 255)), scale=0.85),
        pf.IsoEntity(2.5, 5.5, 3.0, pf.ProceduralTextures.tree_sprite(48), scale=1.05),
        pf.IsoEntity(7.5, 2.5, 1.0, pf.ProceduralTextures.tree_sprite(48), scale=1.05),
        pf.IsoEntity(1.5, 7.5, 1.0, pf.ProceduralTextures.pillar_sprite(48), scale=0.95),
    ]
    cam = pf.IsoCamera(x=4.5, y=4.5, zoom=1.15, tile_w=64, tile_h=32, elevation_px=22)
    renderer = pf.IsoRenderer(bg_color=(16, 22, 36), ambient=pf.AmbientLight25D(intensity=0.52))
    return imap, entities, cam, renderer


def main(max_frames: int | None = None, headless: bool = False) -> None:
    own_init = not pygame.get_init()
    if own_init:
        pygame.init()
    if headless:
        screen = pygame.Surface((960, 540))
    else:
        screen = pygame.display.set_mode((960, 540), pygame.RESIZABLE)
        pygame.display.set_caption("PyForge2.5D — 4-in-1 2.5D Engine Showcase")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)

    gmap, ray_cam, ray_ctrl, ray_sprites, ray_lights, ray_rend = build_raycaster_scene()
    p_car, stack_objs, stack_cam, stack_rend = build_stacking_scene()
    track, road_rend, m7_cam, m7_sprites, m7_rend = build_mode7_and_road_scene()
    iso_map, iso_ents, iso_cam, iso_rend = build_isometric_scene()
    iso_click_wood = pf.ProceduralTextures.wood(32)
    iso_click_stone = pf.ProceduralTextures.stone(32)

    mode = 1  # 1=Raycaster, 2=Stacking, 3=OutRun/Mode7, 4=Isometric
    sub_mode7 = False
    road_z = 0.0
    road_x = 0.0
    elapsed = 0.0
    running = True
    frame_idx = 0

    while running:
        if max_frames is not None and frame_idx >= max_frames:
            break
        if headless:
            # Exercise every engine mode during headless smoke runs
            mode = (frame_idx % 4) + 1
            sub_mode7 = (frame_idx // 4) % 2 == 1
            dt = 1.0 / 60.0
        else:
            dt = min(0.05, clock.tick(60) / 1000.0)
        elapsed += dt
        frame_idx += 1

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_1:
                    mode = 1
                elif ev.key == pygame.K_2:
                    mode = 2
                elif ev.key == pygame.K_3:
                    mode = 3
                elif ev.key == pygame.K_4:
                    mode = 4
                elif ev.key == pygame.K_m and mode == 3:
                    sub_mode7 = not sub_mode7
                elif ev.key == pygame.K_n:
                    ray_rend.use_native = not ray_rend.use_native
                    m7_rend.use_native = ray_rend.use_native
                elif ev.key == pygame.K_SPACE and mode == 1:
                    for pos in list(gmap.doors.keys()):
                        gmap.toggle_door(*pos)
            elif ev.type == pygame.MOUSEBUTTONDOWN and mode == 4:
                hit = iso_cam.pick_tile(*ev.pos, iso_map, screen_size=screen.get_size())
                if hit is not None:
                    if ev.button == 1:
                        iso_map.set_tile(
                            hit.gx,
                            hit.gy,
                            hit.z + 1,
                            pf.IsoTile(
                                hit.gx,
                                hit.gy,
                                hit.z + 1,
                                top_texture=iso_click_wood,
                                side_left_texture=iso_click_stone,
                                side_right_texture=iso_click_stone,
                            ),
                        )
                    elif ev.button == 3 and hit.z > 0:
                        iso_map.remove_tile(hit.gx, hit.gy, hit.z)

        keys = pygame.key.get_pressed()
        if mode == 1:
            fwd = (1.0 if keys[pygame.K_w] else 0.0) - (1.0 if keys[pygame.K_s] else 0.0)
            stf = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
            trn = (1.0 if keys[pygame.K_e] or keys[pygame.K_RIGHT] else 0.0) - (1.0 if keys[pygame.K_q] or keys[pygame.K_LEFT] else 0.0)
            ray_ctrl.move(gmap, dt, forward=fwd, strafe=stf, turn=trn)
            gmap.update_doors(dt, blocked_positions=[(ray_cam.x, ray_cam.y, ray_ctrl.collision_radius)])
            ray_rend.render(screen, ray_cam, gmap, sprites=ray_sprites, lights=ray_lights)
            ray_rend.draw_minimap(screen, ray_cam, gmap, pygame.Rect(screen.get_width() - 126, 12, 114, 92), sprites=ray_sprites)
            title = f"[1] RAYCASTER ({'C99' if ray_rend.native_active else 'NumPy'})  |  WASD Move  Q/E Turn  SPACE Doors"
        elif mode == 2:
            spd = (68.0 if keys[pygame.K_w] else 0.0) - (42.0 if keys[pygame.K_s] else 0.0)
            if keys[pygame.K_a]:
                p_car.angle -= 2.4 * dt
            if keys[pygame.K_d]:
                p_car.angle += 2.4 * dt
            p_car.x += math.cos(p_car.angle) * spd * dt
            p_car.y += math.sin(p_car.angle) * spd * dt
            if keys[pygame.K_q]:
                stack_cam.rotation -= 1.4 * dt
            if keys[pygame.K_e]:
                stack_cam.rotation += 1.4 * dt
            else:
                stack_cam.rotation += 0.28 * dt
            if keys[pygame.K_r]:
                stack_cam.tilt = min(1.0, stack_cam.tilt + 0.5 * dt)
            if keys[pygame.K_f]:
                stack_cam.tilt = max(0.3, stack_cam.tilt - 0.5 * dt)
            stack_cam.x = p_car.x
            stack_cam.y = p_car.y
            stack_rend.render(screen, stack_cam, stack_objs)
            title = "[2] SPRITE STACKING  |  WASD Drive Car  Q/E Rotate Cam  R/F Tilt"
        elif mode == 3:
            if sub_mode7:
                if keys[pygame.K_a]:
                    m7_cam.angle -= 1.8 * dt
                if keys[pygame.K_d]:
                    m7_cam.angle += 1.8 * dt
                spd = 95.0 if keys[pygame.K_w] else 48.0
                m7_cam.x += math.cos(m7_cam.angle) * spd * dt
                m7_cam.y += math.sin(m7_cam.angle) * spd * dt
                m7_rend.render(screen, m7_cam, sprites=m7_sprites)
                title = f"[3] SNES MODE-7 ({'C99' if m7_rend.native_active else 'NumPy'})  |  WASD Fly/Steer  [M] OutRun Highway"
            else:
                road_z += (4200.0 if keys[pygame.K_w] else 2200.0) * dt
                if keys[pygame.K_a]:
                    road_x = max(-1.6, road_x - 1.8 * dt)
                if keys[pygame.K_d]:
                    road_x = min(1.6, road_x + 1.8 * dt)
                road_rend.render(screen, track, camera_z=road_z, player_x=road_x)
                title = "[3] OUTRUN PSEUDO-3D HIGHWAY  |  W Boost  A/D Steer  [M] Mode-7 Plane"
        else:
            pan = 4.5 * dt
            if keys[pygame.K_w]:
                iso_cam.y -= pan
            if keys[pygame.K_s]:
                iso_cam.y += pan
            if keys[pygame.K_a]:
                iso_cam.x -= pan
            if keys[pygame.K_d]:
                iso_cam.x += pan
            orbit_light = pf.PointLight25D(
                x=4.5 + math.cos(elapsed * 1.1) * 3.2,
                y=4.5 + math.sin(elapsed * 1.1) * 3.2,
                radius=6.0,
                intensity=1.4,
                color=(255, 212, 128),
            )
            hovered = iso_cam.pick_tile(*pygame.mouse.get_pos(), iso_map, screen_size=screen.get_size())
            iso_rend.render(screen, iso_cam, iso_map, entities=iso_ents, lights=[orbit_light], highlight_tile=hovered)
            title = "[4] ISOMETRIC 2.5D  |  WASD Pan  LMB Stack Block  RMB Remove Block"

        hud = pygame.Surface((min(screen.get_width() - 20, 740), 46), pygame.SRCALPHA)
        pygame.draw.rect(hud, (10, 16, 28, 195), hud.get_rect(), border_radius=7)
        pygame.draw.rect(hud, (56, 189, 248, 225), hud.get_rect(), 1, border_radius=7)
        hud.blit(font.render(f"PyForge2.5D  |  FPS: {clock.get_fps():.0f}  |  [1]-[4] Switch Mode  [N] C99/NP", True, (250, 204, 56)), (10, 4))
        hud.blit(font.render(title, True, (226, 240, 255)), (10, 24))
        screen.blit(hud, (10, 10))
        if not headless:
            pygame.display.flip()

    if own_init:
        pygame.quit()
