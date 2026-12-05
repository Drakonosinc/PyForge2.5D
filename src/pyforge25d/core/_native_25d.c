/*
 * PyForge2.5D — Self-Contained C99 Native 2.5D Accelerator
 * High-speed walls-first Raycaster (skipping wall-occluded floor/ceiling pixels!)
 * and Mode-7 perspective ground plane projection. Zero external dependencies.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#define PF25D_API __declspec(dllexport)
#else
#define PF25D_API __attribute__((visibility("default")))
#endif

static inline int pf_pmod(int a, int m) {
    int r = a % m;
    return (r < 0) ? (r + m) : r;
}

static inline uint8_t pf_clamp_u8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return (uint8_t)v;
}

static inline void pf_eval_lights(
    float wx, float wy,
    float amb_r, float amb_g, float amb_b,
    int n_lights, const float *lights,
    float *out_r, float *out_g, float *out_b
) {
    float lr = amb_r;
    float lg = amb_g;
    float lb = amb_b;
    for (int i = 0; i < n_lights; ++i) {
        const float *L = lights + i * 7;
        float dx = wx - L[0];
        float dy = wy - L[1];
        float r = L[2];
        float d2 = dx * dx + dy * dy;
        if (d2 >= r * r) continue;
        float t = 1.0f - sqrtf(d2) / r;
        float f = (t * t) * L[3];
        lr += f * L[4];
        lg += f * L[5];
        lb += f * L[6];
    }
    *out_r = lr;
    *out_g = lg;
    *out_b = lb;
}

PF25D_API void pf25d_render_raycast(
    uint8_t *fb_rgb,
    float *z_buf,
    int rw, int rh,
    const int32_t *grid,
    const float *door_open,
    const int32_t *door_tid,
    int gw, int gh,
    int floor_tid, int ceil_tid,
    int do_floor, int do_ceil,
    float cam_x, float cam_y, float cam_angle,
    float cam_pitch, float cam_z, float cam_fov,
    int fog_enabled, float fog_near, float fog_far,
    float fog_r, float fog_g, float fog_b,
    float amb_intensity, float amb_cr, float amb_cg, float amb_cb,
    int n_lights, const float *lights,
    const uint8_t *atlas_rgb,
    const int32_t *tex_offsets,
    const int32_t *tex_w,
    const int32_t *tex_h,
    int n_tids
) {
    if (rw <= 0 || rh <= 0 || gw <= 0 || gh <= 0) return;

    int wall_y0_stack[2048];
    int wall_y1_stack[2048];
    int *wall_y0 = (rw <= 2048) ? wall_y0_stack : (int *)malloc((size_t)rw * sizeof(int));
    int *wall_y1 = (rw <= 2048) ? wall_y1_stack : (int *)malloc((size_t)rw * sizeof(int));
    if (!wall_y0 || !wall_y1) {
        if (rw > 2048) { free(wall_y0); free(wall_y1); }
        return;
    }

    float fov_rad = cam_fov * (3.14159265358979323846f / 180.0f);
    if (fov_rad < 0.349f) fov_rad = 0.349f;
    if (fov_rad > 2.443f) fov_rad = 2.443f;
    float plane_len = tanf(fov_rad * 0.5f);
    float focal_px = (rw * 0.5f) / (plane_len > 1e-5f ? plane_len : 1e-5f);
    int horizon = (int)lrintf((float)rh * 0.5f + tanf(cam_pitch) * ((float)rh * 0.65f));

    float dir_x = cosf(cam_angle);
    float dir_y = sinf(cam_angle);
    float plane_x = -dir_y * plane_len;
    float plane_y = dir_x * plane_len;

    float amb_r = amb_cr * amb_intensity;
    float amb_g = amb_cg * amb_intensity;
    float amb_b = amb_cb * amb_intensity;

    float fog_span = (fog_far - fog_near > 1e-5f) ? (fog_far - fog_near) : 1e-5f;
    float inv_fog_span = 1.0f / fog_span;
    float max_dist = fog_enabled ? ((fog_far + 4.0f > 24.0f) ? (fog_far + 4.0f) : 24.0f) : 48.0f;
    int max_steps = (int)(max_dist * 2.5f) + 12;

    /* 1. Walls & Sliding Doors FIRST (records wall_y0/wall_y1 to skip occluded floor/ceiling!) */
    int start_mx = (int)floorf(cam_x);
    int start_my = (int)floorf(cam_y);
    int inside_wall = (start_mx >= 0 && start_mx < gw && start_my >= 0 && start_my < gh && grid[start_my * gw + start_mx] > 0);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int col = 0; col < rw; ++col) {
        float col_norm = (2.0f * ((float)col + 0.5f) / (float)rw) - 1.0f;
        float rdx = dir_x + plane_x * col_norm;
        float rdy = dir_y + plane_y * col_norm;

        int mx = start_mx;
        int my = start_my;
        float hit_dist = 1e6f;
        int hit_side = 0;
        int hit_tid = 0;
        float hit_u = 0.0f;
        float hit_wx = cam_x;
        float hit_wy = cam_y;

        if (inside_wall) {
            hit_dist = 0.05f;
            hit_tid = grid[start_my * gw + start_mx];
        } else {
            float adx = fabsf(rdx);
            float ady = fabsf(rdy);
            float delta_x = (adx < 1e-12f) ? 1e30f : (1.0f / adx);
            float delta_y = (ady < 1e-12f) ? 1e30f : (1.0f / ady);
            int step_x = (rdx < 0.0f) ? -1 : 1;
            int step_y = (rdy < 0.0f) ? -1 : 1;
            float side_x = (rdx < 0.0f) ? ((cam_x - (float)mx) * delta_x) : (((float)mx + 1.0f - cam_x) * delta_x);
            float side_y = (rdy < 0.0f) ? ((cam_y - (float)my) * delta_y) : (((float)my + 1.0f - cam_y) * delta_y);

            for (int step = 0; step < max_steps; ++step) {
                float dist;
                int side;
                if (side_x < side_y) {
                    dist = side_x;
                    side_x += delta_x;
                    mx += step_x;
                    side = 0;
                } else {
                    dist = side_y;
                    side_y += delta_y;
                    my += step_y;
                    side = 1;
                }
                if (dist > max_dist || mx < 0 || mx >= gw || my < 0 || my >= gh) break;

                int cell = grid[my * gw + mx];
                if (cell > 0) {
                    hit_dist = (dist > 1e-4f) ? dist : 1e-4f;
                    hit_side = side;
                    hit_tid = cell;
                    hit_wx = cam_x + hit_dist * rdx;
                    hit_wy = cam_y + hit_dist * rdy;
                    float wpos = (side == 0) ? hit_wy : hit_wx;
                    hit_u = wpos - floorf(wpos);
                    break;
                }

                float dopen = door_open[my * gw + mx];
                if (dopen >= 0.0f && dopen < 0.999f) {
                    if (side == 0 && adx > 1e-12f) {
                        float t_mid = ((float)mx + 0.5f - cam_x) / rdx;
                        if (t_mid > 0.0f && t_mid <= max_dist) {
                            float y_mid = cam_y + t_mid * rdy;
                            float u_loc = y_mid - (float)my;
                            if (u_loc >= dopen && u_loc < 1.0f) {
                                hit_dist = (t_mid > 1e-4f) ? t_mid : 1e-4f;
                                hit_side = 0;
                                hit_tid = door_tid[my * gw + mx];
                                hit_u = u_loc - dopen;
                                hit_wx = cam_x + hit_dist * rdx;
                                hit_wy = cam_y + hit_dist * rdy;
                                break;
                            }
                        }
                    } else if (side == 1 && ady > 1e-12f) {
                        float t_mid = ((float)my + 0.5f - cam_y) / rdy;
                        if (t_mid > 0.0f && t_mid <= max_dist) {
                            float x_mid = cam_x + t_mid * rdx;
                            float u_loc = x_mid - (float)mx;
                            if (u_loc >= dopen && u_loc < 1.0f) {
                                hit_dist = (t_mid > 1e-4f) ? t_mid : 1e-4f;
                                hit_side = 1;
                                hit_tid = door_tid[my * gw + mx];
                                hit_u = u_loc - dopen;
                                hit_wx = cam_x + hit_dist * rdx;
                                hit_wy = cam_y + hit_dist * rdy;
                                break;
                            }
                        }
                    }
                }
            }
        }

        z_buf[col] = hit_dist;
        if (hit_tid <= 0 || hit_tid >= n_tids || tex_offsets[hit_tid] < 0) {
            wall_y0[col] = horizon;
            wall_y1[col] = horizon;
            continue;
        }

        float top_f = (float)horizon - (1.0f - cam_z) * (focal_px / hit_dist);
        float bot_f = (float)horizon + cam_z * (focal_px / hit_dist);
        float line_h = bot_f - top_f;
        if (line_h < 1.0f) line_h = 1.0f;
        int y0 = (int)floorf(top_f);
        int y1 = (int)ceilf(bot_f);
        if (y0 < 0) y0 = 0;
        if (y1 > rh) y1 = rh;
        wall_y0[col] = y0;
        wall_y1[col] = y1;
        if (y1 <= y0) continue;

        const uint8_t *wtex = atlas_rgb + tex_offsets[hit_tid];
        int ww = tex_w[hit_tid];
        int wh = tex_h[hit_tid];
        int tx = pf_pmod((int)(hit_u * (float)ww), ww);

        float lr, lg, lb;
        pf_eval_lights(hit_wx, hit_wy, amb_r, amb_g, amb_b, n_lights, lights, &lr, &lg, &lb);
        if (hit_side == 1) {
            lr *= 0.78f;
            lg *= 0.78f;
            lb *= 0.78f;
        }
        float fog_f = 0.0f;
        if (fog_enabled) {
            fog_f = (hit_dist - fog_near) * inv_fog_span;
            if (fog_f < 0.0f) fog_f = 0.0f;
            if (fog_f > 1.0f) fog_f = 1.0f;
        }
        float inv_fog = 1.0f - fog_f;
        float v_step = (float)wh / line_h;
        float v_cur = ((float)y0 - top_f) * v_step;

        for (int y = y0; y < y1; ++y) {
            int ty = (int)v_cur;
            if (ty < 0) ty = 0;
            if (ty >= wh) ty = wh - 1;
            const uint8_t *src = wtex + (ty * ww + tx) * 3;
            float rr = (float)src[0] * lr; if (rr > 255.0f) rr = 255.0f;
            float gg = (float)src[1] * lg; if (gg > 255.0f) gg = 255.0f;
            float bb = (float)src[2] * lb; if (bb > 255.0f) bb = 255.0f;
            if (fog_f > 0.0f) {
                rr = rr * inv_fog + fog_r * fog_f;
                gg = gg * inv_fog + fog_g * fog_f;
                bb = bb * inv_fog + fog_b * fog_f;
            }
            uint8_t *dst = fb_rgb + (y * rw + col) * 3;
            dst[0] = pf_clamp_u8(rr);
            dst[1] = pf_clamp_u8(gg);
            dst[2] = pf_clamp_u8(bb);
            v_cur += v_step;
        }
    }

    /* 2. Floor & Ceiling Casting (ONLY for pixels NOT covered by walls!) */
    float ray_left_x = dir_x - plane_x;
    float ray_left_y = dir_y - plane_y;
    float ray_step_x = (2.0f * plane_x) / (float)rw;
    float ray_step_y = (2.0f * plane_y) / (float)rw;
    float half_step_x = ray_left_x + 0.5f * ray_step_x;
    float half_step_y = ray_left_y + 0.5f * ray_step_y;

    if (do_floor && floor_tid >= 0 && floor_tid < n_tids && tex_offsets[floor_tid] >= 0) {
        const uint8_t *ftex = atlas_rgb + tex_offsets[floor_tid];
        int fw = tex_w[floor_tid];
        int fh = tex_h[floor_tid];
        int y_start = (horizon + 1 > 0) ? (horizon + 1) : 0;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 8)
        #endif
        for (int y = y_start; y < rh; ++y) {
            float p = (float)(y - horizon);
            if (p < 0.5f) p = 0.5f;
            float row_dist = (cam_z * focal_px) / p;
            float fog_f = 0.0f;
            if (fog_enabled) {
                fog_f = (row_dist - fog_near) * inv_fog_span;
                if (fog_f < 0.0f) fog_f = 0.0f;
                if (fog_f > 1.0f) fog_f = 1.0f;
            }
            float inv_fog = 1.0f - fog_f;
            float wx = cam_x + row_dist * half_step_x;
            float wy = cam_y + row_dist * half_step_y;
            float step_wx = row_dist * ray_step_x;
            float step_wy = row_dist * ray_step_y;
            uint8_t *row_out = fb_rgb + (y * rw) * 3;
            float lr = amb_r, lg = amb_g, lb = amb_b;
            for (int x = 0; x < rw; ++x) {
                if (y >= wall_y1[x]) {
                    int tx = pf_pmod((int)floorf(wx * (float)fw), fw);
                    int ty = pf_pmod((int)floorf(wy * (float)fh), fh);
                    const uint8_t *src = ftex + (ty * fw + tx) * 3;
                    if (n_lights > 0 && ((x & 1) == 0 || x == 0 || y < wall_y1[x - 1])) {
                        pf_eval_lights(wx, wy, amb_r, amb_g, amb_b, n_lights, lights, &lr, &lg, &lb);
                    }
                    float rr = (float)src[0] * lr; if (rr > 255.0f) rr = 255.0f;
                    float gg = (float)src[1] * lg; if (gg > 255.0f) gg = 255.0f;
                    float bb = (float)src[2] * lb; if (bb > 255.0f) bb = 255.0f;
                    if (fog_f > 0.0f) {
                        rr = rr * inv_fog + fog_r * fog_f;
                        gg = gg * inv_fog + fog_g * fog_f;
                        bb = bb * inv_fog + fog_b * fog_f;
                    }
                    row_out[0] = pf_clamp_u8(rr);
                    row_out[1] = pf_clamp_u8(gg);
                    row_out[2] = pf_clamp_u8(bb);
                }
                row_out += 3;
                wx += step_wx;
                wy += step_wy;
            }
        }
    }

    if (do_ceil && ceil_tid >= 0 && ceil_tid < n_tids && tex_offsets[ceil_tid] >= 0) {
        const uint8_t *ctex = atlas_rgb + tex_offsets[ceil_tid];
        int cw = tex_w[ceil_tid];
        int ch = tex_h[ceil_tid];
        int y_end = (horizon < rh) ? horizon : rh;
        float ceil_z = 1.0f - cam_z;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 8)
        #endif
        for (int y = 0; y < y_end; ++y) {
            float p = (float)(horizon - y);
            if (p < 0.5f) p = 0.5f;
            float row_dist = (ceil_z * focal_px) / p;
            float fog_f = 0.0f;
            if (fog_enabled) {
                fog_f = (row_dist - fog_near) * inv_fog_span;
                if (fog_f < 0.0f) fog_f = 0.0f;
                if (fog_f > 1.0f) fog_f = 1.0f;
            }
            float inv_fog = 1.0f - fog_f;
            float wx = cam_x + row_dist * half_step_x;
            float wy = cam_y + row_dist * half_step_y;
            float step_wx = row_dist * ray_step_x;
            float step_wy = row_dist * ray_step_y;
            uint8_t *row_out = fb_rgb + (y * rw) * 3;
            float lr = amb_r, lg = amb_g, lb = amb_b;
            for (int x = 0; x < rw; ++x) {
                if (y < wall_y0[x]) {
                    int tx = pf_pmod((int)floorf(wx * (float)cw), cw);
                    int ty = pf_pmod((int)floorf(wy * (float)ch), ch);
                    const uint8_t *src = ctex + (ty * cw + tx) * 3;
                    if (n_lights > 0 && ((x & 1) == 0 || x == 0 || y >= wall_y0[x - 1])) {
                        pf_eval_lights(wx, wy, amb_r, amb_g, amb_b, n_lights, lights, &lr, &lg, &lb);
                    }
                    float rr = (float)src[0] * lr; if (rr > 255.0f) rr = 255.0f;
                    float gg = (float)src[1] * lg; if (gg > 255.0f) gg = 255.0f;
                    float bb = (float)src[2] * lb; if (bb > 255.0f) bb = 255.0f;
                    if (fog_f > 0.0f) {
                        rr = rr * inv_fog + fog_r * fog_f;
                        gg = gg * inv_fog + fog_g * fog_f;
                        bb = bb * inv_fog + fog_b * fog_f;
                    }
                    row_out[0] = pf_clamp_u8(rr);
                    row_out[1] = pf_clamp_u8(gg);
                    row_out[2] = pf_clamp_u8(bb);
                }
                row_out += 3;
                wx += step_wx;
                wy += step_wy;
            }
        }
    }

    if (rw > 2048) {
        free(wall_y0);
        free(wall_y1);
    }
}

PF25D_API void pf25d_render_mode7(
    uint8_t *fb_rgb,
    int rw, int rh,
    int horizon,
    float cam_x, float cam_y, float cam_height,
    float cam_angle, float cam_fov,
    const uint8_t *tex_rgb,
    int tw, int th,
    int wrap,
    int border_r, int border_g, int border_b,
    int fog_enabled, float fog_near, float fog_far,
    float fog_r, float fog_g, float fog_b
) {
    if (rw <= 0 || rh <= 0 || tw <= 0 || th <= 0) return;
    int start_y = (horizon + 1 > 0) ? (horizon + 1) : 0;
    if (start_y >= rh) return;

    float fov_rad = cam_fov * (3.14159265358979323846f / 180.0f);
    if (fov_rad < 0.349f) fov_rad = 0.349f;
    if (fov_rad > 2.443f) fov_rad = 2.443f;
    float plane_len = tanf(fov_rad * 0.5f);
    float focal_px = (rw * 0.5f) / (plane_len > 1e-5f ? plane_len : 1e-5f);

    float dir_x = cosf(cam_angle);
    float dir_y = sinf(cam_angle);
    float plane_x = -dir_y * plane_len;
    float plane_y = dir_x * plane_len;

    float ray_left_x = dir_x - plane_x;
    float ray_left_y = dir_y - plane_y;
    float ray_step_x = (2.0f * plane_x) / (float)rw;
    float ray_step_y = (2.0f * plane_y) / (float)rw;
    float half_step_x = ray_left_x + 0.5f * ray_step_x;
    float half_step_y = ray_left_y + 0.5f * ray_step_y;

    float fog_span = (fog_far - fog_near > 1e-5f) ? (fog_far - fog_near) : 1e-5f;
    float inv_fog_span = 1.0f / fog_span;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int y = start_y; y < rh; ++y) {
        float p = (float)(y - horizon);
        if (p < 0.5f) p = 0.5f;
        float row_dist = (cam_height * focal_px) / p;
        float fog_f = 0.0f;
        if (fog_enabled) {
            fog_f = (row_dist - fog_near) * inv_fog_span;
            if (fog_f < 0.0f) fog_f = 0.0f;
            if (fog_f > 1.0f) fog_f = 1.0f;
        }
        float inv_fog = 1.0f - fog_f;
        float wx = cam_x + row_dist * half_step_x;
        float wy = cam_y + row_dist * half_step_y;
        float step_wx = row_dist * ray_step_x;
        float step_wy = row_dist * ray_step_y;

        uint8_t *row_out = fb_rgb + (y * rw) * 3;
        for (int x = 0; x < rw; ++x) {
            int ix = (int)floorf(wx);
            int iy = (int)floorf(wy);
            float rr, gg, bb;
            if (wrap) {
                int tx = pf_pmod(ix, tw);
                int ty = pf_pmod(iy, th);
                const uint8_t *src = tex_rgb + (ty * tw + tx) * 3;
                rr = (float)src[0];
                gg = (float)src[1];
                bb = (float)src[2];
            } else if (ix < 0 || ix >= tw || iy < 0 || iy >= th) {
                rr = (float)border_r;
                gg = (float)border_g;
                bb = (float)border_b;
            } else {
                const uint8_t *src = tex_rgb + (iy * tw + ix) * 3;
                rr = (float)src[0];
                gg = (float)src[1];
                bb = (float)src[2];
            }
            if (fog_f > 0.0f) {
                rr = rr * inv_fog + fog_r * fog_f;
                gg = gg * inv_fog + fog_g * fog_f;
                bb = bb * inv_fog + fog_b * fog_f;
            }
            row_out[0] = pf_clamp_u8(rr);
            row_out[1] = pf_clamp_u8(gg);
            row_out[2] = pf_clamp_u8(bb);
            row_out += 3;
            wx += step_wx;
            wy += step_wy;
        }
    }
}
