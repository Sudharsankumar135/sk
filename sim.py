import taichi as ti
import numpy as np
import math

# Initialize Taichi with GPU acceleration
try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Lower the particle count if it crawls.")

# ==========================================
# CONFIGURATION & RESOLUTION
# ==========================================
# We render to a 960x600 buffer which is upscaled to 1280x800 dynamically.
res_w, res_h = 960, 600
aspect = res_w / res_h

# Maximum particles in the scene (increased for denser gas flows and stellar backgrounds)
max_particles = 12000

# ==========================================
# TAICHI FIELDS (STATE STORAGE)
# ==========================================
# Black Hole Parameters in global fields
M_field = ti.field(dtype=ti.f32, shape=())   # Black hole mass
a_field = ti.field(dtype=ti.f32, shape=())   # Spin parameter (a)
disk_brightness = ti.field(dtype=ti.f32, shape=())
max_steps_field = ti.field(dtype=ti.i32, shape=())
time_field = ti.field(dtype=ti.f32, shape=())
dt_field = ti.field(dtype=ti.f32, shape=())
sim_speed = ti.field(dtype=ti.f32, shape=())
overlay_enabled = ti.field(dtype=ti.i32, shape=())
disco_mode = ti.field(dtype=ti.i32, shape=())

# Render buffers
hdr_buffer = ti.Vector.field(3, dtype=ti.f32, shape=(res_w, res_h))
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(res_w, res_h))

# Particle System Fields
part_pos = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
part_vel = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
part_color = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
part_active = ti.field(dtype=ti.i32, shape=max_particles)
part_type = ti.field(dtype=ti.i32, shape=max_particles)  # 0: Planet, 1: Gas Cloud Particle, 2: Star, 3: Signal Photon
part_age = ti.field(dtype=ti.f32, shape=max_particles)
part_max_age = ti.field(dtype=ti.f32, shape=max_particles)
part_proper_time = ti.field(dtype=ti.f32, shape=max_particles)
part_last_emit = ti.field(dtype=ti.f32, shape=max_particles)

# Particle Trails (16 points per particle)
part_trail = ti.Vector.field(3, dtype=ti.f32, shape=(max_particles, 16))
part_trail_count = ti.field(dtype=ti.i32, shape=max_particles)

# Physics constants
G = 1.0
c = 1.0

# Initialize default parameter values
M_field[None] = 1.0
a_field[None] = 0.85
disk_brightness[None] = 1.5
max_steps_field[None] = 90  # Increased default integration steps for higher accuracy
time_field[None] = 0.0
dt_field[None] = 0.016      # Smaller time-step for orbital integration stability
sim_speed[None] = 1.0
overlay_enabled[None] = 1
disco_mode[None] = 0

# ==========================================
# GENERAL RELATIVITY UTILITIES (KERNELS & FUNCTIONS)
# ==========================================

@ti.func
def calc_r_isco_ti(M, a):
    """Calculates the Innermost Stable Circular Orbit (ISCO) in Kerr spacetime."""
    r_isco = 6.0 * M
    if ti.abs(a) > 1e-4:
        sgn = 1.0
        if a < 0.0:
            sgn = -1.0
        abs_a = ti.abs(a)
        if abs_a > 0.999 * M:
            abs_a = 0.999 * M
        
        val_term = 1.0 - abs_a*abs_a / (M*M)
        term1 = ti.pow(ti.max(1e-5, val_term), 1.0 / 3.0)
        term2 = ti.pow(1.0 + abs_a / M, 1.0 / 3.0) + ti.pow(ti.max(1e-5, 1.0 - abs_a / M), 1.0 / 3.0)
        Z1 = 1.0 + term1 * term2
        Z2 = ti.sqrt(3.0 * abs_a*abs_a / (M*M) + Z1*Z1)
        
        r_isco = M * (3.0 + Z2 - sgn * ti.sqrt(ti.max(0.0, (3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))))
    return r_isco

@ti.func
def get_r(pos, a):
    """Computes the Boyer-Lindquist radial coordinate r from Cartesian Kerr-Schild coordinates."""
    x, y, z = pos.x, pos.y, pos.z
    a2 = a * a
    R2 = x*x + y*y + z*z
    val = R2 - a2
    r2 = 0.5 * (val + ti.sqrt(val*val + 4.0 * a2 * z*z + 1e-5))
    return ti.sqrt(r2 + 1e-5)

@ti.func
def evaluate_H(pos, p, M, a):
    """Kerr-Schild Hamiltonian for a photon (massless geodesic). H = 0 defines physical rays."""
    x, y, z = pos.x, pos.y, pos.z
    a2 = a * a
    r = get_r(pos, a)
    r2 = r * r
    
    f = (2.0 * M * r * r2) / (r2 * r2 + a2 * z * z + 1e-5)
    
    l_vec = ti.Vector([
        (r * x + a * y) / (r2 + a2 + 1e-5),
        (r * y - a * x) / (r2 + a2 + 1e-5),
        z / (r + 1e-5)
    ])
    
    l_dot_p = l_vec.dot(p)
    p_sq = p.dot(p)
    
    return 0.5 * (p_sq - 1.0 - f * (1.0 + l_dot_p) * (1.0 + l_dot_p))

@ti.func
def get_dH_dp(pos, p, M, a):
    """Analytical derivative of Hamiltonian with respect to momentum p."""
    x, y, z = pos.x, pos.y, pos.z
    a2 = a * a
    r = get_r(pos, a)
    r2 = r * r
    f = (2.0 * M * r * r2) / (r2 * r2 + a2 * z * z + 1e-5)
    l_vec = ti.Vector([
        (r * x + a * y) / (r2 + a2 + 1e-5),
        (r * y - a * x) / (r2 + a2 + 1e-5),
        z / (r + 1e-5)
    ])
    l_dot_p = l_vec.dot(p)
    return p - f * (1.0 + l_dot_p) * l_vec

@ti.func
def get_dH_dx(pos, p, M, a):
    """Finite difference derivative of Hamiltonian with respect to position x."""
    eps = 1e-3
    dH_dx = ti.Vector([0.0, 0.0, 0.0])
    for i in ti.static(range(3)):
        pos_p = pos
        pos_m = pos
        pos_p[i] += eps
        pos_m[i] -= eps
        h_p = evaluate_H(pos_p, p, M, a)
        h_m = evaluate_H(pos_m, p, M, a)
        dH_dx[i] = (h_p - h_m) / (2.0 * eps)
    return dH_dx

@ti.func
def step_geodesic_rk4(pos, p, M, a, step_size):
    """Evolves the photon coordinate position and momentum using Runge-Kutta 4 integration."""
    x1, p1 = pos, p
    dx1 = get_dH_dp(x1, p1, M, a)
    dp1 = -get_dH_dx(x1, p1, M, a)
    
    x2 = pos + 0.5 * step_size * dx1
    p2 = p + 0.5 * step_size * dp1
    dx2 = get_dH_dp(x2, p2, M, a)
    dp2 = -get_dH_dx(x2, p2, M, a)
    
    x3 = pos + 0.5 * step_size * dx2
    p3 = p + 0.5 * step_size * dp2
    dx3 = get_dH_dp(x3, p3, M, a)
    dp3 = -get_dH_dx(x3, p3, M, a)
    
    x4 = pos + step_size * dx3
    p4 = p + step_size * dp3
    dx4 = get_dH_dp(x4, p4, M, a)
    dp4 = -get_dH_dx(x4, p4, M, a)
    
    pos_next = pos + (step_size / 6.0) * (dx1 + 2.0*dx2 + 2.0*dx3 + dx4)
    p_next = p + (step_size / 6.0) * (dp1 + 2.0*dp2 + 2.0*dp3 + dp4)
    
    return pos_next, p_next

@ti.func
def get_blackbody_color(T):
    """Maps physical observer temperature T to a high-fidelity thermal emission color."""
    col = ti.Vector([0.0, 0.0, 0.0])
    if T < 0.15:
        col = ti.Vector([0.45, 0.03, 0.0]) * (T / 0.15)
    elif T < 0.4:
        frac = (T - 0.15) / 0.25
        col = ti.Vector([0.45, 0.03, 0.0]) * (1.0 - frac) + ti.Vector([0.98, 0.42, 0.04]) * frac
    elif T < 0.8:
        frac = (T - 0.4) / 0.4
        col = ti.Vector([0.98, 0.42, 0.04]) * (1.0 - frac) + ti.Vector([1.0, 0.96, 0.82]) * frac
    else:
        frac = ti.min(1.0, (T - 0.8) / 1.5)
        col = ti.Vector([1.0, 0.96, 0.82]) * (1.0 - frac) + ti.Vector([0.22, 0.58, 1.0]) * frac
    return col

@ti.func
def hash3d(p):
    """Deterministic 3D hash vector function for procedural stars and dust patterns."""
    x = ti.sin(p.dot(ti.Vector([127.1, 311.7, 74.7]))) * 43758.5453123
    y = ti.sin(p.dot(ti.Vector([269.5, 183.3, 246.1]))) * 43758.5453123
    z = ti.sin(p.dot(ti.Vector([113.5, 271.9, 124.3]))) * 43758.5453123
    return ti.Vector([x - ti.floor(x), y - ti.floor(y), z - ti.floor(z)])

@ti.func
def get_star_color(d):
    """Generates a highly realistic, organic multi-scale background starfield."""
    color = ti.Vector([0.0, 0.0, 0.0])
    
    # Scale 1: Tiny background stars (high density)
    grid1 = ti.floor(d * 240.0)
    h1 = hash3d(grid1)
    if h1.x > 0.982:
        star_dir = (grid1 + h1) / 240.0
        star_dir = star_dir.normalized()
        dot_val = d.dot(star_dir)
        if dot_val > 0.9996:
            size = (dot_val - 0.9996) / 0.0004
            intensity = ti.pow(size, 8.0) * (0.3 + 1.2 * h1.y)
            col = ti.Vector([0.9, 0.95, 1.0])
            if h1.z < 0.2:
                col = ti.Vector([0.5, 0.72, 1.0])  # Hot blue star
            elif h1.z > 0.8:
                col = ti.Vector([1.0, 0.65, 0.5])  # Cool amber star
            color += col * intensity
            
    # Scale 2: Bright, prominent stars (low density)
    grid2 = ti.floor(d * 90.0)
    h2 = hash3d(grid2)
    if h2.x > 0.994:
        star_dir = (grid2 + h2) / 90.0
        star_dir = star_dir.normalized()
        dot_val = d.dot(star_dir)
        if dot_val > 0.9982:
            size = (dot_val - 0.9982) / 0.0018
            intensity = ti.pow(size, 6.0) * (2.0 + 7.0 * h2.y)
            col = ti.Vector([1.0, 1.0, 1.0])
            if h2.z < 0.3:
                col = ti.Vector([0.42, 0.62, 1.0])
            elif h2.z > 0.7:
                col = ti.Vector([1.0, 0.55, 0.32])
            color += col * intensity
            
    return color

@ti.func
def aces_tonemap(x):
    """Applies filmic ACES tone mapping to raw HDR colors for premium visual output."""
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    return ti.max(0.0, ti.min(1.0, (x*(a*x+b))/(x*(c*x+d)+e)))

# ==========================================
# MAIN VOLUMETRIC RENDERING KERNELS
# ==========================================

@ti.kernel
def raytrace_black_hole(
    cam_pos: ti.types.vector(3, ti.f32),
    cam_fwd: ti.types.vector(3, ti.f32),
    cam_right: ti.types.vector(3, ti.f32),
    cam_up: ti.types.vector(3, ti.f32),
    fov_scale: ti.f32
):
    """Performs backward geodesic raymarching with 3D volumetric accretion disk integration."""
    M = M_field[None]
    a = a_field[None]
    r_horizon = M + ti.sqrt(ti.max(0.0, M*M - a*a))
    r_in = calc_r_isco_ti(M, a)
    r_out = 16.0 * M
    
    for px, py in hdr_buffer:
        # Screen space coordinates normalized
        u = (2.0 * (px + 0.5) / res_w - 1.0) * aspect / fov_scale
        v = (2.0 * (py + 0.5) / res_h - 1.0) / fov_scale
        
        # Camera ray setup
        ray_dir = (cam_fwd + u * cam_right + v * cam_up).normalized()
        pos = cam_pos
        p = ray_dir  # Ray momentum
        
        accum_color = ti.Vector([0.0, 0.0, 0.0])
        transmit = 1.0
        
        steps = 0
        max_steps = max_steps_field[None]
        base_step = 0.28
        
        escaped = False
        absorbed = False
        
        while steps < max_steps and transmit > 0.015:
            r_val = pos.norm()
            
            # Horizon check (singularity capture)
            if r_val < 1.008 * r_horizon:
                absorbed = True
                break
                
            # Boundary check (escaped to infinity)
            if r_val > 45.0:
                escaped = True
                break
                
            # Adaptive step size: ultra-high integration precision near the horizon
            h = base_step * ti.max(0.015, ti.min(1.0, r_val / 9.0))
            
            pos_next, p_next = step_geodesic_rk4(pos, p, M, a, h)
            
            # 3D Volumetric Accretion Disk Integration
            if r_in < r_val < r_out:
                # Flared disk height geometry (thickens at larger radii)
                h_disk = 0.042 * r_val
                z_factor = ti.exp(-pos.z * pos.z / (2.0 * h_disk * h_disk + 1e-4))
                
                # Density profiles: denser near the event horizon
                r_factor = ti.pow(r_in / r_val, 1.25)
                
                # Circular Keplerian angular velocity
                omega = ti.sqrt(M) / (r_val * ti.sqrt(r_val) + a * ti.sqrt(M) + 1e-4)
                
                # Procedural plasma turbulence (fBm-like rotation waves)
                phi = ti.atan2(pos.y, pos.x)
                rot = phi - omega * time_field[None] * 2.0
                n1 = ti.sin(6.0 * rot + 3.0 * ti.log(r_val))
                n2 = ti.sin(12.0 * rot - 5.0 * ti.log(r_val))
                n3 = ti.sin(24.0 * rot + 8.0 * ti.log(r_val))
                noise = 0.35 + 0.65 * (0.6 * n1 + 0.3 * n2 + 0.1 * n3)
                
                # Combine factors for final local gas density
                step_density = z_factor * r_factor * noise * 0.48
                opacity = ti.min(0.99, step_density * h)
                
                if opacity > 1e-4:
                    # Relativistic local Doppler factors
                    v_disk = ti.Vector([-omega * pos.y, omega * pos.x, 0.0])
                    f_val = (2.0 * M * r_val * r_val) / (r_val**4 + a*a * pos.z * pos.z + 1e-5)
                    g_tt = -1.0 + f_val
                    redshift = ti.sqrt(ti.max(1e-5, -g_tt))
                    
                    # Aberration speed
                    v_speed = v_disk.norm()
                    sr_factor = ti.sqrt(ti.max(1e-5, 1.0 - v_speed*v_speed))
                    
                    # Doppler redshift + beaming factor
                    g = redshift * sr_factor / (1.0 + v_disk.dot(p.normalized()) + 1e-5)
                    
                    # Thermal gradient
                    T = 1.8 * ti.pow(r_in / r_val, 0.75)
                    T_obs = g * T
                    disk_color = get_blackbody_color(T_obs)
                    
                    intensity = ti.pow(g, 3.5) * disk_brightness[None]
                    
                    # Additive alpha blending through volume
                    accum_color += transmit * disk_color * intensity * opacity
                    transmit *= (1.0 - opacity)
                    
            # Volumetric gas halo/dust scattering near horizon
            dust_density = 0.012 * ti.exp(-ti.abs(pos.z) / (0.35 * r_val + 0.1)) / (r_val * r_val + 0.1)
            if dust_density > 1e-5:
                dust_temp = 0.75 * ti.pow(r_horizon / r_val, 0.5)
                dust_color = ti.Vector([0.95, 0.4, 0.12]) * get_blackbody_color(dust_temp)
                accum_color += transmit * dust_color * dust_density * h
                transmit *= ti.max(0.0, 1.0 - dust_density * h)
                
            pos = pos_next
            p = p_next
            steps += 1
            
        if escaped:
            # Sample lensed multi-scale background starfield
            accum_color += transmit * get_star_color(p.normalized())
        elif absorbed:
            accum_color += transmit * ti.Vector([0.0, 0.0, 0.0])
            
        hdr_buffer[px, py] = accum_color

# ==========================================
# INTERACTIVE PARTICLES & TRAILS
# ==========================================

@ti.func
def project_lensed_pos(p_pos, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect_val, D_cam, M):
    """Calculates screen NDC coordinate for a 3D coordinate point under point-mass lensing."""
    p_vec = p_pos - cam_pos
    df = p_vec.dot(cam_fwd)
    u_ndc, v_ndc = -10.0, -10.0
    visible = 0
    
    if df > 0.1:
        dr = p_vec.dot(cam_right)
        du = p_vec.dot(cam_up)
        
        u_rel = fov_scale * dr / df
        v_rel = fov_scale * du / df
        
        R_unlensed = ti.sqrt(u_rel**2 + v_rel**2 + 1e-6)
        u_dir = u_rel / R_unlensed
        v_dir = v_rel / R_unlensed
        
        theta_cam = ti.atan2(R_unlensed, fov_scale)
        cos_theta = p_pos.dot(cam_pos) / (p_pos.norm() * D_cam + 1e-4)
        
        S_lens = 0.5 * (1.0 - cos_theta)
        # Einstein ring radius approximation
        theta_E_sq = (4.0 * M * p_pos.norm()) / (D_cam * (df + 1e-3)) * S_lens
        
        theta_lensed = 0.5 * (theta_cam + ti.sqrt(theta_cam**2 + 4.0 * theta_E_sq))
        
        R_l = fov_scale * ti.tan(theta_lensed)
        u_ndc = 0.5 + (R_l * u_dir) / aspect_val
        v_ndc = 0.5 + (R_l * v_dir)
        visible = 1
        
    return ti.Vector([u_ndc, v_ndc]), visible

@ti.func
def draw_splash(px: ti.i32, py: ti.i32, col: ti.types.vector(3, ti.f32), p_type: ti.i32):
    """Draws particle splashes on the HDR frame buffer with custom styling/radii."""
    if p_type == 2:  # Star (glowy splash)
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                x, y = px + dx, py + dy
                if 0 <= x < res_w and 0 <= y < res_h:
                    factor = 1.0 if (dx == 0 and dy == 0) else 0.35
                    hdr_buffer[x, y] += col * factor
    elif p_type == 0:  # Planet (solid splash)
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                x, y = px + dx, py + dy
                if 0 <= x < res_w and 0 <= y < res_h:
                    if dx*dx + dy*dy <= 1:
                        factor = 1.0 if (dx == 0 and dy == 0) else 0.45
                        hdr_buffer[x, y] += col * factor
    else:  # Gas cloud (soft single pixel) or signal photon
        if 0 <= px < res_w and 0 <= py < res_h:
            hdr_buffer[px, py] += col * 0.9

@ti.kernel
def draw_particles_to_buffer(
    cam_pos: ti.types.vector(3, ti.f32),
    cam_fwd: ti.types.vector(3, ti.f32),
    cam_right: ti.types.vector(3, ti.f32),
    cam_up: ti.types.vector(3, ti.f32),
    fov_scale: ti.f32
):
    """Projects and renders all active simulation test particles and their trails."""
    M = M_field[None]
    D_cam = cam_pos.norm()
    
    for i in range(max_particles):
        if part_active[i] == 0:
            continue
            
        p_pos = part_pos[i]
        p_type = part_type[i]
        p_col = part_color[i]
        
        # Render the particle itself
        u_ndc, visible = project_lensed_pos(p_pos, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect, D_cam, M)
        if visible == 1 and 0.0 <= u_ndc.x <= 1.0 and 0.0 <= u_ndc.y <= 1.0:
            px = int(u_ndc.x * res_w)
            py = int(u_ndc.y * res_h)
            draw_splash(px, py, p_col, p_type)
            
        # Render trails
        if overlay_enabled[None] == 1 or p_type == 0:
            t_count = part_trail_count[i]
            for t_idx in range(t_count):
                t_pos = part_trail[i, t_idx]
                tu_ndc, t_vis = project_lensed_pos(t_pos, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect, D_cam, M)
                if t_vis == 1 and 0.0 <= tu_ndc.x <= 1.0 and 0.0 <= tu_ndc.y <= 1.0:
                    tpx = int(tu_ndc.x * res_w)
                    tpy = int(tu_ndc.y * res_h)
                    trail_opacity = 0.35 * (1.0 - t_idx / 16.0)
                    hdr_buffer[tpx, tpy] += p_col * trail_opacity

# ==========================================
# SCIENTIFIC OVERLAYS AND FRAME RESOLVE
# ==========================================

@ti.kernel
def draw_scientific_overlays(
    cam_pos: ti.types.vector(3, ti.f32),
    cam_fwd: ti.types.vector(3, ti.f32),
    cam_right: ti.types.vector(3, ti.f32),
    cam_up: ti.types.vector(3, ti.f32),
    fov_scale: ti.f32
):
    """Draws event horizon, photon sphere, and ISCO rings on the equatorial plane."""
    if overlay_enabled[None] == 1:
        M = M_field[None]
        a = a_field[None]
        r_hor = M + ti.sqrt(ti.max(0.0, M*M - a*a))
        r_ph = 3.0 * M
        r_isco = calc_r_isco_ti(M, a)
        
        D_cam = cam_pos.norm()
        
        for i in range(120):
            phi = 2.0 * math.pi * i / 120.0
            
            p_hor = ti.Vector([r_hor * ti.cos(phi), r_hor * ti.sin(phi), 0.0])
            p_ph = ti.Vector([r_ph * ti.cos(phi), r_ph * ti.sin(phi), 0.0])
            p_isco = ti.Vector([r_isco * ti.cos(phi), r_isco * ti.sin(phi), 0.0])
            
            # Event Horizon Overlay (Red)
            u_hor, v_hor = project_lensed_pos(p_hor, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect, D_cam, M)
            if v_hor == 1 and 0.0 <= u_hor.x <= 1.0 and 0.0 <= u_hor.y <= 1.0:
                hdr_buffer[int(u_hor.x * res_w), int(u_hor.y * res_h)] = ti.Vector([1.0, 0.15, 0.05]) * 4.0
                
            # Photon Sphere Overlay (Gold/Yellow)
            u_ph, v_ph = project_lensed_pos(p_ph, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect, D_cam, M)
            if v_ph == 1 and 0.0 <= u_ph.x <= 1.0 and 0.0 <= u_ph.y <= 1.0:
                hdr_buffer[int(u_ph.x * res_w), int(u_ph.y * res_h)] = ti.Vector([1.0, 0.72, 0.05]) * 3.0
                
            # ISCO Overlay (Cyan)
            u_isco, v_isco = project_lensed_pos(p_isco, cam_pos, cam_fwd, cam_right, cam_up, fov_scale, aspect, D_cam, M)
            if v_isco == 1 and 0.0 <= u_isco.x <= 1.0 and 0.0 <= u_isco.y <= 1.0:
                hdr_buffer[int(u_isco.x * res_w), int(u_isco.y * res_h)] = ti.Vector([0.05, 0.75, 1.0]) * 3.0

@ti.kernel
def resolve_frame():
    """Converts the raw HDR colors to ACES tonemapped 8-bit visual colors."""
    for x, y in pixels:
        hdr_col = hdr_buffer[x, y]
        
        if disco_mode[None] == 1:
            t = time_field[None] * 0.8
            r = hdr_col.x * (0.5 + 0.5 * ti.sin(t)) + hdr_col.y * (0.5 + 0.5 * ti.cos(t))
            g = hdr_col.y * (0.5 + 0.5 * ti.sin(t + 2.08)) + hdr_col.z * (0.5 + 0.5 * ti.cos(t + 2.08))
            b = hdr_col.z * (0.5 + 0.5 * ti.sin(t + 4.16)) + hdr_col.x * (0.5 + 0.5 * ti.cos(t + 4.16))
            hdr_col = ti.Vector([r, g, b])
            
        pixels[x, y] = aces_tonemap(hdr_col)

# ==========================================
# PHYSICS INTEGRATOR & SPONSER KERNELS
# ==========================================

@ti.kernel
def update_particles_kernel():
    """Evolves coordinates of active test particles under post-Newtonian gravity and frame-dragging."""
    M = M_field[None]
    a = a_field[None]
    dt_val = dt_field[None] * sim_speed[None]
    r_hor = M + ti.sqrt(ti.max(0.0, M*M - a*a))
    
    for i in range(max_particles):
        if part_active[i] == 0:
            continue
            
        x = part_pos[i]
        v = part_vel[i]
        r = x.norm()
        
        # Capture check (Event horizon absorption is final)
        if r < 1.01 * r_hor:
            part_active[i] = 0
            continue
            
        # Exceeded lifetime (useful for short-lived gas or signals)
        part_age[i] += dt_val
        if part_age[i] > part_max_age[i]:
            part_active[i] = 0
            continue
            
        # Post-Newtonian Schwarzschild Schwarzschild acceleration
        L = x.cross(v)
        L2 = L.norm_sqr()
        a_pn = - (G * M) / (r * r * r + 1e-5) * x * (1.0 + 3.0 * L2 / (r * r + 1e-5))
        
        # Kerr frame-dragging (Lense-Thirring effect gravitomagnetic force)
        a_spin = ti.Vector([0.0, 0.0, a])
        n_rad = x / (r + 1e-5)
        B_gm = (G * M) / (r * r * r + 1e-5) * (3.0 * a_spin.dot(n_rad) * n_rad - a_spin)
        a_drag = 2.0 * v.cross(B_gm)
        
        a_total = a_pn + a_drag
        
        # Viscous damping / gas drag for plasma simulation (spirals inward dynamically)
        v_next = ti.Vector([0.0, 0.0, 0.0])
        if part_type[i] == 1:
            v_next = (v + a_total * dt_val) * (1.0 - 0.018 * dt_val)
        else:
            v_next = v + a_total * dt_val
            
        # Speed limits for physical stability (c = 1.0 speed limit)
        v_speed = v_next.norm()
        if part_type[i] == 3:  # Massless photons must move strictly at speed of light
            v_next = v_next.normalized()
        else:
            if v_speed > 0.98:
                v_next = v_next * (0.98 / v_speed)
                
        x_next = x + v_next * dt_val
        
        # Update proper time for gravitational time dilation visualization
        f_val = (2.0 * M * r * r) / (r**4 + a*a*x.z*x.z + 1e-5)
        g_tt = -1.0 + f_val
        dilation = ti.sqrt(ti.max(1e-5, -g_tt - v_next.norm_sqr()))
        part_proper_time[i] += dt_val * dilation
        
        # Save trail coordinate history
        t_count = part_trail_count[i]
        if t_count < 16:
            part_trail[i, t_count] = x
            part_trail_count[i] = t_count + 1
        else:
            for j in range(15):
                part_trail[i, j] = part_trail[i, j+1]
            part_trail[i, 15] = x
            
        # Out of bounds boundary check
        if x_next.norm() > 80.0:
            part_active[i] = 0
            continue
            
        part_pos[i] = x_next
        part_vel[i] = v_next

@ti.func
def spawn_particle_func(
    p_pos: ti.types.vector(3, ti.f32),
    p_vel: ti.types.vector(3, ti.f32),
    p_type: ti.i32,
    p_col: ti.types.vector(3, ti.f32),
    max_age: ti.f32
):
    """Finds an inactive particle index slot and initializes the particle."""
    found = False
    for i in range(max_particles):
        if not found and part_active[i] == 0:
            part_pos[i] = p_pos
            part_vel[i] = p_vel
            part_color[i] = p_col
            part_type[i] = p_type
            part_active[i] = 1
            part_age[i] = 0.0
            part_max_age[i] = max_age
            part_proper_time[i] = 0.0
            part_last_emit[i] = 0.0
            part_trail_count[i] = 0
            found = True

@ti.kernel
def spawn_particle_kernel(
    p_pos: ti.types.vector(3, ti.f32),
    p_vel: ti.types.vector(3, ti.f32),
    p_type: ti.i32,
    p_col: ti.types.vector(3, ti.f32),
    max_age: ti.f32
):
    spawn_particle_func(p_pos, p_vel, p_type, p_col, max_age)

@ti.kernel
def clear_particles_kernel():
    """Deactivates all particles currently stored in fields."""
    for i in range(max_particles):
        part_active[i] = 0

@ti.kernel
def init_simulation_kernel():
    """Initializes 8,000 accretion disk particles in stable, circular Keplerian orbits."""
    M = M_field[None]
    a = a_field[None]
    r_in = calc_r_isco_ti(M, a)
    r_out = 16.0 * M
    
    for i in range(8000):
        # Dense square distribution inwards
        u = ti.random()
        r = r_in + (r_out - r_in) * (u * u)
        theta = ti.random() * 2.0 * math.pi
        z = (ti.random() - 0.5) * 0.075 * r  # Flared geometry
        
        part_pos[i] = ti.Vector([r * ti.cos(theta), r * ti.sin(theta), z])
        
        # Keplerian orbital velocity in Kerr spacetime
        omega = ti.sqrt(M) / (r * ti.sqrt(r) + a * ti.sqrt(M) + 1e-4)
        v_mag = omega * r
        
        # Perturbed circular tangent directions
        perturb = 0.035 * v_mag
        vx = -v_mag * ti.sin(theta) + (ti.random() - 0.5) * perturb
        vy = v_mag * ti.cos(theta) + (ti.random() - 0.5) * perturb
        vz = (ti.random() - 0.5) * perturb
        
        part_vel[i] = ti.Vector([vx, vy, vz])
        
        # Temperature color mapping
        T = 1.8 * ti.pow(r_in / r, 0.75)
        part_color[i] = get_blackbody_color(T)
        part_active[i] = 1
        part_type[i] = 1  # Type 1: Gas particles (subject to viscous friction)
        part_age[i] = 0.0
        part_max_age[i] = 10000.0  # Persistent accretion disk
        part_proper_time[i] = 0.0
        part_last_emit[i] = 0.0
        part_trail_count[i] = 0

# ==========================================
# PYTHON HOST CONTROLLER AND APP INITIALIZER
# ==========================================

def get_mouse_world_plane(mx, my, cam_pos, cam_fwd, cam_right, cam_up, fov_scale):
    """Projects cursor coordinate to intersecting position on z = 0 equatorial plane."""
    rx = (2.0 * mx - 1.0) * aspect / fov_scale
    ry = (2.0 * my - 1.0) / fov_scale
    d_ray = cam_fwd + rx * cam_right + ry * cam_up
    d_ray = d_ray / np.linalg.norm(d_ray)
    
    if abs(d_ray[2]) > 1e-4:
        t = -cam_pos[2] / d_ray[2]
        if t > 0:
            return cam_pos + t * d_ray
    return None

def spawn_planet(spawn_pos):
    """Spawns a single planet in stable circular Keplerian orbit."""
    r = np.linalg.norm(spawn_pos)
    if r < 1.5: return
    v_mag = math.sqrt(G * M_field[None] / r)
    v_dir = np.array([-spawn_pos[1], spawn_pos[0], 0.0])
    v_dir = v_dir / np.linalg.norm(v_dir)
    spawn_particle_kernel(
        ti.Vector(spawn_pos),
        ti.Vector(v_dir * v_mag),
        0,
        ti.Vector([0.08, 0.95, 0.65]),
        10000.0
    )

def spawn_gas_cloud(spawn_pos):
    """Spawns a dense cluster of viscous particles to show tidal disruption forces."""
    r_c = np.linalg.norm(spawn_pos)
    if r_c < 1.5: return
    
    # Spawn 120 micro gas particles in a dense local cloud for fluid visual flow
    for _ in range(120):
        angle = np.random.uniform(0, 2 * math.pi)
        dist = np.random.uniform(0, 0.45)
        offset = np.array([math.cos(angle)*dist, math.sin(angle)*dist, np.random.uniform(-0.06, 0.06)])
        p_pos = spawn_pos + offset
        
        r = np.linalg.norm(p_pos)
        v_mag = math.sqrt(G * M_field[None] / r) * np.random.uniform(0.97, 1.03)
        v_dir = np.array([-p_pos[1], p_pos[0], 0.0])
        v_dir = v_dir / np.linalg.norm(v_dir)
        v_dir[2] = np.random.uniform(-0.04, 0.04)
        v_dir = v_dir / np.linalg.norm(v_dir)
        
        col = ti.Vector([1.0, np.random.uniform(0.35, 0.68), 0.08])
        spawn_particle_kernel(
            ti.Vector(p_pos),
            ti.Vector(v_dir * v_mag),
            1,
            col,
            85.0
        )

def spawn_star(spawn_pos):
    """Spawns a heavy stellar particle orbiting the black hole."""
    r = np.linalg.norm(spawn_pos)
    if r < 1.5: return
    v_mag = math.sqrt(G * M_field[None] / r)
    v_dir = np.array([-spawn_pos[1], spawn_pos[0], 0.0])
    v_dir = v_dir / np.linalg.norm(v_dir)
    spawn_particle_kernel(
        ti.Vector(spawn_pos),
        ti.Vector(v_dir * v_mag),
        2,
        ti.Vector([0.35, 0.72, 1.0]),
        10000.0
    )

def handle_proper_time_emissions():
    """Spawns light pulses (type 3) in all directions when orbiting planets tick proper time."""
    spawn_photons_from_proper_time_kernel()

@ti.kernel
def spawn_photons_from_proper_time_kernel():
    """Spawns light pulses (type 3) in all directions when orbiting planets tick proper time."""
    M = M_field[None]
    for i in range(max_particles):
        if part_active[i] == 1 and part_type[i] == 0:  # Planet active
            pt = part_proper_time[i]
            last_em = part_last_emit[i]
            if pt - last_em > 1.8:
                part_last_emit[i] = pt
                
                # Emit 8 photon signal particles in a circle
                pos = part_pos[i]
                for j in range(8):
                    ang = 2.0 * math.pi * j / 8.0
                    vel_dir = ti.Vector([ti.cos(ang), ti.sin(ang), 0.0])
                    p_vel = vel_dir.normalized()
                    spawn_particle_func(pos, p_vel, 3, ti.Vector([0.2, 0.85, 1.0]) * 0.95, 12.0)

def main():
    # Setup window and canvas
    width, height = 1280, 800
    window = ti.ui.Window("Einstein's Horizon - Kerr Black Hole Raytracer", res=(width, height), vsync=True)
    canvas = window.get_canvas()
    
    # 6DoF Camera Variables
    cam_pos = np.array([0.0, -18.0, 4.5], dtype=np.float32)
    pitch = -0.22      # Pitch rotation
    yaw = 1.57         # Yaw rotation
    fov_scale = 1.6
    
    # Auto-orbit configuration variables
    orbit_mode = True
    cam_dist = 22.0
    cam_elevation = 0.25
    cam_azimuth = 0.0
    
    # Interactive variables
    paused = False
    dragging = False
    last_mx, last_my = 0.0, 0.0
    
    # Default Black Hole configuration variables for GUI
    M_val = 1.0
    a_val = 0.85
    disk_brightness_val = 1.5
    quality_steps = 90
    sim_speed_val = 1.0
    overlay_enabled_val = 1
    disco_val = 0
    
    # Initialize fields and disk particles
    init_simulation_kernel()
    
    # Print controls details to console
    print("\n" + "="*50)
    print("      CINEMATIC KERR BLACK HOLE SIMULATION")
    print("="*50)
    print("PHYSICS FEATURES:")
    print(" - Kerr Metric Raytracer in Kerr-Schild coordinates (horizon-penetrating).")
    print(" - Relativistic Doppler Beaming shifts disk color temperature and intensity.")
    print(" - Real-time Einstein Rings & light bending geometry.")
    print(" - Stable orbits, accretion decay, and tidal disruption.")
    print(" - Gravitational Time Dilation signal pulses emit at constant proper time.")
    print("-"*50)
    print("CONTROLS:")
    print("  [SPACE]        : Pause / Resume simulation")
    print("  [UP ARROW]     : Increase simulation speed")
    print("  [DOWN ARROW]   : Decrease simulation speed")
    print("  [W] / [S]      : Fly Forward / Backward (or Orbit Zoom)")
    print("  [A] / [D]      : Strafe Left / Right")
    print("  [Q] / [E]      : Fly Up / Down")
    print("  [R]            : Reset black hole and particles")
    print("  [P] + MouseClk : Spawn planet in stable circular orbit")
    print("  [G] + MouseClk : Spawn gas cloud (Observe TIDAL DISRUPTION)")
    print("  [S] + MouseClk : Spawn stellar mass star")
    print("  [C]            : Clear all spawned test particles")
    print("  [RIGHT-CLICK]  : Drag mouse to look around / steer flight camera")
    print("="*50 + "\n")
    
    # Start loop
    while window.running:
        # Update dynamic constants from local GUI controls
        M_field[None] = M_val
        a_field[None] = a_val
        disk_brightness[None] = disk_brightness_val
        max_steps_field[None] = quality_steps
        sim_speed[None] = sim_speed_val
        overlay_enabled[None] = overlay_enabled_val
        disco_mode[None] = disco_val
        
        # 1. Handle keyboard triggers
        if window.get_event(ti.ui.PRESS):
            ev = window.event
            if ev.key == ti.ui.SPACE:
                paused = not paused
                print(f"Simulation {'PAUSED' if paused else 'RESUMED'}.")
            elif ev.key == 'r':
                clear_particles_kernel()
                init_simulation_kernel()
                M_val = 1.0
                a_val = 0.85
                disk_brightness_val = 1.5
                orbit_mode = True
                cam_dist = 22.0
                cam_elevation = 0.25
                cam_azimuth = 0.0
                print("Simulation reset.")
            elif ev.key == 'c':
                clear_particles_kernel()
                print("Particles cleared.")
            elif ev.key == ti.ui.UP:
                sim_speed_val = min(3.0, sim_speed_val + 0.25)
                print(f"Sim speed increased to: {sim_speed_val:.2f}")
            elif ev.key == ti.ui.DOWN:
                sim_speed_val = max(0.0, sim_speed_val - 0.25)
                print(f"Sim speed decreased to: {sim_speed_val:.2f}")
        
        # 2. Free Flight Camera movement or Auto-Orbiting
        # Compute Camera orientation vectors
        fx = math.cos(pitch) * math.cos(yaw)
        fy = math.cos(pitch) * math.sin(yaw)
        fz = math.sin(pitch)
        cam_fwd = np.array([fx, fy, fz], dtype=np.float32)
        cam_fwd = cam_fwd / np.linalg.norm(cam_fwd)
        
        cam_right = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float32)
        cam_right = cam_right / np.linalg.norm(cam_right)
        
        cam_up = np.cross(cam_right, cam_fwd)
        cam_up = cam_up / np.linalg.norm(cam_up)
        
        # Check movement inputs (which override auto-orbit mode)
        movement_key_pressed = False
        for key in ['w', 's', 'a', 'd', 'q', 'e']:
            if window.is_pressed(key):
                movement_key_pressed = True
                
        if movement_key_pressed or window.is_pressed(ti.ui.RMB):
            orbit_mode = False
            
        if orbit_mode:
            # Cinematic auto-orbit mode
            if not paused:
                cam_azimuth += 0.0016
            cz = cam_dist * math.sin(cam_elevation)
            c_proj = cam_dist * math.cos(cam_elevation)
            cx = c_proj * math.cos(cam_azimuth)
            cy = c_proj * math.sin(cam_azimuth)
            cam_pos = np.array([cx, cy, cz], dtype=np.float32)
            
            # Point camera direction at origin
            look_fwd = -cam_pos / np.linalg.norm(cam_pos)
            yaw = math.atan2(look_fwd[1], look_fwd[0])
            pitch = math.asin(look_fwd[2])
        else:
            # 6DoF Flight mode movement
            move_speed = 0.35 * sim_speed_val
            if window.is_pressed('w'):
                cam_pos += cam_fwd * move_speed
            if window.is_pressed('s'):
                cam_pos -= cam_fwd * move_speed
            if window.is_pressed('a'):
                cam_pos -= cam_right * move_speed
            if window.is_pressed('d'):
                cam_pos += cam_right * move_speed
            if window.is_pressed('q'):
                cam_pos += cam_up * move_speed
            if window.is_pressed('e'):
                cam_pos -= cam_up * move_speed
                
            # Pitch and yaw rotation steer with Mouse Drag
            if window.is_pressed(ti.ui.RMB):
                mx, my = window.get_cursor_pos()
                if not dragging:
                    last_mx, last_my = mx, my
                    dragging = True
                else:
                    yaw -= (mx - last_mx) * 3.5
                    pitch += (my - last_my) * 2.5
                    pitch = max(-1.42, min(1.42, pitch))
                    last_mx, last_my = mx, my
            else:
                dragging = False
                
        # 3. Interactive particle spawning with Mouse Click
        if window.is_pressed(ti.ui.LMB):
            mx, my = window.get_cursor_pos()
            world_pos = get_mouse_world_plane(mx, my, cam_pos, cam_fwd, cam_right, cam_up, fov_scale)
            if world_pos is not None:
                if window.is_pressed('p'):
                    spawn_planet(world_pos)
                elif window.is_pressed('g'):
                    spawn_gas_cloud(world_pos)
                elif window.is_pressed('s'):
                    spawn_star(world_pos)
                    
        # 4. Step Physics & proper time emissions
        if not paused:
            time_field[None] += dt_field[None] * sim_speed_val
            update_particles_kernel()
            handle_proper_time_emissions()
            
        # 5. Execute Volumetric Raytracing & Rendering pipeline on GPU
        raytrace_black_hole(
            ti.Vector(cam_pos),
            ti.Vector(cam_fwd),
            ti.Vector(cam_right),
            ti.Vector(cam_up),
            fov_scale
        )
        
        draw_particles_to_buffer(
            ti.Vector(cam_pos),
            ti.Vector(cam_fwd),
            ti.Vector(cam_right),
            ti.Vector(cam_up),
            fov_scale
        )
        
        draw_scientific_overlays(
            ti.Vector(cam_pos),
            ti.Vector(cam_fwd),
            ti.Vector(cam_right),
            ti.Vector(cam_up),
            fov_scale
        )
        
        resolve_frame()
        canvas.set_image(pixels)
        
        # 6. Render GUI panel with dynamic General Relativity readouts
        gui = window.get_gui()
        gui.begin("Einstein's Horizon", 0.02, 0.02, 0.32, 0.52)
        
        gui.text("PHYSICAL CONSTANTS:")
        M_val = gui.slider_float("Mass (M)", M_val, 0.2, 2.5)
        a_val = gui.slider_float("Spin (a)", a_val, -0.999, 0.999)
        disk_brightness_val = gui.slider_float("Disk Glow", disk_brightness_val, 0.1, 4.0)
        
        gui.text("FLIGHT & QUALITY SETTINGS:")
        orbit_mode = gui.checkbox("Cinematic Auto Orbit", orbit_mode)
        fov_scale = gui.slider_float("FOV Zoom", fov_scale, 0.5, 3.5)
        sim_speed_val = gui.slider_float("Time Flow", sim_speed_val, 0.0, 3.0)
        quality_steps = gui.slider_int("Lensing Steps", quality_steps, 20, 150)
        
        gui.text("OVERLAYS:")
        overlay_enabled_val = gui.checkbox("Show Horizons/ISCO", overlay_enabled_val)
        disco_val = gui.checkbox("Disco Mode", disco_val)
        
        # Dynamically evaluate local GR fields at observer position
        r_cam = np.linalg.norm(cam_pos)
        f_cam = (2.0 * M_val * r_cam**3) / (r_cam**4 + a_val**2 * cam_pos[2]**2 + 1e-5)
        time_dilation = 1.0 / math.sqrt(max(1e-5, 1.0 - f_cam))
        frame_dragging = (2.0 * a_val * M_val * r_cam) / (r_cam**4 + a_val**2 * cam_pos[2]**2 + 1e-5)
        potential = -G * M_val / r_cam
        
        # Calculate horizons for printouts
        r_hor = M_val + math.sqrt(max(0.0, M_val**2 - a_val**2))
        r_isco = 6.0 * M_val
        if abs(a_val) > 1e-4:
            sgn = 1.0 if a_val >= 0 else -1.0
            abs_a = min(abs(a_val), 0.999 * M_val)
            Z1 = 1.0 + (1.0 - abs_a**2 / M_val**2)**(1.0/3.0) * ((1.0 + abs_a / M_val)**(1.0/3.0) + (1.0 - abs_a / M_val)**(1.0/3.0))
            Z2 = math.sqrt(3.0 * abs_a**2 / M_val**2 + Z1**2)
            r_isco = M_val * (3.0 + Z2 - sgn * math.sqrt(max(0.0, (3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))))
            
        gui.text("LOCAL RELATIVITY METRICS:")
        gui.text(f"  Obs Distance: {r_cam:.2f} M")
        gui.text(f"  Grav. Potential: {potential:.4f} c^2")
        gui.text(f"  Time Dilation: {time_dilation:.4f}x")
        gui.text(f"  Frame Dragging Freq: {frame_dragging:.4f} rad/s")
        gui.text("CRITICAL BOUNDARIES:")
        gui.text(f"  Horizon r+: {r_hor:.3f} M")
        gui.text(f"  Photon sphere: {3.0 * M_val:.3f} M")
        gui.text(f"  ISCO Inner Edge: {r_isco:.3f} M")
        
        gui.end()
        
        window.show()

if __name__ == '__main__':
    main()
