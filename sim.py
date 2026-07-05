import taichi as ti
import numpy as np
import math

# Initialize Taichi
try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Lower the particle count if it crawls.")

# ==========================================
# PHYSICS CONSTANTS & CONFIGURATION
# ==========================================
# We use GR natural units where G = 1, M = 1, and the speed of light c = 1.
# Under these units, the event horizon (Schwarzschild radius) rs is exactly 2.
G = 1.0          # Gravitational constant
M = 1.0          # Black hole mass
c = 1.0          # Speed of light
rs = 2.0 * G * M / (c**2) # Schwarzschild radius = 2.0

# Accretion Disk Dimensions
r_in = 3.0 * rs  # Innermost Stable Circular Orbit (ISCO) = 6.0. Orbits below this are unstable.
r_out = 22.0     # Outer edge of the accretion disk

# Viscosity & Accretion parameters
tau = 8.0        # Viscous relaxation time (friction drag pulling velocity to Keplerian flow)
T_max = 1.8      # Maximum temperature scale for color mapping

# Jet physics
v_jet = 0.75 * c # Relativistic jet ejection speed (75% speed of light)

# Particle Counts
num_disk = 50000
num_jets = 15000
num_stars = 5000
num_particles = num_disk + num_jets + num_stars

# Dynamic Simulation Parameters in Taichi Fields
dt = ti.field(dtype=ti.f32, shape=())
dt[None] = 0.02  # Initial time step size

jets_enabled = ti.field(dtype=ti.i32, shape=())
jets_enabled[None] = 1 # Enable relativistic jets by default

# ==========================================
# TAICHI FIELDS
# ==========================================
# 3D Physical State of Particles
pos = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
vel = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
color = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
temp = ti.field(dtype=ti.f32, shape=num_particles)
p_type = ti.field(dtype=ti.i32, shape=num_particles) # 0: Disk, 1: Jet, 2: Background Star
age = ti.field(dtype=ti.f32, shape=num_particles)

# 2D Projected Screen State (Each 3D particle produces a primary & secondary lensed image)
screen_pos = ti.Vector.field(2, dtype=ti.f32, shape=2 * num_particles)
screen_color = ti.Vector.field(3, dtype=ti.f32, shape=2 * num_particles)
screen_active = ti.field(dtype=ti.i32, shape=2 * num_particles)

# Single-element fields for rendering the event horizon shadow center
bh_center = ti.Vector.field(2, dtype=ti.f32, shape=1)
bh_color = ti.Vector.field(3, dtype=ti.f32, shape=1)

# Initialize Black Hole center screen fields
bh_center[0] = ti.Vector([0.5, 0.5])
bh_color[0] = ti.Vector([0.0, 0.0, 0.0])

# ==========================================
# MATH & VISUALIZATION HELPER FUNCTIONS
# ==========================================
@ti.func
def get_particle_color(type_: ti.i32, temp_val: ti.f32, age_val: ti.f32):
    """Maps physical temperature and age to a cinematic emission color palette."""
    col = ti.Vector([0.0, 0.0, 0.0])
    if type_ == 0:
        # Accretion Disk: Hot thermal blackbody approximation
        t = temp_val / T_max
        if t < 0.15:
            # Deep rust red
            col = ti.Vector([0.45, 0.04, 0.01]) * (t / 0.15) + ti.Vector([0.05, 0.0, 0.0])
        elif t < 0.45:
            # Golden orange
            frac = (t - 0.15) / 0.3
            col = ti.Vector([0.45, 0.04, 0.01]) * (1.0 - frac) + ti.Vector([0.95, 0.45, 0.08]) * frac
        elif t < 0.8:
            # Dazzling yellow-white
            frac = (t - 0.45) / 0.35
            col = ti.Vector([0.95, 0.45, 0.08]) * (1.0 - frac) + ti.Vector([1.0, 0.96, 0.85]) * frac
        else:
            # Electric cyan-blue
            frac = (t - 0.8) / 0.2
            col = ti.Vector([1.0, 0.96, 0.85]) * (1.0 - frac) + ti.Vector([0.25, 0.65, 1.0]) * frac
    elif type_ == 1:
        # Relativistic Polar Jets: Blue/cyan -> Neon Purple -> Fading Magenta
        life = age_val / 20.0
        if life < 0.25:
            frac = life / 0.25
            col = ti.Vector([1.0, 1.0, 1.0]) * (1.0 - frac) + ti.Vector([0.15, 0.85, 1.0]) * frac
        elif life < 0.7:
            frac = (life - 0.25) / 0.45
            col = ti.Vector([0.15, 0.85, 1.0]) * (1.0 - frac) + ti.Vector([0.65, 0.1, 0.95]) * frac
        else:
            frac = (life - 0.7) / 0.3
            col = ti.Vector([0.65, 0.1, 0.95]) * (1.0 - frac) * (1.0 - frac)
    else:
        # Background Stars: Deep blue-white, warm amber, and white
        # Star properties are seeded at setup using the temperature field as an index
        star_type = temp_val
        if star_type < 0.3:
            col = ti.Vector([0.4, 0.6, 1.0]) * 0.9 # Class O/B (Blue)
        elif star_type < 0.6:
            col = ti.Vector([1.0, 0.95, 0.9])     # Class F/G (White)
        else:
            col = ti.Vector([1.0, 0.7, 0.45]) * 0.8 # Class K/M (Amber)
    return col

@ti.func
def respawn_disk_particle(i: ti.i32):
    """Respawns a particle at a random radius in the accretion disk."""
    p_type[i] = 0
    u = ti.random()
    r = r_in + (r_out - r_in) * (u * u) # Square density profile (denser inwards)
    theta = ti.random() * 2.0 * math.pi
    z = (ti.random() - 0.5) * 0.12 * r # Thin flaring disk geometry
    
    pos[i] = ti.Vector([r * ti.cos(theta), r * ti.sin(theta), z])
    
    # Target velocity for circular Keplerian orbit in Paczynski-Wiita potential
    # vc = sqrt(G*M*r) / (r - rs)
    vc = ti.sqrt(G * M * r) / (r - rs + 1e-3)
    
    # Add minor random velocities for dynamic 3D puffiness
    perturb = 0.04 * vc
    vx = -vc * ti.sin(theta) + (ti.random() - 0.5) * perturb
    vy = vc * ti.cos(theta) + (ti.random() - 0.5) * perturb
    vz = (ti.random() - 0.5) * perturb
    
    vel[i] = ti.Vector([vx, vy, vz])
    temp[i] = T_max * ti.pow(r_in / r, 0.75) # Thermal temperature gradient
    age[i] = 0.0

@ti.func
def convert_to_jet(i: ti.i32):
    """Converts an infalling particle into a relativistic polar jet particle."""
    p_type[i] = 1
    # Eject from either the North (+) or South (-) magnetic pole
    z_sign = 1.0 if ti.random() < 0.5 else -1.0
    r_spawn = rs * 1.05
    theta = ti.random() * 2.0 * math.pi
    
    # Spawn in a narrow collimated nozzle
    pos[i] = ti.Vector([
        r_spawn * ti.cos(theta) * 0.08,
        r_spawn * ti.sin(theta) * 0.08,
        z_sign * r_spawn
    ])
    
    v_spread = 0.05 * v_jet
    vel[i] = ti.Vector([
        (ti.random() - 0.5) * v_spread,
        (ti.random() - 0.5) * v_spread,
        z_sign * v_jet * (0.85 + 0.15 * ti.random())
    ])
    temp[i] = T_max * 1.6
    age[i] = 0.0

# ==========================================
# SIMULATION INITIALIZATION KERNEL
# ==========================================
@ti.kernel
def init_simulation():
    # Initialize Accretion Disk Particles
    for i in range(num_disk):
        respawn_disk_particle(i)
        
    # Initialize Jet Particles (dormant at first)
    for i in range(num_disk, num_disk + num_jets):
        convert_to_jet(i)
        age[i] = ti.random() * 20.0 # Stagger ages to smooth flow
        
    # Initialize Background Stars
    for i in range(num_disk + num_jets, num_particles):
        p_type[i] = 2
        
        # Sample points uniformly on a far celestial sphere
        z_hemi = 2.0 * ti.random() - 1.0
        phi = 2.0 * math.pi * ti.random()
        r_star = 160.0
        r_xy = ti.sqrt(1.0 - z_hemi**2)
        
        pos[i] = ti.Vector([
            r_star * r_xy * ti.cos(phi),
            r_star * r_xy * ti.sin(phi),
            r_star * z_hemi
        ])
        vel[i] = ti.Vector([0.0, 0.0, 0.0])
        temp[i] = ti.random() # Used as star spectral classification index
        age[i] = 0.0

# ==========================================
# CORE PHYSICS STEP KERNEL
# ==========================================
@ti.kernel
def update_physics(mouse_active: ti.i32, mouse_pos_world: ti.types.vector(3, ti.f32)):
    dt_val = dt[None]
    
    for i in range(num_particles):
        p_t = p_type[i]
        if p_t == 2:
            # Stars are static on the sky sphere
            continue
            
        x = pos[i]
        v = vel[i]
        r = x.norm()
        
        # 1. Horizon Check (Absorption)
        if r < 1.04 * rs:
            if p_t == 0:
                respawn_disk_particle(i)
            else:
                convert_to_jet(i)
            continue
            
        # 2. Gravity Force (Paczynski-Wiita General Relativity potential)
        # a_grav = - GM / (r - rs)^2 * x / r
        a = - (G * M) / ((r - rs + 1e-3) ** 2) * (x / (r + 1e-3))
        
        # 3. Mouse Interaction (Localized black hole / passing star perturbation)
        if mouse_active == 1:
            diff = mouse_pos_world - x
            dist = diff.norm()
            if dist < 22.0:
                # Add strong pull to mouse coordinate
                a_mouse = 0.9 * G * M / (dist * dist + 0.1) * (diff / (dist + 1e-3))
                a += a_mouse
                
        # 4. Accretion Disk Shear & Viscosity
        if p_t == 0:
            phi_angle = ti.atan2(x.y, x.x)
            
            # Keplerian orbital velocity in PW potential
            vc = ti.sqrt(G * M * r) / (r - rs + 1e-3)
            vc_vec = ti.Vector([-vc * ti.sin(phi_angle), vc * ti.cos(phi_angle), 0.0])
            
            # Viscous damping pulls the particle's speed toward circular Keplerian flow
            a_visc = (vc_vec - v) / tau
            a += a_visc
            
            # Shear heating: Friction converts orbital energy to thermal energy
            visc_diss = (vc_vec - v).norm_sqr() / tau
            temp[i] = ti.max(0.1, ti.min(T_max * 1.5, temp[i] + 0.015 * visc_diss))
            
            # Radiative cooling relaxes temperature back to local equilibrium profile
            t_equil = T_max * ti.pow(r_in / r, 0.75)
            temp[i] += (t_equil - temp[i]) * 0.015
            
            # Relativistic Jet Spawning Check (particles close to the horizon can launch)
            if r < 1.7 * rs and jets_enabled[None] == 1:
                if ti.random() < 0.006: # Probability of magnetic redirection
                    convert_to_jet(i)
                    continue
                    
            # Out of bounds check
            if r > r_out * 1.4:
                respawn_disk_particle(i)
                continue
                
        # 5. Polar Jet Dynamics
        else:
            # Magnetic Collimation: faint pull back toward the rotation axis (Z-axis)
            r_xy = ti.sqrt(x.x**2 + x.y**2 + 1e-3)
            a_collim = -0.065 * v.norm() * ti.Vector([x.x, x.y, 0.0]) / r_xy
            a += a_collim
            
            # Lifecycle decay
            age[i] += dt_val
            if age[i] > 20.0:
                respawn_disk_particle(i)
                continue
                
        # 6. Integration (Semi-implicit Euler)
        v_new = v + a * dt_val
        
        # Relativistic speed limit: nothing moves faster than light speed c
        v_speed = v_new.norm()
        if v_speed > 0.98 * c:
            v_new = v_new * (0.98 * c / v_speed)
            
        x_new = x + v_new * dt_val
        
        # Write state back
        pos[i] = x_new
        vel[i] = v_new

# ==========================================
# RELATIVISTIC LENSING PROJECTION KERNEL
# ==========================================
@ti.kernel
def project_lensing(
    cam_pos: ti.types.vector(3, ti.f32),
    cam_fwd: ti.types.vector(3, ti.f32),
    cam_right: ti.types.vector(3, ti.f32),
    cam_up: ti.types.vector(3, ti.f32),
    aspect: ti.f32,
    fov_scale: ti.f32
):
    for i in range(num_particles):
        x = pos[i]
        r = x.norm()
        
        # Vector from camera to particle
        p = x - cam_pos
        df = p.dot(cam_fwd)
        
        # Reset image rendering slots
        screen_active[2 * i] = 0
        screen_active[2 * i + 1] = 0
        
        # Only render if particle is in front of the camera plane
        if df > 0.1:
            dr = p.dot(cam_right)
            du = p.dot(cam_up)
            
            # Map perspective projection to normalized screen coordinates
            u_rel = fov_scale * dr / df
            v_rel = fov_scale * du / df
            
            R_unlensed = ti.sqrt(u_rel**2 + v_rel**2 + 1e-6)
            u_dir = u_rel / R_unlensed
            v_dir = v_rel / R_unlensed
            
            # Angular offset at the camera relative to target vector
            theta_cam = ti.atan2(R_unlensed, fov_scale)
            
            # Polar angle theta at the black hole relative to camera vector
            cos_theta = x.dot(cam_pos) / (r * cam_pos.norm() + 1e-4)
            theta = ti.acos(ti.max(-1.0, ti.min(1.0, cos_theta)))
            
            # Lensing Strength view factor (maximum behind black hole, zero in front)
            S_lens = 0.5 * (1.0 - cos_theta)
            
            # Angular Einstein Radius squared
            D_cam = cam_pos.norm()
            theta_E_sq = (2.0 * rs * r) / (D_cam * (df + 1e-3)) * S_lens
            theta_E = ti.sqrt(theta_E_sq + 1e-5)
            
            # Solve point-mass lensing equation: theta_l^2 - theta_c * theta_l - theta_E^2 = 0
            theta_lensed_1 = 0.5 * (theta_cam + ti.sqrt(theta_cam**2 + 4.0 * theta_E_sq)) # Primary
            theta_lensed_2 = 0.5 * (theta_cam - ti.sqrt(theta_cam**2 + 4.0 * theta_E_sq)) # Secondary (negative)
            
            # Base color computation
            base_col = get_particle_color(p_type[i], temp[i], age[i])
            
            # Gravitational Lensing Magnification / Brightness scale
            y = theta_cam / (theta_E + 1e-4)
            S_y = ti.sqrt(y**2 + 0.005)
            mag_common = (y**2 + 2.0) / (2.0 * S_y * ti.sqrt(y**2 + 4.0))
            
            mu1 = mag_common + 0.5
            mu1_clamped = ti.max(0.1, ti.min(4.0, mu1))
            
            mu2 = mag_common - 0.5
            mu2_clamped = ti.max(0.0, ti.min(3.0, mu2))
            
            # --- Primary Image ---
            R_l1 = fov_scale * ti.tan(theta_lensed_1)
            u_ndc_1 = 0.5 + (R_l1 * u_dir) / aspect
            v_ndc_1 = 0.5 + (R_l1 * v_dir)
            
            # Clip off-screen primary images
            if 0.0 <= u_ndc_1 <= 1.0 and 0.0 <= v_ndc_1 <= 1.0:
                screen_pos[2 * i] = ti.Vector([u_ndc_1, v_ndc_1])
                screen_color[2 * i] = base_col * mu1_clamped
                screen_active[2 * i] = 1
            else:
                screen_pos[2 * i] = ti.Vector([-10.0, -10.0])
                
            # --- Secondary Image ---
            # Secondary image is inverted (on the opposite side of the center)
            # and is only visible when lensing is significant
            if theta_E > 1e-3:
                R_l2 = fov_scale * ti.tan(theta_lensed_2)
                u_ndc_2 = 0.5 + (R_l2 * u_dir) / aspect
                v_ndc_2 = 0.5 + (R_l2 * v_dir)
                
                # Clip off-screen secondary images and prevent them from entering shadow
                if 0.0 <= u_ndc_2 <= 1.0 and 0.0 <= v_ndc_2 <= 1.0:
                    screen_pos[2 * i + 1] = ti.Vector([u_ndc_2, v_ndc_2])
                    # Give secondary images a relativistic color shift (blended red-shift)
                    screen_color[2 * i + 1] = base_col * mu2_clamped * ti.Vector([0.96, 0.85, 0.8])
                    screen_active[2 * i + 1] = 1
                else:
                    screen_pos[2 * i + 1] = ti.Vector([-10.0, -10.0])
            else:
                screen_pos[2 * i + 1] = ti.Vector([-10.0, -10.0])
        else:
            # Clip particles completely behind camera
            screen_pos[2 * i] = ti.Vector([-10.0, -10.0])
            screen_pos[2 * i + 1] = ti.Vector([-10.0, -10.0])


# ==========================================
# MAIN RUNTIME & INTERACTIVITY
# ==========================================
def main():
    # Setup window coordinates
    width, height = 1280, 800
    aspect = width / height
    
    # Print controls details to console
    print("\n" + "="*50)
    print("      RELATIVISTIC BLACK HOLE SIMULATION")
    print("="*50)
    print("PHYSICS ENGINES:")
    print(" - Paczynski-Wiita Potential models general relativity orbits.")
    print(" - Particle temperatures drive color based on T ~ r^-0.75.")
    print(" - Gravity bends light paths, producing primary & secondary lensed images.")
    print(" - Real-time Einstein Ring & black hole shadow (R = 2.6 rs) emergent.")
    print("-"*50)
    print("CONTROLS:")
    print("  [SPACE]      : Pause / Resume simulation")
    print("  [UP ARROW]   : Speed up time (increase dt)")
    print("  [DOWN ARROW] : Slow down time (decrease dt)")
    print("  [R]          : Reset all particles")
    print("  [J]          : Toggle relativistic polar jets")
    print("  [MOUSE DRAG] : Create a massive perturbation gravity well")
    print("="*50 + "\n")
    
    # Initialize Window
    window = ti.ui.Window("Einstein's Horizon - Black Hole Simulation", res=(width, height), vsync=True)
    canvas = window.get_canvas()
    
    # Initialize fields
    init_simulation()
    
    # Camera settings
    cam_dist = 18.0
    cam_elevation = 0.28   # Elevation angle in radians (slight tilt shows halo beautifully)
    cam_azimuth = 0.0      # Rotating angle around black hole
    fov_scale = 1.6        # Focal length scale / Zoom factor
    
    paused = False
    
    while window.running:
        # 1. Handle keyboard inputs
        if window.get_event(ti.ui.PRESS):
            ev = window.event
            if ev.key == ti.ui.SPACE:
                paused = not paused
                print(f"Simulation {'paused' if paused else 'resumed'}.")
            elif ev.key == ti.ui.UP:
                dt[None] = min(0.08, dt[None] + 0.005)
                print(f"Time-step increased: dt = {dt[None]:.3f}")
            elif ev.key == ti.ui.DOWN:
                dt[None] = max(0.002, dt[None] - 0.005)
                print(f"Time-step decreased: dt = {dt[None]:.3f}")
            elif ev.key == 'r':
                init_simulation()
                print("Simulation reset.")
            elif ev.key == 'j':
                jets_enabled[None] = 1 - jets_enabled[None]
                print(f"Relativistic Jets: {'ENABLED' if jets_enabled[None] == 1 else 'DISABLED'}")
        
        # 2. Camera math and world coordinates
        # Slowly orbit the camera to create a highly cinematic 3D parallax effect
        if not paused:
            cam_azimuth += 0.0025
            
        cz = cam_dist * math.sin(cam_elevation)
        c_proj = cam_dist * math.cos(cam_elevation)
        cx = c_proj * math.cos(cam_azimuth)
        cy = c_proj * math.sin(cam_azimuth)
        
        cam_pos = np.array([cx, cy, cz], dtype=np.float32)
        
        # Camera local vectors pointing at the black hole (0,0,0)
        cam_fwd = -cam_pos / np.linalg.norm(cam_pos)
        cam_right = np.cross(cam_fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        cam_right = cam_right / np.linalg.norm(cam_right)
        cam_up = np.cross(cam_right, cam_fwd)
        cam_up = cam_up / np.linalg.norm(cam_up)
        
        # 3. Handle Mouse interaction & Raycast
        mouse_active = 0
        mouse_pos_w = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        if window.is_pressed(ti.ui.LMB):
            cursor_pos = window.get_cursor_pos() # mx, my in [0, 1]
            mx, my = cursor_pos[0], cursor_pos[1]
            
            # Screen coordinates normalized to camera aspect and field of view
            rx = (2.0 * mx - 1.0) * aspect / fov_scale
            ry = (2.0 * my - 1.0) / fov_scale
            
            # Construct ray vector from camera
            d_ray = cam_fwd + rx * cam_right + ry * cam_up
            d_ray = d_ray / np.linalg.norm(d_ray)
            
            # Intersect ray with z = 0 plane of the accretion disk
            # cam_pos.z + t * d_ray.z = 0 => t = -cam_pos.z / d_ray.z
            t = -cam_pos[2] / (d_ray[2] + 1e-5)
            if t > 0:
                mouse_pos_w = cam_pos + t * d_ray
                mouse_active = 1
                
        # 4. Physics Updates (skipped if paused)
        if not paused:
            update_physics(mouse_active, ti.Vector(mouse_pos_w))
            
        # 5. Project 3D particles to lensed 2D screen positions
        project_lensing(
            ti.Vector(cam_pos),
            ti.Vector(cam_fwd),
            ti.Vector(cam_right),
            ti.Vector(cam_up),
            aspect,
            fov_scale
        )
        
        # 6. Render Frame
        # Clear screen with near-black color
        canvas.set_background_color((0.005, 0.005, 0.007))
        
        # Render lensed particles
        canvas.circles(screen_pos, radius=0.0016, per_vertex_color=screen_color)
        
        # Render central event horizon shadow
        # The shadow has an angular radius of 2.6 * rs / D
        shadow_radius_ndc = fov_scale * (2.6 * rs) / cam_dist
        canvas.circles(bh_center, radius=shadow_radius_ndc, per_vertex_color=bh_color)
        
        window.show()

if __name__ == '__main__':
    main()
