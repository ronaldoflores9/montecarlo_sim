import numpy as np
import matplotlib.pyplot as plt
import hashlib
from collections import deque

# ============================================================
# Seed Framework (campaign -> trial -> subsystem seeds)
# ============================================================

def _make_seed(*args) -> int:
    s = "_".join(str(a) for a in args)
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)  # 32-bit seed

class SeedManager:
    def __init__(self, campaign_seed: int):
        self.campaign_seed = int(campaign_seed)

    def trial(self, trial_id: int) -> int:
        return _make_seed(self.campaign_seed, trial_id)

    def sensor(self, trial_id: int, name: str) -> int:
        return _make_seed(self.campaign_seed, trial_id, name)

# ============================================================
# Monte Carlo "inputs" (per-trial uncertainty parameters)
# ============================================================

class MonteCarloInputs:
    """
    Generates per-trial uncertainty parameters (NOT just random noise samples).
    These are the seeded Monte Carlo INPUTS for each sensor.
    """
    def __init__(self, campaign_seed: int):
        self.campaign_seed = int(campaign_seed)

    def for_trial(self, trial_id: int) -> dict:
        rng = np.random.default_rng(_make_seed(self.campaign_seed, trial_id, "MC_INPUTS"))

        imu = {
            "fs": 200.0,

            "accel_noise_density": rng.uniform(1.5e-3, 6.0e-3),
            "gyro_noise_density":  np.deg2rad(rng.uniform(0.03, 0.20)),

            "accel_bias0": rng.normal(0.0, rng.uniform(0.03, 0.12), 3),
            "gyro_bias0":  rng.normal(0.0, np.deg2rad(rng.uniform(0.2, 3.0) / 3600.0), 3),

            "accel_bias_rw": rng.uniform(5e-5, 3e-4),
            "gyro_bias_rw":  np.deg2rad(rng.uniform(0.02, 0.20) / 3600.0),
        }

        # Speed parameters (kept)
        lidar = {
            "update_hz": 10.0,
            "sigma_range": float(rng.uniform(0.03, 0.15)),
            "dropout_p":  float(rng.uniform(0.02, 0.15)),
            "latency_s":  float(rng.uniform(0.02, 0.10)),
            "fan_deg":    float(rng.uniform(90.0, 140.0)),
            "rays":       41,
            "step_m":     1.0,
        }

        star = {
            "update_hz": float(rng.choice([1.0, 2.0, 5.0])),
            "sigma_arcsec": float(rng.uniform(5.0, 25.0)),
            "dropout_p": float(rng.uniform(0.05, 0.35)),
            "spin_limit_dps": float(rng.uniform(0.8, 2.5)),
            "latency_s": float(rng.uniform(0.05, 0.20)),
        }

        return {"imu": imu, "lidar": lidar, "star": star}

# ============================================================
# Quaternion utilities
# ============================================================

def q_normalize(q):
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([1.0, 0.0, 0.0, 0.0])

def q_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def integrate_quat(q_bw, omega_b, dt):
    omega_quat = np.array([0.0, omega_b[0], omega_b[1], omega_b[2]])
    q_dot = 0.5 * q_mul(q_bw, omega_quat)
    return q_normalize(q_bw + q_dot * dt)

def q_to_Rwb(q_bw):
    w, x, y, z = q_bw
    Rbw = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ])
    return Rbw.T

def small_angle_quat(dtheta):
    return q_normalize(np.array([1.0, 0.5*dtheta[0], 0.5*dtheta[1], 0.5*dtheta[2]]))

# ============================================================
# Terrain: Procedural Lunar Surface Heightmap (craters + roughness)
# ============================================================

class Terrain:
    """
    Deterministic terrain per trial from RNG.
    Height function: z = h(x,y)
    Units: meters
    """
    def __init__(self, rng, area_half_width=200.0, n_craters=18, n_bumps=20, rough_sigma=0.15):
        self.rng = rng
        self.area_half_width = float(area_half_width)
        self.n_craters = int(n_craters)
        self.n_bumps = int(n_bumps)
        self.rough_sigma = float(rough_sigma)

        self.slope = rng.normal(0.0, [0.002, 0.002])

        self.craters = []
        for _ in range(self.n_craters):
            cx = rng.uniform(-self.area_half_width, self.area_half_width)
            cy = rng.uniform(-self.area_half_width, self.area_half_width)
            R  = rng.uniform(6.0, 35.0)
            D  = rng.uniform(0.2, 0.12*R)
            rim = rng.uniform(0.05, 0.25)
            self.craters.append((cx, cy, R, D, rim))

        self.bumps = []
        for _ in range(self.n_bumps):
            bx = rng.uniform(-self.area_half_width, self.area_half_width)
            by = rng.uniform(-self.area_half_width, self.area_half_width)
            s  = rng.uniform(5.0, 20.0)
            a  = rng.normal(0.0, 0.25)
            self.bumps.append((bx, by, s, a))

        self.noise_grid_n = 64
        self.noise_grid = rng.normal(0.0, self.rough_sigma, (self.noise_grid_n, self.noise_grid_n))

    def _bilinear_noise(self, x, y):
        N = self.noise_grid_n
        u = (x / (2*self.area_half_width) + 0.5) * (N-1)
        v = (y / (2*self.area_half_width) + 0.5) * (N-1)
        u = np.clip(u, 0, N-1)
        v = np.clip(v, 0, N-1)

        i0 = int(np.floor(u)); j0 = int(np.floor(v))
        i1 = min(i0+1, N-1);  j1 = min(j0+1, N-1)
        fu = u - i0; fv = v - j0

        n00 = self.noise_grid[j0, i0]
        n10 = self.noise_grid[j0, i1]
        n01 = self.noise_grid[j1, i0]
        n11 = self.noise_grid[j1, i1]

        nx0 = n00*(1-fu) + n10*fu
        nx1 = n01*(1-fu) + n11*fu
        return nx0*(1-fv) + nx1*fv

    def height(self, x, y):
        h = self.slope[0]*x + self.slope[1]*y

        for (cx, cy, R, D, rim) in self.craters:
            dx = x - cx
            dy = y - cy
            r = np.sqrt(dx*dx + dy*dy)
            if r < R:
                h += -D * (1 - (r/R)**2)
                h += rim*D * np.exp(-((r - R)/(0.15*R))**2)

        for (bx, by, s, a) in self.bumps:
            dx = x - bx
            dy = y - by
            h += a * np.exp(-(dx*dx + dy*dy)/(2*s*s))

        h += self._bilinear_noise(x, y)
        return float(h)

# CHANGE (Terrain verify): quick stats to ensure terrain not crazy
def terrain_stats(terrain: Terrain, span=80.0, n=41):
    xs = np.linspace(-span, span, n)
    ys = np.linspace(-span, span, n)
    Z = np.array([[terrain.height(x, y) for x in xs] for y in ys], dtype=float)
    print(f"Terrain stats in +/-{span:.1f} m:")
    print(f"  min={Z.min():.3f} m, max={Z.max():.3f} m, std={Z.std():.3f} m")

# ============================================================
# Truth simulator (simple lunar point-mass + attitude)
# World frame: East, North, Up
# ============================================================

class TruthLunar:
    def __init__(self, rng, terrain: Terrain, g=1.62):
        self.rng = rng
        self.terrain = terrain
        self.g = float(g)

        self.p = np.array([0.0, 0.0, 250.0])
        self.v = np.array([0.0, 0.0, -15.0])
        self.q_bw = np.array([1.0, 0.0, 0.0, 0.0])
        self.omega_b = np.zeros(3)

        # Monte Carlo initial dispersions
        self.p += rng.normal(0.0, [8.0, 8.0, 12.0], 3)
        self.v += rng.normal(0.0, [1.2, 1.2, 2.0], 3)
        self.omega_b += rng.normal(0.0, np.deg2rad([0.5, 0.5, 1.0]), 3)

        self.acc_scale = 1.0 + rng.normal(0.0, 0.03)
        self.acc_noise = 0.06
        self.landed = False

        mis_deg = rng.normal(0.0, 0.35)
        axis = rng.normal(0.0, 1.0, 3)
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        ang = np.deg2rad(mis_deg)
        self.mis_q = q_normalize(np.array([np.cos(ang/2), *(np.sin(ang/2)*axis)]))

        self.tau = 0.15
        self.a_applied = np.zeros(3)

    def step(self, a_cmd_world, omega_cmd_body, dt):
        if self.landed:
            return np.array([0.0, 0.0, -self.g])

        self.omega_b = omega_cmd_body
        self.q_bw = integrate_quat(self.q_bw, self.omega_b, dt)

        a_cmd = self.acc_scale * a_cmd_world + self.rng.normal(0.0, self.acc_noise, 3)
        self.a_applied = self.a_applied + (a_cmd - self.a_applied) * (dt / max(self.tau, 1e-6))

        a_rot = q_mul(
            q_mul(self.mis_q, np.array([0.0, *self.a_applied])),
            np.array([self.mis_q[0], -self.mis_q[1], -self.mis_q[2], -self.mis_q[3]])
        )
        a_cmd_misaligned = a_rot[1:]

        a_grav = np.array([0.0, 0.0, -self.g])
        a_world = a_cmd_misaligned + a_grav

        self.v = self.v + a_world * dt
        self.p = self.p + self.v * dt

        z_ground = self.terrain.height(self.p[0], self.p[1])
        if self.p[2] <= z_ground:
            self.p[2] = z_ground
            if self.v[2] < 0.0:
                self.v[2] = 0.0
            self.landed = True

        return a_world

    def state(self):
        return {"p": self.p.copy(), "v": self.v.copy(), "q_bw": self.q_bw.copy(), "omega_b": self.omega_b.copy()}

# ============================================================
# Sensors
# ============================================================

class IMU:
    def __init__(self, rng, params: dict):
        self.rng = rng
        self.fs = float(params["fs"])
        self.dt = 1.0 / self.fs

        self.ba = np.array(params["accel_bias0"], dtype=float)
        self.bg = np.array(params["gyro_bias0"], dtype=float)

        # CHANGE (IMU realism): density -> per-sample sigma using Nyquist bandwidth
        self.accel_sigma = float(params["accel_noise_density"]) * np.sqrt(self.fs / 2.0)  # CHANGE
        self.gyro_sigma  = float(params["gyro_noise_density"])  * np.sqrt(self.fs / 2.0)  # CHANGE

        self.accel_bias_rw = float(params["accel_bias_rw"])
        self.gyro_bias_rw  = float(params["gyro_bias_rw"])

    def measure(self, truth, a_world_true, g_world):
        Rwb = q_to_Rwb(truth["q_bw"])
        omega_b = truth["omega_b"]
        f_b = Rwb @ (a_world_true - g_world)

        self.ba += self.rng.normal(0.0, self.accel_bias_rw*np.sqrt(self.dt), 3)
        self.bg += self.rng.normal(0.0, self.gyro_bias_rw*np.sqrt(self.dt), 3)

        accel_meas = f_b + self.ba + self.rng.normal(0.0, self.accel_sigma, 3)
        gyro_meas  = omega_b + self.bg + self.rng.normal(0.0, self.gyro_sigma, 3)
        return {"accel_b": accel_meas, "gyro_b": gyro_meas}

class LidarFan:
    def __init__(self, rng, terrain: Terrain, params: dict, max_range=600.0):
        self.rng = rng
        self.terrain = terrain

        self.update_hz = float(params["update_hz"])
        self.dt = 1.0 / self.update_hz
        self.sigma = float(params["sigma_range"])
        self.dropout_p = float(params["dropout_p"])
        self.latency_s = float(params["latency_s"])

        self.max_range = float(max_range)
        self.rays = int(params["rays"])
        self.fan_rad = np.deg2rad(float(params["fan_deg"]))
        self.step_m = float(params["step_m"])

        self._t_next = 0.0
        self._delay_queue = deque()
        self.angles = np.linspace(-self.fan_rad/2, self.fan_rad/2, self.rays)

    def _raycast_one(self, p_world, Rbw, theta):
        d_b = np.array([np.sin(theta), 0.0, -np.cos(theta)])
        d_w = Rbw @ d_b

        d_norm = np.linalg.norm(d_w)
        if d_norm < 1e-9:
            return np.nan
        d_w = d_w / d_norm

        # CHANGE (LiDAR sanity): ignore rays pointing upward (won't hit terrain)
        if d_w[2] >= -1e-6:  # CHANGE
            return np.nan

        max_steps = int(self.max_range / self.step_m) + 1
        s = 0.0

        # CHANGE (LiDAR accuracy): linear refinement when crossing terrain
        prev_s = 0.0
        prev_z = p_world[2] + d_w[2] * prev_s

        for _ in range(max_steps):
            x = p_world[0] + d_w[0] * s
            y = p_world[1] + d_w[1] * s
            z = p_world[2] + d_w[2] * s

            zt = self.terrain.height(x, y)
            if z <= zt:
                denom = (prev_z - z)
                if abs(denom) > 1e-9:
                    alpha = (prev_z - zt) / denom
                    alpha = np.clip(alpha, 0.0, 1.0)
                    return prev_s + alpha * (s - prev_s)
                return s

            prev_s = s
            prev_z = z
            s += self.step_m
            if s > self.max_range:
                break

        return np.nan

    def measure(self, truth, t):
        while self._delay_queue and (t - self._delay_queue[0][0]) >= self.latency_s:
            _, msg = self._delay_queue.popleft()
            return msg

        if t + 1e-12 < self._t_next:
            return None
        self._t_next = t + self.dt

        if self.rng.random() < self.dropout_p:
            msg = {"lidar_valid": False, "lidar_rays": self.rays, "lidar_min_m": np.nan, "lidar_mean_m": np.nan}
            self._delay_queue.append((t, msg))
            return None

        p = truth["p"]
        q_bw = truth["q_bw"]

        Rwb = q_to_Rwb(q_bw)
        Rbw = Rwb.T

        ranges = []
        for th in self.angles:
            r = self._raycast_one(p, Rbw, th)
            if np.isfinite(r) and r > 0.0:
                r_noisy = r + self.rng.normal(0.0, self.sigma)
                if r_noisy > 0.0:
                    ranges.append(r_noisy)

        min_valid_rays = max(5, int(0.15 * self.rays))
        if len(ranges) < min_valid_rays:
            msg = {"lidar_valid": False, "lidar_rays": self.rays, "lidar_min_m": np.nan, "lidar_mean_m": np.nan}
            self._delay_queue.append((t, msg))
            return None

        ranges = np.array(ranges, dtype=float)
        if len(ranges) == 0 or np.any(ranges <= 0) or np.any(ranges > self.max_range * 1.1):
            msg = {"lidar_valid": False, "lidar_rays": self.rays, "lidar_min_m": np.nan, "lidar_mean_m": np.nan}
            self._delay_queue.append((t, msg))
            return None

        msg = {
            "lidar_valid": True,
            "lidar_rays": len(ranges),
            "lidar_min_m": float(np.min(ranges)),
            "lidar_mean_m": float(np.mean(ranges)),
        }
        self._delay_queue.append((t, msg))
        return None

class StarTracker:
    def __init__(self, rng, params: dict):
        self.rng = rng
        self.update_hz = float(params["update_hz"])
        self.dt = 1.0 / self.update_hz

        self.sigma_rad = (float(params["sigma_arcsec"]) / 3600.0) * (np.pi/180.0)
        self.dropout_p = float(params["dropout_p"])
        self.spin_limit = np.deg2rad(float(params["spin_limit_dps"]))
        self.latency_s = float(params["latency_s"])

        self._t_next = 0.0
        self._delay_queue = deque()

        self.bias_quat = None
        self._init_bias()

    def _init_bias(self):
        bias_arcsec = self.rng.normal(0.0, 10.0)
        bias_rad = (bias_arcsec / 3600.0) * (np.pi/180.0)
        bias_axis = self.rng.normal(0.0, 1.0, 3)
        bias_axis = bias_axis / (np.linalg.norm(bias_axis) + 1e-12)
        ang = bias_rad
        self.bias_quat = q_normalize(np.array([np.cos(ang/2), *(np.sin(ang/2)*bias_axis)]))

    def measure(self, truth, t):
        while self._delay_queue and (t - self._delay_queue[0][0]) >= self.latency_s:
            _, msg = self._delay_queue.popleft()
            return msg

        if t + 1e-12 < self._t_next:
            return None
        self._t_next = t + self.dt

        omega_norm = np.linalg.norm(truth["omega_b"])
        if omega_norm > self.spin_limit:
            msg = {"st_valid": False, "q_bw_meas": None}
            self._delay_queue.append((t, msg))
            return None

        if self.rng.random() < self.dropout_p:
            msg = {"st_valid": False, "q_bw_meas": None}
            self._delay_queue.append((t, msg))
            return None

        # CHANGE (ST realism): noise inflation near spin limit
        rate = np.linalg.norm(truth["omega_b"])
        scale = 1.0 + 3.0 * np.clip(rate / (self.spin_limit + 1e-12), 0.0, 1.0)**2  # CHANGE

        dtheta = self.rng.normal(0.0, self.sigma_rad * scale, 3)  # CHANGE
        q_noise = small_angle_quat(dtheta)

        # CHANGE (ST realism): rare outlier solution
        if self.rng.random() < 0.01:  # CHANGE
            dtheta_big = self.rng.normal(0.0, 10.0 * self.sigma_rad, 3)
            q_noise = small_angle_quat(dtheta_big)

        q_with_bias = q_mul(truth["q_bw"], self.bias_quat)
        q_meas = q_mul(q_with_bias, q_noise)
        q_meas = q_normalize(q_meas)

        # CHANGE (ST realism): quaternion sign ambiguity (q and -q same attitude)
        if self.rng.random() < 0.10:  # CHANGE
            q_meas = -q_meas

        if not np.all(np.isfinite(q_meas)) or np.linalg.norm(q_meas) < 0.5:
            msg = {"st_valid": False, "q_bw_meas": None}
            self._delay_queue.append((t, msg))
            return None

        msg = {"st_valid": True, "q_bw_meas": q_meas}
        self._delay_queue.append((t, msg))
        return None

class SensorSuite:
    def __init__(self, imu, lidar, star, g=1.62):
        self.imu = imu
        self.lidar = lidar
        self.star = star
        self.g_world = np.array([0.0, 0.0, -float(g)])

    def measure_all(self, truth, a_world_true, t):
        pkt = {}
        pkt.update(self.imu.measure(truth, a_world_true, self.g_world))

        lid = self.lidar.measure(truth, t)
        if lid is not None:
            pkt.update(lid)

        st = self.star.measure(truth, t)
        if st is not None:
            pkt.update(st)

        return pkt

# ============================================================
# Flight software (SIL hook)
# ============================================================

class FlightSoftware:
    def __init__(self, rng):
        self.rng = rng
        self.target_xy = np.array([0.0, 0.0])

        self.p_est = np.zeros(3)
        self.v_est = np.zeros(3)
        self.q_est = np.array([1.0, 0.0, 0.0, 0.0])

        self.kp_xy = 0.05
        self.kd_xy = 0.22
        self.kp_z  = 0.65
        self.kd_z  = 1.55

        self.max_lat = 2.5
        self.max_up  = 5.0
        self.max_rate = np.deg2rad(8)

    def nav_update_demo(self, truth, pkt, dt):
        p_true = truth["p"]
        v_true = truth["v"]

        if pkt.get("lidar_valid", False):
            p_est = p_true + self.rng.normal(0.0, [2.0, 2.0, 0.6], 3)
            p_est[2] = p_true[2] + self.rng.normal(0.0, 0.5)
        else:
            p_est = p_true + self.rng.normal(0.0, [3.0, 3.0, 1.5], 3)

        v_est = v_true + self.rng.normal(0.0, [0.5, 0.5, 0.7], 3)

        if pkt.get("st_valid", False) and pkt.get("q_bw_meas") is not None:
            self.q_est = pkt["q_bw_meas"]

        self.p_est = p_est
        self.v_est = v_est

    def step(self, truth, pkt, dt):
        self.nav_update_demo(truth, pkt, dt)

        p = self.p_est
        v = self.v_est

        e_xy = self.target_xy - p[:2]
        a_xy = self.kp_xy * e_xy - self.kd_xy * v[:2]
        a_xy = np.clip(a_xy, -self.max_lat, self.max_lat)

        e_z = 0.0 - p[2]
        a_z = self.kp_z * e_z - self.kd_z * v[2]
        a_z = np.clip(a_z, -self.max_up, self.max_up)

        a_cmd_world = np.array([a_xy[0], a_xy[1], a_z])
        omega_cmd_body = np.clip(-0.5 * truth["omega_b"], -self.max_rate, self.max_rate)

        return a_cmd_world, omega_cmd_body

# ============================================================
# One trial + Monte Carlo
# ============================================================

def run_one_trial(trial_id: int, seeds: SeedManager,
                  dt=0.02, tmax=140.0, g_lunar=1.62, debug_print=False):
    rng_trial   = np.random.default_rng(seeds.trial(trial_id))
    rng_terrain = np.random.default_rng(seeds.sensor(trial_id, "TERRAIN"))
    rng_imu     = np.random.default_rng(seeds.sensor(trial_id, "IMU"))
    rng_lidar   = np.random.default_rng(seeds.sensor(trial_id, "LIDAR"))
    rng_star    = np.random.default_rng(seeds.sensor(trial_id, "STAR"))
    rng_fsw     = np.random.default_rng(seeds.sensor(trial_id, "FSW"))

    terrain = Terrain(
        rng_terrain,
        area_half_width=220.0,
        n_craters=8,
        n_bumps=8,
        rough_sigma=0.20
    )

    # CHANGE (Terrain verify): print terrain stats for trial 0 if debug enabled
    if debug_print and trial_id == 0:  # CHANGE
        terrain_stats(terrain, span=80.0, n=41)

    truth = TruthLunar(rng_trial, terrain=terrain, g=g_lunar)

    mcgen = MonteCarloInputs(seeds.campaign_seed)
    mc = mcgen.for_trial(trial_id)

    if debug_print and trial_id == 0:
        print("MC INPUTS (trial 0):")
        for name, params in mc.items():
            print(f"  {name}: {params}")

    imu = IMU(rng_imu, params=mc["imu"])
    lidar = LidarFan(rng_lidar, terrain=terrain, params=mc["lidar"], max_range=350.0)
    star = StarTracker(rng_star, params=mc["star"])

    sensors = SensorSuite(imu, lidar, star, g=g_lunar)
    fsw = FlightSoftware(rng_fsw)

    t = 0.0
    last_a_world = np.array([0.0, 0.0, -g_lunar])

    while t < tmax and not truth.landed:
        x = truth.state()
        pkt = sensors.measure_all(x, last_a_world, t)
        a_cmd_world, omega_cmd_body = fsw.step(x, pkt, dt)
        last_a_world = truth.step(a_cmd_world, omega_cmd_body, dt)
        t += dt

    p_final = truth.state()["p"]
    return truth.landed, p_final

def run_monte_carlo(N=50, campaign_seed=20250317, debug_print=False):
    seeds = SeedManager(campaign_seed)

    east = np.zeros(N)
    north = np.zeros(N)
    ok = np.zeros(N, dtype=bool)

    for i in range(N):
        landed, p_final = run_one_trial(trial_id=i, seeds=seeds, debug_print=debug_print)
        ok[i] = landed
        east[i] = p_final[0]
        north[i] = p_final[1]
        print(f"Trial {i+1}/{N} done")

    return ok, east, north

def summarize_dispersion(east, north, ok):
    # (optional robustness): filter successes
    east_ok = east[ok]
    north_ok = north[ok]
    r = np.sqrt(east_ok**2 + north_ok**2)
    avg_displacement = r.mean()

    print(f"Success rate: {ok.mean()*100:.1f}%")
    print(f"Mean (E,N): ({east_ok.mean():.2f}, {north_ok.mean():.2f}) m")
    print(f"Std  (E,N): ({east_ok.std():.2f}, {north_ok.std():.2f}) m")
    print(f"Average displacement: {avg_displacement:.2f} m")
    print(f"CEP50 (median radius): {np.median(r):.2f} m")
    print(f"95% radius: {np.quantile(r, 0.95):.2f} m")

def plot_scatter(east, north, ok, N):
    east_ok = east[ok]
    north_ok = north[ok]

    plt.figure(figsize=(9, 7))
    plt.scatter(east_ok, north_ok, s=18)
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True, alpha=0.25)
    plt.title(f"Lunar Landing Dispersion (N={N})")
    plt.xlabel("East position error (m)")
    plt.ylabel("North position error (m)")
    plt.show()

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    N = 100
    campaign_seed = 20250317
    ok, east, north = run_monte_carlo(N=N, campaign_seed=campaign_seed, debug_print=True)
    summarize_dispersion(east, north, ok)
    plot_scatter(east, north, ok, N)
    print("Done")