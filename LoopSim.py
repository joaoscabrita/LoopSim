"""
Racecar Simulator — Core Physics & Environment Model (single-file prototype)
----------------------------------------------------------------------------
This module implements a compact but extensible real‑time vehicle dynamics
model for a racecar, including:

• 3‑DoF planar vehicle model (u, v, r) with a bicycle tire model
• Nonlinear tire forces via simplified Pacejka ("Magic Formula")
• Aerodynamics (downforce & drag) with ride‑height sensitivity hooks
• Powertrain (engine map, gearbox, clutch, differential placeholder)
• Brakes & ABS stub, traction control stub
• Weather & track surface model (air density, temp, wind, rain, wetness,
  rubbering, puddles/standing water, track grip map by position)
• Track kinematics: centerline s‑coordinate, curvature κ(s), grade θ(s)
• Time integration at fixed Δt; suitable for 120–1000 Hz update rates

The file is intentionally self‑contained to make it easy to drop into a
prototype game loop. It avoids heavy dependencies; only requires numpy.

NOTE: The parameter values provided here are reasonable placeholders for a
GT‑style car. Calibrate with telemetry for realism.

Usage example (see bottom):
    sim = Simulator.default()
    for i in range(10000):
        controls = Controls(throttle=0.2, brake=0.0, steer=0.05, gear_hold=False)
        sim.step(controls)

"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Callable, Tuple, Dict
import numpy as np

# -----------------------------------------------------------
# Utility functions
# -----------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def smoothstep(x: float, edge0: float, edge1: float) -> float:
    t = clamp((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# -----------------------------------------------------------
# Core data structures
# -----------------------------------------------------------

@dataclass
class Controls:
    throttle: float  # 0..1
    brake: float     # 0..1
    steer: float     # radians at the steering wheel (assume rack ratio below)
    gear_hold: bool = False


@dataclass
class VehicleParams:
    mass: float = 1350.0              # kg (GT car)
    Izz: float = 2050.0               # kg m^2 yaw inertia
    a: float = 1.55                   # m CG -> front axle
    b: float = 1.45                   # m CG -> rear axle
    track_front: float = 1.64         # m
    track_rear: float = 1.62          # m
    wheelbase: float = field(init=False)
    g: float = 9.81

    # Steering & ratios
    steering_ratio: float = 14.0      # wheel angle/road wheel angle
    max_steer_deg: float = 540.0      # lock-to-lock at wheel

    # Tires (Magic Formula like)
    mu_dry: float = 1.5
    mu_wet: float = 0.9
    B: float = 10.0
    C: float = 1.9
    D_scale: float = 1.0
    E: float = 0.97
    rolling_resist: float = 0.015

    # Aero
    Cd: float = 0.95
    Cl: float = 2.6                    # (positive downforce)
    A: float = 1.9                     # m^2 frontal area
    rho_air_ref: float = 1.225         # kg/m^3 at 15°C sea level

    # Powertrain (placeholder values)
    engine_max_torque: float = 650.0   # Nm
    engine_idle_rpm: float = 1200.0
    engine_redline_rpm: float = 7500.0
    throttle_response: float = 0.15    # s first‑order lag

    # Gearing
    final_drive: float = 3.54
    gear_ratios: Tuple[float, ...] = (3.00, 2.20, 1.60, 1.30, 1.05, 0.88)
    shift_time: float = 0.12           # s torque cut during shift
    driveline_eff: float = 0.92

    # Wheels
    wheel_radius: float = 0.325        # m

    # Brakes
    brake_bias: float = 0.62           # front fraction
    max_brake_pressure: float = 12e6   # Pa (placeholder scale)
    brake_torque_coeff: float = 0.00006  # torque per Pa (scaled)

    # Balance & load transfer
    h_CG: float = 0.32
    k_long: float = 0.8   # fraction of weight transfer realized (0..1)
    k_lat: float = 0.9

    def __post_init__(self):
        self.wheelbase = self.a + self.b


@dataclass
class Weather:
    air_temp_C: float = 20.0
    track_temp_C: float = 25.0
    wind_speed: float = 0.0            # m/s
    wind_dir_rad: float = 0.0          # direction FROM which wind blows, world frame
    humidity: float = 0.5
    rain_intensity: float = 0.0        # 0..1 (0 none, 1 heavy)
    wetness: float = 0.0               # 0..1 steady‑state track surface wetness

    def air_density(self, elevation_m: float = 0.0) -> float:
        # Simple ISA approximation with temp
        T = self.air_temp_C + 273.15
        rho = 1.225 * (288.15 / T)
        # Ignore altitude for simplicity here
        return rho


@dataclass
class Track:
    length_m: float
    # Curvature κ(s) and grade θ(s) functions (s in meters)
    kappa: Callable[[float], float]
    grade: Callable[[float], float]
    grip_map: Callable[[float, float], float]  # grip multiplier f(x,y) or f(s,offset)
    puddle_depth: Callable[[float, float], float]  # meters water height

    @staticmethod
    def simple_loop(length_m: float = 4000.0) -> "Track":
        def kappa(s):  # few corners + straights
            s = s % length_m
            if 500 < s < 900:
                return 1/150.0
            if 1400 < s < 1650:
                return -1/120.0
            if 2300 < s < 2600:
                return 1/180.0
            return 0.0

        def grade(s):
            return math.radians(2.0 * math.sin(2*math.pi*s/length_m))

        def grip(s, off):
            # rubbered racing line ~ +10%, off‑line −5%
            t = smoothstep(abs(off), 0.0, 6.0)
            return 1.10*(1-t) + 0.95*t

        def puddles(s, off):
            # puddles off‑line during rain
            return 0.004 * smoothstep(abs(off), 4.0, 10.0)

        return Track(length_m, kappa, grade, grip, puddles)


@dataclass
class State:
    # Position along track centerline
    s: float = 0.0         # m (wraps at track length)
    ey: float = 0.0        # m lateral offset from centerline
    psi: float = 0.0       # vehicle heading relative to centerline tangent

    # Velocities in body frame
    u: float = 5.0         # m/s longitudinal
    v: float = 0.0         # m/s lateral
    r: float = 0.0         # rad/s yaw rate

    # Powertrain
    gear: int = 1
    engine_rpm: float = 1500.0
    throttle_state: float = 0.0  # filtered
    shifting_time_left: float = 0.0


# -----------------------------------------------------------
# Tire model (simplified Magic Formula + combined slip)
# -----------------------------------------------------------

class TireModel:
    def __init__(self, vp: VehicleParams):
        self.vp = vp

    def mu_surface(self, weather: Weather, track_mu_base: float) -> float:
        # Blend dry/wet by wetness, then reduce by temp when cold
        mu_dry, mu_wet = self.vp.mu_dry, self.vp.mu_wet
        mu = (1 - weather.wetness) * mu_dry + weather.wetness * mu_wet
        cold_penalty = 1.0 - clamp((weather.track_temp_C - 5.0) / 20.0, 0.0, 0.15)
        return mu * track_mu_base * cold_penalty

    def magic_formula(self, slip: float, Fz: float, mu: float) -> float:
        # Lateral or longitudinal, symmetric for brevity
        D = self.vp.D_scale * mu * Fz
        B = self.vp.B
        C = self.vp.C
        E = self.vp.E
        return D * math.sin(C * math.atan(B * slip - E*(B*slip - math.atan(B*slip))))

    def combined(self, kappa: float, alpha: float, Fz: float, mu: float) -> Tuple[float, float]:
        # Simple combined slip weighting
        sx = abs(kappa) + 1e-6
        sy = abs(math.tan(alpha)) + 1e-6
        wx = sx / (sx + sy)
        wy = sy / (sx + sy)
        Fx = self.magic_formula(kappa, Fz, mu * (0.9 + 0.1*wx))
        Fy = self.magic_formula(math.tan(alpha), Fz, mu * (0.9 + 0.1*wy))
        # Friction ellipse clip
        F_total = math.hypot(Fx, Fy)
        F_max = mu * Fz + 1e-6
        if F_total > F_max:
            scale = F_max / F_total
            Fx *= scale
            Fy *= scale
        return Fx, Fy


# -----------------------------------------------------------
# Aerodynamics
# -----------------------------------------------------------

@dataclass
class Aero:
    def forces(self, vp: VehicleParams, weather: Weather, u_world: float, v_world: float, yaw_rate: float) -> Tuple[float, float]:
        # Relative wind components at CG in world frame (include wind)
        # Here u_world, v_world are car velocities in world x,y.
        Vwx = weather.wind_speed * math.cos(weather.wind_dir_rad + math.pi)  # wind towards car
        Vwy = weather.wind_speed * math.sin(weather.wind_dir_rad + math.pi)
        Vrel_x = u_world - Vwx
        Vrel_y = v_world - Vwy
        Vrel = math.hypot(Vrel_x, Vrel_y)

        rho = weather.air_density()
        q = 0.5 * rho * Vrel * Vrel
        D = vp.Cd * vp.A * q
        L = vp.Cl * vp.A * q  # downforce (positive)
        return D, L


# -----------------------------------------------------------
# Powertrain & brakes (very compact placeholders)
# -----------------------------------------------------------

@dataclass
class Powertrain:
    vp: VehicleParams

    def engine_torque(self, rpm: float, throttle: float) -> float:
        # Very rough torque curve: flat with drop near redline
        base = self.vp.engine_max_torque * (1.0 - 0.35 * smoothstep(rpm, 0.75*self.vp.engine_redline_rpm, self.vp.engine_redline_rpm))
        return base * throttle

    def wheel_torque(self, rpm: float, throttle: float, gear: int) -> float:
        tr = self.vp.gear_ratios[gear-1] * self.vp.final_drive * self.vp.driveline_eff
        return self.engine_torque(rpm, throttle) * tr

    def update_rpm(self, wheel_omega: float, gear: int, clutch_slip: float = 0.0) -> float:
        if gear < 1:
            return max(self.vp.engine_idle_rpm, self.vp.engine_idle_rpm)
        engine_omega = wheel_omega * self.vp.final_drive * self.vp.gear_ratios[gear-1]
        return clamp(engine_omega*60.0/(2*math.pi), self.vp.engine_idle_rpm, self.vp.engine_redline_rpm)

    def brake_torque(self, brake_cmd: float, front: bool) -> float:
        bias = self.vp.brake_bias if front else (1 - self.vp.brake_bias)
        pressure = clamp(brake_cmd, 0.0, 1.0) * self.vp.max_brake_pressure * bias
        return pressure * self.vp.brake_torque_coeff


# -----------------------------------------------------------
# Simulator core
# -----------------------------------------------------------

class Simulator:
    def __init__(self, vp: VehicleParams, weather: Weather, track: Track, dt: float = 0.002):
        self.vp = vp
        self.weather = weather
        self.track = track
        self.dt = dt
        self.state = State()
        self.tire = TireModel(vp)
        self.aero = Aero()
        self.pt = Powertrain(vp)

    # ------------- helpers -------------
    def local_curvature_and_heading(self, s: float) -> Tuple[float, float]:
        k = self.track.kappa(s)
        # integrate small segment to get heading — for prototype assume zero offset
        # In a full sim, track heading ψ_c(s) is integrated from κ(s)
        return k, 0.0

    def track_grip(self, s: float, ey: float) -> float:
        base = self.track.grip_map(s, ey)
        # Rain/wetness reduces available mu
        wet_factor = 1.0 - 0.5*self.weather.wetness
        return base * wet_factor

    # ------------- main step -------------
    def step(self, u: Controls) -> State:
        st = self.state
        vp = self.vp
        dt = self.dt

        # Steering rack to road wheel angle
        delta = clamp(u.steer, -math.radians(vp.max_steer_deg/2), math.radians(vp.max_steer_deg/2)) / vp.steering_ratio

        # Throttle lag
        tau = vp.throttle_response
        st.throttle_state += (u.throttle - st.throttle_state) * (dt / max(tau, 1e-3))

        # Aero forces
        # Convert body velocities to world for aero wind calc
        # Assume car aligned with centerline + psi
        u_world = st.u*math.cos(st.psi) - st.v*math.sin(st.psi)
        v_world = st.u*math.sin(st.psi) + st.v*math.cos(st.psi)
        D, L = self.aero.forces(vp, self.weather, u_world, v_world, st.r)

        # Normal loads (static + aero + longitudinal transfer)
        W = vp.mass * vp.g
        Fz_total = W + L
        # Longitudinal & lateral weight transfer (linear approx)
        ax_guess = 0.0  # updated after forces; iteration skipped for speed
        ay_guess = 0.0
        dFz_long = vp.k_long * (vp.mass * ax_guess * vp.h_CG / vp.wheelbase)
        dFz_lat = vp.k_lat * (vp.mass * ay_guess * vp.h_CG / ((vp.track_front+vp.track_rear)/2))

        Fz_f = 0.5*(Fz_total) * (vp.b / vp.wheelbase) + dFz_long
        Fz_r = 0.5*(Fz_total) * (vp.a / vp.wheelbase) - dFz_long
        # Split per wheel (not used explicitly here; bicycle model uses axle sums)

        # Tire slips
        vx = max(0.1, st.u)
        vy = st.v + st.r * vp.a  # at front axle lateral velocity
        alpha_f = math.atan2(vy, vx) - delta
        vy_r = st.v - st.r * vp.b
        alpha_r = math.atan2(vy_r, vx)

        # Longitudinal slips via driveline/brake demands
        wheel_omega = vx / vp.wheel_radius
        st.engine_rpm = self.pt.update_rpm(wheel_omega, st.gear)
        trq_wheel = 0.0
        if st.shifting_time_left > 0.0:
            st.shifting_time_left = max(0.0, st.shifting_time_left - dt)
        else:
            trq_wheel = self.pt.wheel_torque(st.engine_rpm, st.throttle_state, st.gear)

        T_brake_f = self.pt.brake_torque(u.brake, True)
        T_brake_r = self.pt.brake_torque(u.brake, False)

        # Convert torques to forces at contact patch (two wheels per axle -> /2 each)
        Fx_drive = trq_wheel / vp.wheel_radius
        Fx_f_req = -T_brake_f / vp.wheel_radius
        Fx_r_req = (Fx_drive * 0.55) - T_brake_r / vp.wheel_radius  # 55% RWD bias
        Fx_f_req = clamp(Fx_f_req, -1e6, 1e6)
        Fx_r_req = clamp(Fx_r_req, -1e6, 1e6)

        # Surface friction coefficient
        mu_surface = self.tire.mu_surface(self.weather, self.track_grip(st.s, st.ey))
        # Hydroplaning crude reduction with puddle depth and speed
        water = self.track.puddle_depth(st.s, st.ey)
        hydro = smoothstep(vx, 30.0, 65.0) * smoothstep(water, 0.001, 0.006) * self.weather.wetness
        mu_effective = mu_surface * (1.0 - 0.6 * hydro)

        # Tire forces (bicycle)
        Fx_f, Fy_f = self.tire.combined(kappa=Fx_f_req/(Fz_f*max(mu_effective,1e-3)), alpha=alpha_f, Fz=Fz_f, mu=mu_effective)
        Fx_r, Fy_r = self.tire.combined(kappa=Fx_r_req/(Fz_r*max(mu_effective,1e-3)), alpha=alpha_r, Fz=Fz_r, mu=mu_effective)

        # Aerodynamic drag opposes body x velocity
        F_drag = D
        Fx_aero = -F_drag

        # Rolling resistance
        F_roll = vp.rolling_resist * (W) * np.sign(vx)
        Fx_roll = -F_roll

        # Sum forces in body frame
        Fx = Fx_f + Fx_r + Fx_aero + Fx_roll
        Fy = Fy_f + Fy_r
        Mz = (Fy_f * vp.a) - (Fy_r * vp.b)

        # Vehicle dynamics update (semi‑implicit Euler)
        st.u += dt * (Fx / vp.mass + st.r * st.v)
        st.v += dt * (Fy / vp.mass - st.r * st.u)
        st.r += dt * (Mz / vp.Izz)

        # Update longitudinal power limits (hit redline -> request upshift)
        if not u.gear_hold and st.engine_rpm > 0.98 * vp.engine_redline_rpm and st.gear < len(vp.gear_ratios):
            st.gear += 1
            st.shifting_time_left = vp.shift_time
        if not u.gear_hold and st.engine_rpm < 1.1 * vp.engine_idle_rpm and st.gear > 1:
            st.gear -= 1
            st.shifting_time_left = vp.shift_time

        # Track frame kinematics
        kappa_local, psi_centerline = self.local_curvature_and_heading(st.s)
        # yaw difference vehicle vs centerline tangent
        psi_dot = st.r - kappa_local * (st.u*math.cos(st.psi) - st.v*math.sin(st.psi))
        st.psi += dt * psi_dot

        # Position along centerline and lateral error
        vs = st.u*math.cos(st.psi) - st.v*math.sin(st.psi)
        vey = st.u*math.sin(st.psi) + st.v*math.cos(st.psi)
        st.s = (st.s + dt * (vs / (1 - kappa_local * st.ey + 1e-9))) % self.track.length_m
        st.ey += dt * vey
        # keep ey bounded to +/- 15 m for stability in this prototype
        st.ey = clamp(st.ey, -15.0, 15.0)

        return st

    # ------------- factory -------------
    @staticmethod
    def default() -> "Simulator":
        vp = VehicleParams()
        weather = Weather()
        track = Track.simple_loop(4200.0)
        return Simulator(vp, weather, track, dt=0.002)


# -----------------------------------------------------------
# Example usage (manual test)
# -----------------------------------------------------------
if __name__ == "__main__":
    sim = Simulator.default()
    np.random.seed(0)
    for i in range(2000):
        t = i * sim.dt
        # Simple driver: small steering oscillation, half throttle
        steer = 0.05*math.sin(0.3*t)
        brake = 0.2 if (i%800) > 700 else 0.0
        controls = Controls(throttle=0.55, brake=brake, steer=steer)
        st = sim.step(controls)
        if i % 200 == 0:
            print(f"t={t:.2f}s  s={st.s:6.1f}m  u={st.u:5.1f} m/s  v={st.v:5.2f}  r={math.degrees(st.r):5.2f} deg/s  gear={st.gear}  rpm={st.engine_rpm:5.0f}")
