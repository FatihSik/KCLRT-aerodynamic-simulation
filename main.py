import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# Physical constants

g = 9.81          # m/s^2  gravitational acceleration
rho_air = 1.225   # kg/m^3  air density at sea level



# Rocket motor with optional thrust curve

@dataclass
class RocketMotor:
    total_impulse: float          # Ns
    average_thrust: float         # N
    delay: float                  # s (burnout to ejection charge delay)
    thrust_times: Optional[np.ndarray] = None   # s
    thrust_values: Optional[np.ndarray] = None  # N

    @property
    def burn_time(self) -> float:
        """
        Burn time is either the length of the thrust curve or
        I_total / T_avg if no curve is provided by user - (can change for different rockets in the future).
        """
        if self.thrust_times is not None and len(self.thrust_times) > 0:
            return float(self.thrust_times[-1])
        return self.total_impulse / self.average_thrust

    def thrust(self, t: float) -> float:
        """
        Thrust at time t (s) - Uses interpolation if a curve exists,
        otherwise a simple top-hat average thrust
        """
        # Thrust curve provided
        if self.thrust_times is not None and self.thrust_values is not None:
            if t < 0.0 or t > self.burn_time:
                return 0.0
            # Linear interpolation between thrust points
            return float(np.interp(t, self.thrust_times, self.thrust_values))

        # Fallback: constant average thrust
        if 0.0 <= t <= self.burn_time:
            return self.average_thrust
        return 0.0



# Rocket simulation with parachute deployment

@dataclass
class RocketSim:
    mass: float            # kg, total mass
    body_cd: float         # drag coefficient during powered/coast flight
    body_area: float       # m^2, frontal area of rocket body
    chute_cd: float        # drag coefficient with parachute deployed
    chute_area: float      # m^2, reference area of parachute
    motor: RocketMotor
    t_max: float = 30.0    # max sim time

    # Internal Helpers

    def _drag_params(self, t: float) -> Tuple[float, float]:
        """
        Return (Cd, A) depending on whether parachute has deployed.
        Simple model - deployment exactly at ejection time.
        """
        ejection_time = self.motor.burn_time + self.motor.delay
        if t < ejection_time:
            return self.body_cd, self.body_area
        else:
            return self.chute_cd, self.chute_area

    def _deriv(self, t: float, state: np.ndarray) -> np.ndarray:
        """
        ODE system for vertical motion.
        state = [altitude y (m), velocity v (m/s)].
        Upwards is positive obviously
        """
        y, v = state

        T = self.motor.thrust(t)
        weight = self.mass * g
        cd, area = self._drag_params(t)

        # Drag always opposes motion
        drag = 0.5 * rho_air * cd * area * v * abs(v)

        # Net force upwards: T - weight - drag
        a = (T - weight - drag) / self.mass

        return np.array([v, a])

    # Event: stop when rocket hits the ground again (y = 0 going downwards)
    def _hit_ground_event(self, t: float, state: np.ndarray) -> float:
        y, v = state
        return y

    _hit_ground_event.terminal = True
    _hit_ground_event.direction = -1

    # Public API to grab

    def run(self, y0: float = 0.0, v0: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run the simulation and return:
        t (s), y (m), v (m/s)
        """
        sol = solve_ivp(
            fun=self._deriv,
            t_span=(0.0, self.t_max),
            y0=[y0, v0],
            events=self._hit_ground_event,
            max_step=0.02,
            dense_output=False,
        )

        t = sol.t
        y = sol.y[0]
        v = sol.y[1]
        return t, y, v

    def acceleration(self, t: np.ndarray, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Compute acceleration using the same physics as the ODE.
        """
        burn_time = self.motor.burn_time
        weight = self.mass * g

        # Thrust vector form
        if self.motor.thrust_times is not None and self.motor.thrust_values is not None:
            T = np.interp(
                np.clip(t, 0.0, burn_time),
                self.motor.thrust_times,
                self.motor.thrust_values,
            )
            T[(t < 0.0) | (t > burn_time)] = 0.0
        else:
            T = np.where((t >= 0.0) & (t <= burn_time), self.motor.average_thrust, 0.0)

        # Drag params (Cd and A) as a function of time
        ejection_time = burn_time + self.motor.delay
        body_mask = t < ejection_time
        chute_mask = ~body_mask # I don't know what value to use here

        Cd = np.where(body_mask, self.body_cd, self.chute_cd)
        A = np.where(body_mask, self.body_area, self.chute_area)

        drag = 0.5 * rho_air * Cd * A * v * np.abs(v)

        a = (T - weight - drag) / self.mass
        return a

    # Plotting

    def _plot_ejection_line(self, t, arr, label_y_pos=0.8):
        burn_time = self.motor.burn_time
        ej_time = burn_time + self.motor.delay
        if ej_time <= t[-1]:
            plt.axvline(ej_time, linestyle="--")
            # Choose a reasonable y for the label (works even if arr has negatives)
            ymax = np.max(arr)
            ymin = np.min(arr)
            y_label = ymin + label_y_pos * (ymax - ymin)
            plt.text(ej_time, y_label, "Ejection", rotation=90, va="center")

    def plot_displacement(self, t, y, show_ejection=True):
        plt.figure()
        plt.plot(t, y)
        plt.xlabel("Time (s)")
        plt.ylabel("Altitude (m)")
        plt.title("Rocket altitude vs time")
        if show_ejection:
            self._plot_ejection_line(t, y, label_y_pos=0.8)
        plt.grid(True)
        plt.tight_layout()

    def plot_velocity(self, t, v, show_ejection=True):
        plt.figure()
        plt.plot(t, v)
        plt.xlabel("Time (s)")
        plt.ylabel("Velocity (m/s)")
        plt.title("Rocket velocity vs time")
        if show_ejection:
            self._plot_ejection_line(t, v, label_y_pos=0.7)
        plt.grid(True)
        plt.tight_layout()

    def plot_acceleration(self, t, a, show_ejection=True):
        plt.figure()
        plt.plot(t, a)
        plt.xlabel("Time (s)")
        plt.ylabel("Acceleration (m/s²)")
        plt.title("Rocket acceleration vs time")
        if show_ejection:
            self._plot_ejection_line(t, a, label_y_pos=0.3)
        plt.grid(True)
        plt.tight_layout()

    def plot_all(self, t, y, v, a, show_ejection=True):
        self.plot_displacement(t, y, show_ejection)
        self.plot_velocity(t, v, show_ejection)
        self.plot_acceleration(t, a, show_ejection)
        plt.show()


# Helper - only approximates B4-4 thrust curve

def make_b4_thrust_curve():
    """
    Rough approximation of thrust curve for a B4 motor.
    Units: time in seconds, thrust in newtons
    """
    times = np.array([
        0.00, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80
    ])
    thrust = np.array([
        4.0,  8.0,  8.0,  7.0,  5.0,  4.0,  3.0,  1.5,  0.0
    ])
    return times, thrust


# Example.

if __name__ == "__main__":
    # rocket: ~80 g including motor
    mass = 0.080  # kg

    # Motor specs (rough B4-4)
    total_impulse = 5.0    # N·s
    average_thrust = 4.0   # N
    delay = 4.0            # s

    thrust_times, thrust_values = make_b4_thrust_curve()

    motor = RocketMotor(
        total_impulse=total_impulse,
        average_thrust=average_thrust,
        delay=delay,
        thrust_times=thrust_times,
        thrust_values=thrust_values,
    )

    # Rocket body geometry (25 mm body tube)
    body_diameter = 0.025  # m
    body_area = np.pi * (body_diameter / 2) ** 2
    body_cd = 0.75         # didn't have time to calc

    # Parachute parameters
    chute_diameter = 0.25      # 25 cm parachute
    chute_area = np.pi * (chute_diameter / 2) ** 2
    chute_cd = 1.5             # I think this are typical values (i think)

    sim = RocketSim(
        mass=mass,
        body_cd=body_cd,
        body_area=body_area,
        chute_cd=chute_cd,
        chute_area=chute_area,
        motor=motor,
        t_max=25.0,
    )

    # Run simulation
    t, y, v = sim.run()
    a = sim.acceleration(t, y, v)

    # Basic stats
    apogee_idx = np.argmax(y)
    print(f"Apogee: {y[apogee_idx]:.1f} m at t = {t[apogee_idx]:.2f} s")
    print(f"Burn time: {motor.burn_time:.2f} s")
    print(f"Ejection at t = {motor.burn_time + motor.delay:.2f} s")

    # Plots
    sim.plot_all(t, y, v, a)
