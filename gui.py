import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


from main import RocketSim, RocketMotor, make_b4_thrust_curve


class RocketSimGUI:
    def __init__(self, master):
        self.master = master
        master.title("Rocket Flight Simulator")

        # Left side: input controls
        controls_frame = ttk.Frame(master, padding=10)
        controls_frame.grid(row=0, column=0, sticky="nsw")

        row = 0

        def add_labeled_entry(label, default):
            nonlocal row
            ttk.Label(controls_frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(default))
            entry = ttk.Entry(controls_frame, textvariable=var, width=10)
            entry.grid(row=row, column=1, sticky="w", pady=2)
            row += 1
            return var

        ttk.Label(controls_frame, text="Rocket parameters", font=("Helvetica", 10, "bold"))\
            .grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 5))
        row += 1

        self.mass_var = add_labeled_entry("Mass (kg):", 0.080)
        self.body_cd_var = add_labeled_entry("Body Cd:", 0.75)
        self.body_diam_var = add_labeled_entry("Body diameter (m):", 0.025)

        ttk.Label(controls_frame, text="Parachute parameters", font=("Helvetica", 10, "bold"))\
            .grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 5))
        row += 1

        self.chute_cd_var = add_labeled_entry("Chute Cd:", 1.5)
        self.chute_diam_var = add_labeled_entry("Chute diameter (m):", 0.25)

        ttk.Label(controls_frame, text="Motor parameters", font=("Helvetica", 10, "bold"))\
            .grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 5))
        row += 1

        self.total_impulse_var = add_labeled_entry("Total impulse (N·s):", 5.0)
        self.avg_thrust_var = add_labeled_entry("Average thrust (N):", 4.0)
        self.delay_var = add_labeled_entry("Delay (s):", 4.0)

        ttk.Label(controls_frame, text="Simulation", font=("Helvetica", 10, "bold"))\
            .grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 5))
        row += 1

        self.tmax_var = add_labeled_entry("Max time (s):", 25.0)

        # Thrust curve choice
        ttk.Label(controls_frame, text="Thrust model:").grid(row=row, column=0, sticky="w", pady=(10, 2))
        self.thrust_model_var = tk.StringVar(value="b4_curve")
        thrust_combo = ttk.Combobox(
            controls_frame,
            textvariable=self.thrust_model_var,
            values=("b4_curve", "flat_average"),
            state="readonly",
            width=12,
        )
        thrust_combo.grid(row=row, column=1, sticky="w", pady=(10, 2))
        row += 1

        # Run button
        run_button = ttk.Button(controls_frame, text="Run simulation", command=self.run_simulation)
        run_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 5))
        row += 1

        # Info label (apogee etc)
        self.info_label = ttk.Label(controls_frame, text="", justify="left")
        self.info_label.grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 0))

        # Right side: Matplotlib figures
        plot_frame = ttk.Frame(master, padding=10)
        plot_frame.grid(row=0, column=1, sticky="nsew")

        master.columnconfigure(1, weight=1)
        master.rowconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)

        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax_alt = self.fig.add_subplot(311)
        self.ax_vel = self.fig.add_subplot(312)
        self.ax_acc = self.fig.add_subplot(313)

        self.fig.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        # Run first sim with defaults
        self.run_simulation()

    # Helper functions

    def _get_float(self, var, name):
        try:
            return float(var.get())
        except ValueError:
            raise ValueError(f"Invalid value for {name!r}: {var.get()}")

    def run_simulation(self):
        try:
            mass = self._get_float(self.mass_var, "Mass")
            body_cd = self._get_float(self.body_cd_var, "Body Cd")
            body_diameter = self._get_float(self.body_diam_var, "Body diameter")
            chute_cd = self._get_float(self.chute_cd_var, "Chute Cd")
            chute_diameter = self._get_float(self.chute_diam_var, "Chute diameter")
            total_impulse = self._get_float(self.total_impulse_var, "Total impulse")
            avg_thrust = self._get_float(self.avg_thrust_var, "Average thrust")
            delay = self._get_float(self.delay_var, "Delay")
            t_max = self._get_float(self.tmax_var, "Max time")
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return

        if mass <= 0 or body_diameter <= 0 or chute_diameter <= 0 or t_max <= 0:
            messagebox.showerror("Input error", "Mass, diameters and max time must be > 0")
            return

        # Areas from diameters
        body_area = np.pi * (body_diameter / 2) ** 2
        chute_area = np.pi * (chute_diameter / 2) ** 2

        # Motor & thrust model
        thrust_model = self.thrust_model_var.get()
        if thrust_model == "b4_curve":
            thrust_times, thrust_values = make_b4_thrust_curve()
        else:
            thrust_times, thrust_values = None, None

        motor = RocketMotor(
            total_impulse=total_impulse,
            average_thrust=avg_thrust,
            delay=delay,
            thrust_times=thrust_times,
            thrust_values=thrust_values,
        )

        sim = RocketSim(
            mass=mass,
            body_cd=body_cd,
            body_area=body_area,
            chute_cd=chute_cd,
            chute_area=chute_area,
            motor=motor,
            t_max=t_max,
        )

        # Run simulation
        try:
            t, y, v = sim.run()
        except Exception as e:
            messagebox.showerror("Simulation error", f"Error running simulation:\n{e}")
            return

        a = sim.acceleration(t, y, v)

        # Basic stats
        apogee_idx = int(np.argmax(y))
        apogee_alt = float(y[apogee_idx])
        apogee_time = float(t[apogee_idx])
        burn_time = float(motor.burn_time)
        ejection_time = burn_time + motor.delay

        self.info_label.config(
            text=(
                f"Apogee: {apogee_alt:.1f} m at t = {apogee_time:.2f} s\n"
                f"Burn time: {burn_time:.2f} s\n"
                f"Ejection time: {ejection_time:.2f} s"
            )
        )

        # Update plots
        self.ax_alt.clear()
        self.ax_vel.clear()
        self.ax_acc.clear()

        # Altitude
        self.ax_alt.plot(t, y)
        self.ax_alt.set_ylabel("Altitude (m)")
        self.ax_alt.set_title("Rocket altitude vs time")
        self._draw_ejection_line(self.ax_alt, t, y, motor)

        # Velocity
        self.ax_vel.plot(t, v)
        self.ax_vel.set_ylabel("Velocity (m/s)")
        self.ax_vel.set_title("Rocket velocity vs time")
        self._draw_ejection_line(self.ax_vel, t, v, motor)

        # Acceleration
        self.ax_acc.plot(t, a)
        self.ax_acc.set_xlabel("Time (s)")
        self.ax_acc.set_ylabel("Acceleration (m/s²)")
        self.ax_acc.set_title("Rocket acceleration vs time")
        self._draw_ejection_line(self.ax_acc, t, a, motor)

        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    def _draw_ejection_line(self, ax, t, arr, motor: RocketMotor):
        burn_time = motor.burn_time
        ej_time = burn_time + motor.delay
        if ej_time < t[0] or ej_time > t[-1]:
            return
        ax.axvline(ej_time, linestyle="--", color="tab:blue")
        ymin, ymax = np.min(arr), np.max(arr)
        y_label = ymin + 0.8 * (ymax - ymin)
        ax.text(ej_time, y_label, "Ejection", rotation=90, va="center")


if __name__ == "__main__":
    root = tk.Tk()
    app = RocketSimGUI(root)
    root.mainloop()
