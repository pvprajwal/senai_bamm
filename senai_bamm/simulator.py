import numpy as np
import pybamm
import pandas as pd

class Simulator:
    def __init__(self, model, parameter_values=pybamm.ParameterValues("Chen2020"), controller_fn=(lambda state: {"current": 0.0}), total_steps=360):
        self.model = model
        self.param_vals = parameter_values
        self.controller_fn = controller_fn  
        self.total_steps = total_steps

        self.logged_times = []
        self.logged_voltages = []
        self.logged_currents = []
        self.target_profile = []
        self.logged_soc = []

        self.integral_error = 0.0
        self.previous_error = None
        self.step_count = 0

        self.sim = pybamm.Simulation(self.model, parameter_values=self.param_vals)

    def initialize(self, initial_current=0.0, dt=0.1):
        """Initialize simulation with a starting current and time step."""
        self.sim.step(dt=dt, inputs={"Current function [A]": initial_current})

    def step(self, current_value, dt=1.0):
        """Advance simulation by one step with given current."""
        try:
            self.sim.step(dt=dt, inputs={"Current function [A]": current_value})
        except pybamm.SolverError as e:
            print(f"Solver error with current {current_value:.2f}A: {e}")
            return False
        return True

    def get_state(self):
        sol = self.sim.solution
        return {
            "current": sol["Current [A]"].entries[-1],
            "voltage": sol["Terminal voltage [V]"].entries[-1],
            "SOC": sol["Discharge capacity [A.h]"].entries[-1],
            "time": sol["Time [s]"].entries[-1],
            "integral_error": self.integral_error,
            "previous_error": self.previous_error,
            "step_count": self.step_count
        }

    def log_step(self, current_value, last_voltage, step):
        sol = self.sim.solution
        self.logged_times.append(sol["Time [s]"].entries[-1])
        self.logged_voltages.append(last_voltage)
        self.logged_currents.append(current_value)
        self.logged_soc.append(sol["Discharge capacity [A.h]"].entries[-1])
        self.target_profile.append(np.linspace(4.0, 2.5, self.total_steps)[min(step, self.total_steps-1)])
        if step % 60 == 0 or step == self.total_steps - 1:
            print(f"Step {step:3d}: Time = {self.logged_times[-1]:.1f}s, Current = {current_value:.2f}A, Voltage = {last_voltage:.3f}V, SOC = {sol['Discharge capacity [A.h]'].entries[-1]:.4f}Ah")

    def run(self):
        self.initialize()
        sol = self.sim.solution
        last_voltage = sol["Terminal voltage [V]"].entries[-1]
        for step in range(self.total_steps):
            state = self.get_state()
            control = self.controller_fn(state)
            current_value = control.get("current", 0.0)
            voltage_value = control.get("voltage", last_voltage)
            self.integral_error = control.get("integral_error", self.integral_error)
            self.previous_error = control.get("previous_error", self.previous_error)
            self.step_count = control.get("step_count", self.step_count)
            print(f"DEBUG: step={step}, step_count={self.step_count}, current_value={current_value}")
            if not self.step(current_value):
                break
            sol = self.sim.solution
            last_voltage = sol["Terminal voltage [V]"].entries[-1]
            self.log_step(current_value, last_voltage, step)
            self.step_count += 1

    def get_results(self):
        sol = self.sim.solution
        return {
            "times": sol["Time [s]"].entries,
            "voltages": sol["Terminal voltage [V]"].entries,
            "currents": np.abs(sol["Current [A]"].entries),
            "soc": sol["Discharge capacity [A.h]"].entries,
            "logged_times": np.array(self.logged_times),
            "logged_voltages": np.array(self.logged_voltages),
            "logged_currents": np.array(self.logged_currents),
            "logged_soc": np.array(self.logged_soc),
            "target_profile": np.array(self.target_profile)
        }

    def plot_results(self):
        self.sim.plot(output_variables=[
            "Terminal voltage [V]",
            "Current [A]",
            "Discharge capacity [A.h]"
        ])
    
    def save_results(self, filename="simulation_results.parquet"):

        data = {
            "Time [s]": self.logged_times,
            "Voltage [V]": self.logged_voltages,
            "Current [A]": self.logged_currents,
            "Discharge Capacity [A.h]": self.logged_soc,
            "Target Voltage [V]": self.target_profile
        }

        df = pd.DataFrame(data)

        df.to_parquet(filename, index=False)
        print(f"Data successfully saved to {filename}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
