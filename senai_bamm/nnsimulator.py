import numpy as np
import pybamm

class NNSimulator:
    def __init__(self, model, parameter_values=None, controller_fn=None, tf_model=None, total_steps=360, dt_init=0.1, dt=1.0):
        self.model = model
        self.param_vals = parameter_values or pybamm.ParameterValues("Chen2020")
        self.controller_fn = controller_fn or (lambda state: {"current": 0.0})
        self.tf_model = tf_model
        self.total_steps = total_steps
        self.dt_init = dt_init
        self.dt = dt
        self.total_steps = total_steps

        self.logged_times = []
        self.logged_voltages = []
        self.logged_currents = []
        self.target_profile = []
        self.logged_soc = []

        self.integral_error = 0.0
        self.previous_error = None
        self.step_count = 0

        self.time = 0.0
        # state dict [V, SOC, Temp, I]
        self.state = None

        # prepare PyBaMM sim only for initial extraction
        self._pybamm_sim = pybamm.Simulation(self.model, parameter_values=self.param_vals)
        # self.sim = pybamm.Simulation(self.model, parameter_values=self.param_vals)

    def initialize(self, initial_current=0.0):
        """Run a short PyBaMM step to extract the initial state vector."""
        sol = self._pybamm_sim.step(dt=self.dt_init, inputs={"Current function [A]": initial_current})
        V = sol["Terminal voltage [V]"].entries[-1]
        soc = sol["Discharge capacity [A.h]"].entries[-1]
        T = sol["Volume-averaged cell temperature [K]"].entries[-1]
        I = initial_current
        self.state = np.array([V, soc, T, I], dtype=float)
        self.time = sol["Time [s]"].entries[-1]

    def run(self):
        """Run the full simulation: initialize then step through neural‐net predictions."""
        self.initialize()
        last_voltage = self.state[0]
        for step in range(self.total_steps):
            # 1) get control action
            state_dict = {
                "time": self.time,
                "voltage": self.state[0],
                "SOC": self.state[1],
                "temperature": self.state[2],
                "current": self.state[3],
            }
            control = self.controller_fn(state_dict)
            current = control.get("current", self.state[3])

            # 2) neural‐net forward: predict delta state
            y_in = self.state.reshape((1, -1)).astype(np.float32)
            delta = self.tf_model(y_in).numpy().reshape(-1)

            # 3) apply control: override delta for current entry if needed
            delta[3] = current - self.state[3]

            # 4) update state & time
            self.state = self.state + delta
            self.state[3] = current
            self.time += self.dt

            # 5) log
            self.logged_times.append(self.time)
            self.logged_voltages.append(self.state[0])
            self.logged_currents.append(current)
            self.logged_soc.append(self.state[1])
            target = np.linspace(4.0, 2.5, self.total_steps)[min(step, self.total_steps - 1)]
            self.target_profile.append(target)

            if step % 60 == 0 or step == self.total_steps - 1:
                print(f"Step {step:3d}: Time={self.time:.1f}s, Current={current:.2f}A, Voltage={self.state[0]:.3f}V, SOC={self.state[1]:.4f}Ah")

    def get_results(self):
        return {
            "times": np.array(self.logged_times),
            "voltages": np.array(self.logged_voltages),
            "currents": np.array(self.logged_currents),
            "soc": np.array(self.logged_soc),
            "target_profile": np.array(self.target_profile),
        }

    def plot_results(self):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
        axes[0].plot(self.logged_times, self.logged_voltages, label="Voltage")
        axes[0].plot(self.logged_times, self.target_profile, '--', label="Target")
        axes[0].set_ylabel("Voltage [V]")
        axes[0].legend()

        axes[1].plot(self.logged_times, self.logged_currents)
        axes[1].set_ylabel("Current [A]")

        axes[2].plot(self.logged_times, self.logged_soc)
        axes[2].set_ylabel("SOC [Ah]")
        axes[2].set_xlabel("Time [s]")

        plt.tight_layout()
        plt.show()
