# fixed_pybamm_nn_sim_full.py
import numpy as np
from tqdm import trange
import pybamm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# ---------------------------
# Utility: safe variable extraction from a PyBaMM solution
# ---------------------------
def _get_var_from_sol(sol, possible_names):
    """
    Try to extract a variable from a solution.higher-level `sol[...]` using a list of
    possible variable names. Returns float(value) or raises KeyError.
    """
    for name in possible_names:
        try:
            val = sol[name].entries[-1]
            return float(val)
        except Exception:
            continue
    raise KeyError(f"None of {possible_names} found in solution variables")

# ---------------------------
# Helper: advance simulation until desired SOC is reached (small CC steps)
# ---------------------------
def reach_soc(sim: pybamm.Simulation, target_soc: float, max_seconds=300.0, dt=0.5, current_step_amp=0.5, tol=1e-4):
    """
    Drive the given `sim` with small constant-current pulses until the measurable SOC (or
    discharge capacity) is close to target_soc (same units returned by model variable).
    Returns the final solution object.
    """
    # tiny step to initialize and read a baseline state
    sol = sim.step(dt=1e-3, inputs={"Current function [A]": 0.0})
    # try multiple variable names for SOC / capacity
    try:
        soc = _get_var_from_sol(sol, ["Discharge capacity [A.h]", "State of Charge"])
    except KeyError:
        # fallback: if we can't find either, raise; model is unexpected
        raise RuntimeError("Can't find a SOC variable in the model's outputs")

    if abs(soc - target_soc) <= tol:
        return sol

    direction = 1.0 if target_soc > soc else -1.0
    cc = float(direction * abs(current_step_amp))

    elapsed = 0.0
    while elapsed < max_seconds:
        sol = sim.step(dt=dt, inputs={"Current function [A]": cc})
        elapsed += dt
        soc = _get_var_from_sol(sol, ["Discharge capacity [A.h]", "State of Charge"])
        if (direction > 0 and soc >= target_soc - tol) or (direction < 0 and soc <= target_soc + tol):
            return sol
    # return last solution even if we timed out
    return sol

# ---------------------------
# Dataset generator (robust, reuses sim object)
# ---------------------------
def generate_dataset(model, parameter_values, N_samples=100, dt=1.0, max_attempts=1000):
    """
    Generate N_samples of (V, soc, T, I) as X and delta-state Y over dt using the given model.
    The generator will retry samples that produce solver errors and will clamp currents that would
    immediately trigger voltage limit events.
    """
    X = np.zeros((N_samples, 4), dtype=np.float32)
    Y = np.zeros((N_samples, 4), dtype=np.float32)

    attempts = 0
    collected = 0

    while collected < N_samples and attempts < max_attempts:
        attempts += 1
        # Randomize initial SOC ∈ [0.1,0.9], T ∈ [293,313]K, I ∈ [–2,2]A
        soc0_target = float(np.random.rand() * 0.8 + 0.1)
        T0 = float(np.random.rand() * 20 + 293)
        I0 = float(np.random.rand() * 4 - 2)

        # Copy parameter values and try to set ambient temperature if available
        pv = parameter_values.copy()
        try:
            pv.update({"Ambient temperature [K]": T0}, check_already_exists=False)
        except Exception:
            pass

        # Build a fresh Simulation for this sample (so its internal state is independent)
        sim = pybamm.Simulation(model, parameter_values=pv)

        try:
            # 1) Move the simulation to approximate desired SOC
            sol_to_soc = reach_soc(sim, target_soc=soc0_target, max_seconds=120.0, dt=0.5, current_step_amp=0.5)
            V_t = _get_var_from_sol(sol_to_soc, ["Terminal voltage [V]"])
            soc_t = _get_var_from_sol(sol_to_soc, ["Discharge capacity [A.h]", "State of Charge"])
            T_t = _get_var_from_sol(sol_to_soc, ["Volume-averaged cell temperature [K]", "Cell temperature [K]"])
        except Exception as e:
            print(f"[sample {attempts}] reach_soc error: {e} — skipping sample")
            continue

        # Determine voltage limits (try common names, fallback to safe defaults)
        try:
            V_max = float(pv["Upper voltage cut-off [V]"])
        except Exception:
            V_max = 4.2
        try:
            V_min = float(pv["Lower voltage cut-off [V]"])
        except Exception:
            V_min = 2.5

        # If we're already extremely close to V_max and I0 tries to charge, clamp to 0 to avoid immediate event
        safety_margin = 0.02  # volts
        if V_t >= V_max - safety_margin and I0 > 0:
            I0_clamped = 0.0
        elif V_t <= V_min + safety_margin and I0 < 0:
            I0_clamped = 0.0
        else:
            I0_clamped = I0

        # Record pre-step state (we keep the intended I0 in X but step with clamped current to avoid solver event)
        X[collected] = [V_t, soc_t, T_t, I0]

        # 2) Step forward by dt using the (possibly clamped) I0_clamped
        try:
            sol2 = sim.step(dt=dt, inputs={"Current function [A]": I0_clamped})
            V2 = _get_var_from_sol(sol2, ["Terminal voltage [V]"])
            soc2 = _get_var_from_sol(sol2, ["Discharge capacity [A.h]", "State of Charge"])
            T2 = _get_var_from_sol(sol2, ["Volume-averaged cell temperature [K]", "Cell temperature [K]"])
            I2 = I0_clamped
        except pybamm.SolverError as e:
            print(f"[sample {attempts}] SolverError during main step: {e} — skipping sample")
            continue
        except Exception as e:
            print(f"[sample {attempts}] Unexpected error during main step: {e} — skipping sample")
            continue

        Y[collected] = [V2 - V_t, soc2 - soc_t, T2 - T_t, I2 - I0]
        collected += 1

    if collected < N_samples:
        raise RuntimeError(f"Could not collect {N_samples} samples (only {collected}) after {attempts} attempts")

    return X, Y

# ---------------------------
# Build model & parameters
# ---------------------------
options = {"cell geometry": "arbitrary", "thermal": "lumped"}
model = pybamm.lithium_ion.DFN(options)
pv = pybamm.ParameterValues("Chen2020")
# register an input parameter for current so we can pass it via inputs
pv.update({"Current function [A]": pybamm.InputParameter("Current function [A]")}, check_already_exists=False)

# Generate dataset
print("Generating dataset (this can take time)...")
X, Y = generate_dataset(model, pv, N_samples=40, dt=1.0)
print("Dataset generation done.")

# ---------------------------
# train/test split & scalers
# ---------------------------
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(Y_train)

X_train_scaled = x_scaler.transform(X_train)
X_val_scaled = x_scaler.transform(X_val)
Y_train_scaled = y_scaler.transform(Y_train)
Y_val_scaled = y_scaler.transform(Y_val)

# ---------------------------
# Build and train TF model
# ---------------------------
n_inputs, n_outputs = X_train_scaled.shape[1], Y_train_scaled.shape[1]
hidden = 64

tf_model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(input_shape=(n_inputs,)),
    tf.keras.layers.Dense(hidden, activation="relu"),
    tf.keras.layers.Dense(hidden, activation="relu"),
    tf.keras.layers.Dense(n_outputs),
])

tf_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"],
)

history = tf_model.fit(
    X_train_scaled, Y_train_scaled,
    validation_data=(X_val_scaled, Y_val_scaled),
    epochs=80,
    batch_size=64,
    callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(patience=6, factor=0.5),
        tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True),
    ],
)

# ---------------------------
# NNSimulator (fixed)
# ---------------------------
class NNSimulator:
    def __init__(self, model, parameter_values=None, controller_fn=None, tf_model=None,
                 x_scaler=None, y_scaler=None, total_steps=360, dt_init=0.1, dt=1.0):
        self.model = model
        self.param_vals = parameter_values or pybamm.ParameterValues("Chen2020")
        self.controller_fn = controller_fn or (lambda state: {"current": 0.0})
        self.tf_model = tf_model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.total_steps = total_steps
        self.dt_init = dt_init
        self.dt = dt

        self.logged_times = []
        self.logged_voltages = []
        self.logged_currents = []
        self.target_profile = []
        self.logged_soc = []

        self.time = 0.0
        self.state = None

        # prepare PyBaMM sim only for initial extraction
        self._pybamm_sim = pybamm.Simulation(self.model, parameter_values=self.param_vals)

    def initialize(self, initial_current=0.0):
        sol = self._pybamm_sim.step(dt=self.dt_init, inputs={"Current function [A]": initial_current})
        V = _get_var_from_sol(sol, ["Terminal voltage [V]"])
        soc = _get_var_from_sol(sol, ["Discharge capacity [A.h]", "State of Charge"])
        T = _get_var_from_sol(sol, ["Volume-averaged cell temperature [K]", "Cell temperature [K]"])
        I = float(initial_current)
        self.state = np.array([V, soc, T, I], dtype=float)
        self.time = float(sol["Time [s]"].entries[-1])

    def run(self):
        if self.x_scaler is None or self.y_scaler is None or self.tf_model is None:
            raise RuntimeError("x_scaler, y_scaler and tf_model must be provided to NNSimulator")

        self.initialize()
        for step in range(self.total_steps):
            state_dict = {
                "time": self.time,
                "voltage": float(self.state[0]),
                "SOC": float(self.state[1]),
                "temperature": float(self.state[2]),
                "current": float(self.state[3]),
            }
            control = self.controller_fn(state_dict)
            current = float(control.get("current", self.state[3]))

            # Neural-net forward: scale the state, predict, unscale
            x_in = self.x_scaler.transform(self.state.reshape(1, -1))
            y_pred_scaled = self.tf_model.predict(x_in, verbose=0)
            delta = self.y_scaler.inverse_transform(y_pred_scaled).reshape(-1)

            # override predicted current change to match controller (ensures commanded current)
            delta[3] = current - self.state[3]

            # update state & time
            self.state = self.state + delta
            self.state[3] = current
            self.time += self.dt

            # log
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

# ---------------------------
# Example controller
# ---------------------------
def dynamic_current_controller(state: dict):
    # simple increasing current with time (same spirit as your original)
    step = int(state.get("time", 0))
    return {"current": float(step / 100.0)}

# ---------------------------
# Run NNSimulator with trained model and scalers
# ---------------------------
sim_nn = NNSimulator(
    model=model,
    parameter_values=pv,
    controller_fn=dynamic_current_controller,
    tf_model=tf_model,
    x_scaler=x_scaler,
    y_scaler=y_scaler,
    total_steps=360,
    dt_init=0.1,
    dt=1.0,
)
sim_nn.run()
res = sim_nn.get_results()
sim_nn.plot_results()
