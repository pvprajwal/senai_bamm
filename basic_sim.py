
import pybamm
import senai_bamm as sb
import numpy as np
import matplotlib.pyplot as plt

# Set up the model and parameters
model = pybamm.lithium_ion.DFN()
parameter_values = pybamm.ParameterValues("Chen2020")
parameter_values.update({"Current function [A]": pybamm.InputParameter("Current function [A]")}, check_already_exists=False)

# Controller function examples
def dynamic_current_controller(state: dict):
    step = int(state.get("step_count", 0))
    return {"current": step / 100}

def pid_voltage_controller(state):
    target_voltage_profile = np.linspace(4.0, 2.0, 360)
    Kp = 5.0
    Ki = 0.0
    Kd = 0.0
    max_discharge_current = 5.0
    min_allowable_current = -5.0

    voltage = state.get("voltage")
    integral_error = state.get("integral_error", 0.0)
    previous_error = state.get("previous_error", None)
    step_count = state.get("step_count", 0)
    if voltage is None:
        return {"current": 0.0, "integral_error": integral_error, "previous_error": previous_error, "step_count": step_count}
    target_voltage = target_voltage_profile[min(step_count, len(target_voltage_profile) - 1)]
    error = voltage - target_voltage
    integral_error += error
    d_term = 0.0
    if previous_error is not None:
        d_term = Kd * (error - previous_error)
    p_term = Kp * error
    i_term = Ki * integral_error
    current_to_apply = p_term + i_term + d_term
    current_to_apply = np.clip(current_to_apply, min_allowable_current, max_discharge_current)
    return {
        "current": current_to_apply,
        "integral_error": integral_error,
        "previous_error": error,
        "step_count": step_count
    }


sim = sb.Simulator(
    model=model,
    parameter_values=parameter_values,
    controller_fn=dynamic_current_controller, #change controller function here
    total_steps=360
)
sim.run()
results = sim.get_results()

sim.plot_results()