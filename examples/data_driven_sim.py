import pandas as pd
import scipy.interpolate
import pybamm
import senai_bamm as sb
import numpy as np

# data generation
temps_low = np.linspace(253.15, 298.15, 5)
c_rates = [1.0] 
protocols = ["Discharge-Rest-Charge"]

# this creates the file with columns: Time, Voltage, Current, Temperature_init, etc.
sb.generateData(
    output_file="battery_dataset_experiments_FULL.parquet",
    temperatures=temps_low,
    c_rates=c_rates,
    protocols=protocols
)

df_full = pd.read_parquet("battery_dataset_experiments_FULL.parquet")

# We filter for a specific condition to get a single time series.
target_temp = 298.15
target_crate = 1.0
df_single = df_full[
    (df_full["Temperature_init"] == target_temp) & 
    (df_full["C_rate"] == target_crate)
].sort_values("Time [s]")

# the controller function using interpolation
get_current_at_time = scipy.interpolate.interp1d(
    df_single["Time [s]"], 
    df_single["Current [A]"], 
    kind='linear', 
    bounds_error=False, 
    fill_value=0.0
)

def follow_profile(state):
    return {"current": float(get_current_at_time(state["time"]))}

# the model setup
model = pybamm.lithium_ion.SPM()
param = model.default_parameter_values
param.update({"Initial temperature [K]": target_temp})
duration = 200
dt = 1.0 

# run simulation
sim = sb.Simulator(
    model=model,
    parameter_values=param, 
    controller_fn=follow_profile, 
    total_steps=int(duration/dt) + 10
)

sim.run()
sim.plot_results()
sim.save_results("data_driven_simulation_results.parquet")
