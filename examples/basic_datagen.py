import senai_bamm
import numpy as np

# Temperature Sweep: 
temps_low = np.linspace(253.15, 298.15, 20, endpoint=False)
temps_high = np.linspace(298.15, 318.15, 10)
temperatures = np.concatenate([temps_low, temps_high]) # Total: 30 temperatures

# C-rate Sweep:
c_rates = np.arange(0.2, 1.61, 0.2) # Total: 8 C-rates

protocols = [
    "Discharge-Rest-Charge", 
    "Discharge-Charge", 
    "Pulse-Charge", 
    "Pulse-Discharge"
]

df = senai_bamm.generateData(
    output_file="battery_dataset_experiments_FULL.parquet",
    temperatures=temperatures,
    c_rates=c_rates,
    protocols=protocols
)

