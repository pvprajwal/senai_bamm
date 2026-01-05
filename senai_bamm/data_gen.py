import pybamm
import numpy as np
import pandas as pd
import itertools
from tqdm import tqdm

class BasicSPM(pybamm.lithium_ion.base_lithium_ion_model.BaseModel):
    """Single Particle Model (SPM) model of a lithium-ion battery.
    Includes thermal effects explicitly defined.
    """

    def __init__(self, name="Single Particle Model"):
        super().__init__({}, name)
        pybamm.citations.register("Chen2020")

        # Variables
        Q = pybamm.Variable("Discharge capacity [A.h]")
        c_s_n = pybamm.Variable(
            "X-averaged negative particle concentration [mol.m-3]",
            domain="negative particle",
        )
        c_s_p = pybamm.Variable(
            "X-averaged positive particle concentration [mol.m-3]",
            domain="positive particle",
        )
        T = pybamm.Variable("Temperature [K]")

        i_cell = self.param.current_density_with_time
        a_n = 3 * self.param.n.prim.epsilon_s_av / self.param.n.prim.R_typ
        a_p = 3 * self.param.p.prim.epsilon_s_av / self.param.p.prim.R_typ
        j_n = i_cell / (self.param.n.L * a_n)
        j_p = -i_cell / (self.param.p.L * a_p)

        # State of Charge
        I = self.param.current_with_time
        self.rhs[Q] = I / 3600
        self.initial_conditions[Q] = pybamm.Scalar(0)

        # Particles
        N_s_n = -self.param.n.prim.D(c_s_n, T) * pybamm.grad(c_s_n)
        N_s_p = -self.param.p.prim.D(c_s_p, T) * pybamm.grad(c_s_p)
        self.rhs[c_s_n] = -pybamm.div(N_s_n)
        self.rhs[c_s_p] = -pybamm.div(N_s_p)
        
        c_s_surf_n = pybamm.surf(c_s_n)
        c_s_surf_p = pybamm.surf(c_s_p)
        
        self.boundary_conditions[c_s_n] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (
                -j_n / (self.param.F * pybamm.surf(self.param.n.prim.D(c_s_n, T))),
                "Neumann",
            ),
        }
        self.boundary_conditions[c_s_p] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (
                -j_p / (self.param.F * pybamm.surf(self.param.p.prim.D(c_s_p, T))),
                "Neumann",
            ),
        }
        
        self.initial_conditions[c_s_n] = pybamm.x_average(self.param.n.prim.c_init)
        self.initial_conditions[c_s_p] = pybamm.x_average(self.param.p.prim.c_init)

        sto_surf_n = c_s_surf_n / self.param.n.prim.c_max
        sto_surf_p = c_s_surf_p / self.param.p.prim.c_max
        self.events += [
            pybamm.Event("Minimum negative particle surface stoichiometry", pybamm.min(sto_surf_n) - 0.01),
            pybamm.Event("Maximum negative particle surface stoichiometry", (1 - 0.01) - pybamm.max(sto_surf_n)),
            pybamm.Event("Minimum positive particle surface stoichiometry", pybamm.min(sto_surf_p) - 0.01),
            pybamm.Event("Maximum positive particle surface stoichiometry", (1 - 0.01) - pybamm.max(sto_surf_p)),
        ]

        ######################
        # Variables (Interfacial & Thermal)
        ######################
        RT_F = self.param.R * T / self.param.F
        j0_n = self.param.n.prim.j0(self.param.c_e_init_av, c_s_surf_n, T)
        j0_p = self.param.p.prim.j0(self.param.c_e_init_av, c_s_surf_p, T)
        eta_n = (2 / self.param.n.prim.ne) * RT_F * pybamm.arcsinh(j_n / (2 * j0_n))
        eta_p = (2 / self.param.p.prim.ne) * RT_F * pybamm.arcsinh(j_p / (2 * j0_p))
        phi_s_n = 0
        phi_e = -eta_n - self.param.n.prim.U(sto_surf_n, T)
        phi_s_p = eta_p + phi_e + self.param.p.prim.U(sto_surf_p, T)
        V = phi_s_p
        num_cells = pybamm.Parameter("Number of cells connected in series to make a battery")

        # Thermal Equations
        c_p_av = pybamm.x_average(pybamm.r_average(c_s_p / self.param.p.prim.c_max))
        c_n_av = pybamm.x_average(pybamm.r_average(c_s_n / self.param.n.prim.c_max))
        OCV = self.param.p.prim.U(c_p_av, T) - self.param.n.prim.U(c_n_av, T)

        p_rho = pybamm.Parameter("Positive electrode density [kg.m-3]")
        n_rho = pybamm.Parameter("Negative electrode density [kg.m-3]")
        rho = (p_rho + n_rho) / 2

        V_cell = pybamm.Parameter("Cell volume [m3]")
        A_cell = pybamm.Parameter("Cell cooling surface area [m2]")
        p_Cp = pybamm.Parameter("Positive electrode specific heat capacity [J.kg-1.K-1]")
        n_Cp = pybamm.Parameter("Negative electrode specific heat capacity [J.kg-1.K-1]")
        Cp = (p_Cp + n_Cp) / 2

        h = pybamm.Parameter("Total heat transfer coefficient [W.m-2.K-1]")
        T_surr = self.param.T_init 

        Q_thermal = I * (OCV - V)
        M = rho * V_cell
        qdot_surr = - A_cell * h * (T - T_surr)

        dTdt = (Q_thermal + qdot_surr) / (M * Cp)

        self.rhs[T] = dTdt
        self.initial_conditions[T] = self.param.T_init

        whole_cell = ["negative electrode", "separator", "positive electrode"]
        
        self.variables = {
            "Time [s]": pybamm.t,
            "Discharge capacity [A.h]": Q,
            "X-averaged negative particle concentration [mol.m-3]": c_s_n,
            "Negative particle surface concentration [mol.m-3]": pybamm.PrimaryBroadcast(c_s_surf_n, "negative electrode"),
            "Electrolyte concentration [mol.m-3]": pybamm.PrimaryBroadcast(self.param.c_e_init_av, whole_cell),
            "X-averaged positive particle concentration [mol.m-3]": c_s_p,
            "Positive particle surface concentration [mol.m-3]": pybamm.PrimaryBroadcast(c_s_surf_p, "positive electrode"),
            "Current [A]": I,
            "Current variable [A]": I,
            "Negative electrode potential [V]": pybamm.PrimaryBroadcast(phi_s_n, "negative electrode"),
            "Electrolyte potential [V]": pybamm.PrimaryBroadcast(phi_e, whole_cell),
            "Positive electrode potential [V]": pybamm.PrimaryBroadcast(phi_s_p, "positive electrode"),
            "Voltage [V]": V,
            "Battery voltage [V]": V * num_cells,
            "Temperature [K]": T
        }
        
        self.events += [
            pybamm.Event("Minimum voltage [V]", V - self.param.voltage_low_cut),
            pybamm.Event("Maximum voltage [V]", self.param.voltage_high_cut - V),
        ]
        
        
def make_experiment(protocol_name, C_rate, V_min=2.5, V_max=4.2, rest_time="60 minutes", cycles=5):
    """
    Returns a PyBaMM Experiment object for the given protocol and C_rate.
    """
    Cr_str = f"{C_rate}C"

    cycle = []
    if protocol_name == "Discharge-Rest-Charge":
        cycle = (
            f"Discharge at {Cr_str} until {V_min+0.1} V",
            f"Rest for {rest_time}",
            f"Charge at {Cr_str} until {V_max-0.1} V",
        )
    elif protocol_name == "Discharge-Charge":
        cycle = (
            f"Discharge at {Cr_str} until {V_min+0.1} V",
            f"Charge at {Cr_str} until {V_max-0.1} V",
        )
    elif protocol_name == "Pulse-Charge":
        t_full = 1 / C_rate 
        t_segment = t_full / 10 
        t_segment_min = t_segment * 60
        cycle = (
            f"Charge at {C_rate}C for {t_segment_min} minutes or until {V_max-0.1} V",
            f"Rest for {t_segment_min} minutes",
        )
    elif protocol_name == "Pulse-Discharge":
        t_full = 1 / C_rate
        t_segment = t_full / 10
        t_segment_min = t_segment * 60
        cycle = (
            f"Discharge at {C_rate}C for {t_segment_min} minutes or until {V_min+0.1} V",
            f"Rest for {t_segment_min} minutes",
        )
    else:
        raise ValueError(f"Unknown protocol {protocol_name}")

    instructions = [cycle] * cycles
    experiment = pybamm.Experiment(instructions)
    return experiment

def generateData(output_file="battery_dataset_experiments.parquet", 
                 temperatures=None, 
                 c_rates=None, 
                 protocols=None,
                 filetype="parquet"
                 ):
    
    # Defaults if not provided (matching your script)
    if temperatures is None:
        temps_low = np.linspace(253.15, 298.15, 20, endpoint=False)
        temps_high = np.linspace(298.15, 318.15, 10)
        temperatures = np.concatenate([temps_low, temps_high])
        
    if c_rates is None:
        c_rates = np.arange(0.2, 1.61, 0.2)
        
    if protocols is None:
        protocols = ["Discharge-Rest-Charge", "Discharge-Charge", "Pulse-Charge", "Pulse-Discharge"]

    results = []
    total_experiments = 0
    failed_experiments = 0

    # Create iterator
    product_iter = list(itertools.product(temperatures, c_rates, protocols))
    
    print(f"Starting Data Generation: {len(product_iter)} total combinations.")
    
    for T, C_rate, protocol_name in tqdm(product_iter, desc="Experiments"):
        total_experiments += 1
        
        # Initialize Model & Params per run
        model = BasicSPM()
        param = model.default_parameter_values.copy()
        param.update({"Initial temperature [K]": T})

        # Create Experiment
        try:
            experiment = make_experiment(protocol_name, C_rate, V_min=2.5, V_max=4.2, rest_time="60 minutes")
        except Exception as e:
            print(f"Error creating experiment: {e}")
            continue

        sim = pybamm.Simulation(model, parameter_values=param, experiment=experiment)

        try:
            sol = sim.solve()
            
            # Validation: Check if we got the expected number of cycles (approx)
            if len(sol.cycles) < 5:
                failed_experiments += 1
                continue

            # Data Extraction Loop
            for i, cycle_sol in enumerate(sol.cycles):
                time = cycle_sol["Time [s]"].entries
                vars_dict = {"Time [s]": time}

                # Extract model variables
                for var_name, var in model.variables.items():
                    try:
                        arr = cycle_sol[var_name].entries
                        
                        # 1D Array (Time series)
                        if arr.ndim == 1 and arr.shape[0] == len(time):
                            vars_dict[var_name] = arr
                        else:
                            # 2D Array (Time x Space or Space x Time)
                            if arr.ndim == 2 and hasattr(arr[0], 'shape') and arr[0].shape[0] == len(time):
                                # If all spatial points are identical, take the first one
                                if all((arr[0] == a).all() for a in arr[1:]):
                                    vars_dict[var_name] = arr[0]
                    except Exception:
                        continue

                # Ensure numpy types
                for k, v in vars_dict.items():
                    if not isinstance(v, np.ndarray):
                        vars_dict[k] = np.array(v)

                cycle_df = pd.DataFrame(vars_dict)
                
                # Add Metadata tags
                cycle_df["Cycle"] = i + 1
                cycle_df["Temperature_init"] = T
                cycle_df["C_rate"] = C_rate
                cycle_df["Protocol"] = protocol_name

                results.append(cycle_df)

        except Exception as e:
            failed_experiments += 1
            continue

    # Final Summary
    print(f"Total experiments attempted: {total_experiments}")
    print(f"Successful experiments: {total_experiments - failed_experiments}")
    print(f"Failed experiments: {failed_experiments}")

    if len(results) == 0:
        raise RuntimeError("No successful simulation run. No data generated.")

    # Save
    dataset = pd.concat(results, ignore_index=True)
    if filetype == "csv":
        output_file = output_file.replace('.parquet', '.csv')
        dataset.to_csv(output_file, index=False)
        print(f"Dataset saved to {output_file}")
    else:
        dataset.to_parquet(output_file, index=False)
        print(f"Dataset saved to {output_file}")
    return dataset