import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import pandas as pd

# --- Material and geometric properties ---
E = 210e9       # Young's modulus (Pa)
nu = 0.3        # Poisson's ratio
h = 0.01        # Plate thickness (m)
D = E * h**3 / (12 * (1 - nu**2))  # Flexural rigidity [UPDATED]
a = 1.0         # Plate length (square plate: a x a, in meters)

# --- Time properties ---
p0 = 1000       # Pressure amplitude (Pa)
f = 1           # Frequency in Hz
omega = 2 * np.pi * f
t_max = 2       # Total simulation time (s)
Nt = 20        # Number of time steps
time = np.linspace(0, t_max, Nt)

# --- Grid setup ---
N = 10
x = np.linspace(0, a, N)
y = np.linspace(0, a, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]
dy = y[1] - y[0]
Mz = 10  # Number of points along plate thickness
z_values = np.linspace(-h/2, h/2, Mz)  # from bottom face to top face

# --- Precompute all time-dependent fields ---
σx_all = np.zeros((Nt, Mz, N, N))
σy_all = np.zeros((Nt, Mz, N, N))
σx_x_all = np.zeros((Nt, Mz, N, N))
σx_y_all = np.zeros((Nt, Mz, N, N))
σy_x_all = np.zeros((Nt, Mz, N, N))
σy_y_all = np.zeros((Nt, Mz, N, N)) 


Mx_list = []
My_list = []


for i, t in enumerate(time):
    
    sigma_x_stack = []  # shape: (z, y, x)
    sigma_y_stack = []
    sigma_x_x_stack = []
    sigma_x_y_stack = []
    sigma_y_x_stack = []
    sigma_y_y_stack = []
    
    p_t = p0 * np.cos(omega * t)
    w = (p_t * a*4 / (D * np.pi*6)) * (
    np.sin(np.pi * X / a) * np.sin(np.pi * Y / a)
    - (1 / 9) * np.sin(3 * np.pi * X / a) * np.sin(np.pi * Y / a)
    - (1 / 9) * np.sin(np.pi * X / a) * np.sin(3 * np.pi * Y / a)
    )

    # for z_val in z_values:
    
    w_xx = np.gradient(np.gradient(w, dx, axis=1), dx, axis=1)
    w_yy = np.gradient(np.gradient(w, dy, axis=0), dy, axis=0)

    Mx = -D * (w_xx + nu * w_yy)
    My = -D * (nu * w_xx + w_yy)
    
    z_reshaped = z_values[:, np.newaxis, np.newaxis]
    sigma_x_3d = (12 * Mx / h**3) * z_reshaped # Shape: (Mz, N, N)
    sigma_y_3d = (12 * My / h**3) * z_reshaped # Shape: (Mz, N, N)

    # Store the 3D stress fields for the current time step
    σx_all[i, :, :, :] = sigma_x_3d
    σy_all[i, :, :, :] = sigma_y_3d

    # Calculate and store gradients (note the correct axes for 3D array)
    σx_x_all[i, :, :, :] = np.gradient(sigma_x_3d, dx, axis=2)
    σx_y_all[i, :, :, :] = np.gradient(sigma_x_3d, dy, axis=1)
    σy_x_all[i, :, :, :] = np.gradient(sigma_y_3d, dx, axis=2)
    σy_y_all[i, :, :, :] = np.gradient(sigma_y_3d, dy, axis=1)



x, y, z = np.meshgrid(x, y, z_values, indexing='ij')
x = np.transpose(x, (2, 0, 1)) # Shape: (Mz, N, N)
y = np.transpose(y, (2, 0, 1)) # Shape: (Mz, N, N)
z = np.transpose(z, (2, 0, 1)) # Shape: (Mz, N, N)



# --- 1. Define r (magnitude) and avoid divide-by-zero ---
r = np.sqrt(x**2 + y**2 + z**2)
r[r == 0] = 1e-12  # prevent division by zero at origin

# --- 2. Compute radial projection of Cartesian stress gradients ---
# For σx
grad_sigma_x_r = (x/r) * σx_x_all + (y/r) * σx_y_all 
# For σy
grad_sigma_y_r = (x/r) * σy_x_all + (y/r) * σy_y_all 


# --- 3. Add both gradients ---
grad_cartesian_r_total = grad_sigma_x_r + grad_sigma_y_r

# Use np.gradient: returns same shape as input
dfx_dx = np.gradient(grad_sigma_x_r, dx, axis=2)
dfy_dy = np.gradient(grad_sigma_y_r, dy, axis=3)

# Total divergence
divergence = dfx_dx + dfy_dy  # shape: (Nt, Mz, Nx, Ny)

import sys
# import numpy
np.set_printoptions(threshold=sys.maxsize)

print("σx_all shape:", σx_all.shape)  # should be (100, 100, 100, 100)
# print ("gradient of sigma_x_r:", grad_sigma_x_r)
print(σx_all)  # should be (100, 100, 100, 100)
with open('sigma_x_all.txt', 'w') as f:
    f.write(str(σx_all))

# print ("gradient of sigma_y_r:", grad_sigma_y_r)
# print ("Total gradient ", grad_cartesian_r_total)
# print ("divergence of the stress gardient:", divergence)



'''


# --- 4. Interpolate dσh/dr (1D over r) onto 3D r-grid ---
# Suppose: r_vec = 1D radius array (same used in σh(r))
#          dσh_dr = 1D gradient array of σh vs r

from scipy.interpolate import interp1d
interp_dσh_dr = interp1d(r_vec, dσh_dr, bounds_error=False, fill_value=0)
dσh_dr_on_grid = interp_dσh_dr(r)

# --- 5. Add radial gradient of σh ---
grad_r_eff = grad_cartesian_r_total + dσh_dr_on_grid  # final effective radial gradient




# --- Create initial plots ---
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
plt.subplots_adjust(left=0.08, right=0.92, top=0.90, bottom=0.20, hspace=0.4, wspace=0.15)


contours = []
titles = ['σx (Pa)', 'σy (Pa)', '∂σx/∂x', '∂σx/∂y']
data_fields = [σx_list, σy_list, σx_x_list, σx_y_list]

# After plotting the initial contours:
contours = []
t_idx = 1
for ax, field, title in zip(axs.flatten(), data_fields, titles):
    c = ax.contourf(X, Y, field[t_idx], cmap='viridis', levels=30)
    ax.set_title(f'{title}')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    contours.append(c)
# Create colorbars once—after loop:
colorbars = [fig.colorbar(c, ax=ax) for c, ax in zip(contours, axs.flatten())]

# Axes for sliders
ax_slider_time = plt.axes((0.2, 0.08, 0.6, 0.03))
ax_slider_z = plt.axes((0.2, 0.04, 0.6, 0.03))

# Sliders
time_slider = Slider(ax_slider_time, 'Time (s)', 0, t_max, valinit=time[0], valstep=time)
z_slider = Slider(ax_slider_z, 'z (m)', z_values[0], z_values[-1], valinit=0.0, valstep=z_values)


def update(val):
    t_idx = (np.abs(time - time_slider.val)).argmin()
    z_val = z_slider.val
    sigma_x = (12 * Mx_list[t_idx] / h**3) * z_val
    sigma_y = (12 * My_list[t_idx] / h**3) * z_val
    sigma_x_x = np.gradient(sigma_x, dx, axis=1)
    sigma_x_y = np.gradient(sigma_x, dy, axis=0)

    plots = [sigma_x, sigma_y, sigma_x_x, sigma_x_y]
    for i, ax in enumerate(axs.flatten()):
        ax.clear()
        c = ax.contourf(X, Y, plots[i], cmap='viridis', levels=30)
        ax.set_title(f"{titles[i]} at t={time[t_idx]:.2f} s, z={z_val:.4f} m")
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        # Do not create new colorbars!
    fig.canvas.draw_idle()

time_slider.on_changed(update)
z_slider.on_changed(update)



plt.suptitle("Interactive Stress and Gradient Evolution in Clamped Thin Plate", fontsize=16, y=0.97)
plt.show()

'''