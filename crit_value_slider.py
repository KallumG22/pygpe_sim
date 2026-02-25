# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 13:34:44 2026

@author: kallu
"""

# =========================
# REQUIRED (Jupyter only)
# =========================
# %matplotlib widget

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.animation import FuncAnimation

import pygpe.scalar as gpe
import Triangular_lattice_initialisation as tp
import potential_evolution_functions as pef

# =========================
# USER PARAMETERS
# =========================
V_MIN, V_MAX, V_STEP = 0, 200, 5
NT = 600
NZFRAC_CRIT = 0.05   # critical threshold

# =========================
# SIMULATION CORE
# =========================
def run_simulation(v_mag, nt=NT):

    time_step = 1e-4
    dt = -1j * time_step
    h_bar = 1
    m = 1
    g = 0

    N = 1
    n_grid = 10 * (N + 1)
    a = 1e-2
    b = 2*np.pi/a
    a_range = 2*a

    trap = np.zeros((n_grid, n_grid))

    grid = gpe.Grid((n_grid, n_grid), (a, a))
    grid.fourier_spacing_x = b
    grid.fourier_spacing_y = b

    for i in range(n_grid):
        grid.fourier_y_mesh[i] = sorted(grid.fourier_y_mesh[i])
        grid.fourier_x_mesh[:, i] = sorted(grid.fourier_x_mesh[:, i])

    grid.wave_number = grid.fourier_x_mesh**2 + grid.fourier_y_mesh**2
    grid_R = grid.x_mesh**2 + grid.y_mesh**2

    zero_index = np.argwhere(grid_R == 0)[0]
    zero_k_index = np.argwhere(grid.wave_number == 0)[0]

    real_cell = a**2
    k_cell = 1 / real_cell

    # Initial condition (k-space noise)
    k_init = np.exp(1j * np.random.rand(n_grid, n_grid))
    k_init[zero_k_index[0], zero_k_index[1]] = np.exp(1j*np.random.rand())

    wf = gpe.ScalarWavefunction(grid)
    wf.fourier_component = k_init
    wf.ifft()

    number = real_cell * np.sum(wf.density())

    trap = pef.real_tophat(wf, grid, trap, a_range, v_mag, n_grid, real_cell)
    params = {"g": g, "trap": trap, "dt": dt, "nt": nt, "t": 0}

    energy, nzfrac, densities = [], [], []

    for i in range(nt):
        wf.fft()
        trap = pef.real_tophat(wf, grid, trap, a_range, v_mag, n_grid, real_cell)
        params["t"] = i

        gpe.step_wavefunction(wf, params)

        wf.ifft()
        wf.component *= np.sqrt(number / (real_cell*np.sum(wf.density())))

        densities.append(wf.density().copy())
        energy.append(pef.Energy(wf, grid, trap, n_grid, m, g,
                                 real_cell, k_cell, h_bar))
        nzfrac.append(pef.nzfrac(wf, n_grid, zero_index))

    wf.fft()
    final_k_density = np.abs(wf.fourier_component)**2

    return {
        "grid": grid,
        "densities": densities,
        "final_density": densities[-1],
        "final_k_density": final_k_density,
        "energy": np.array(energy),
        "nzfrac": np.array(nzfrac),
        "nzfrac_final": nzfrac[-1]
    }

# =========================
# CACHING
# =========================
cache = {}

def get_result(v):
    if v not in cache:
        cache[v] = run_simulation(v)
    return cache[v]

# =========================
# CRITICAL v_mag DETECTION
# =========================
def detect_critical_v():
    for v in range(V_MIN, V_MAX + V_STEP, V_STEP):
        res = get_result(v)
        if res["nzfrac_final"] > NZFRAC_CRIT:
            return v
    return None

critical_v = detect_critical_v()
print("Critical v_mag =", critical_v)

# =========================
# INTERACTIVE PLOTS
# =========================
v_init = critical_v if critical_v is not None else V_MIN
res = get_result(v_init)
grid = res["grid"]

fig, axs = plt.subplots(2, 2, figsize=(10, 8))
plt.subplots_adjust(bottom=0.25)

im_d = axs[0,0].pcolor(grid.x_mesh, grid.y_mesh, res["final_density"])
axs[0,0].set_title("Final Density")

im_k = axs[0,1].pcolor(grid.fourier_x_mesh, grid.fourier_y_mesh,
                      res["final_k_density"])
axs[0,1].set_title("Final K Density")

ln_e, = axs[1,0].plot(res["energy"])
axs[1,0].set_title("Energy vs Time")

ln_nz, = axs[1,1].plot(res["nzfrac"])
axs[1,1].set_title("nzfrac vs Time")

if critical_v is not None:
    axs[1,1].axhline(NZFRAC_CRIT, color='r', linestyle='--',
                     label='critical threshold')
    axs[1,1].legend()

ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slider = Slider(ax_slider, "v_mag",
                V_MIN, V_MAX, valinit=v_init, valstep=V_STEP)

def update(val):
    v = int(slider.val)
    res = get_result(v)

    im_d.set_array(res["final_density"].ravel())
    im_k.set_array(res["final_k_density"].ravel())

    ln_e.set_ydata(res["energy"])
    ln_e.set_xdata(np.arange(len(res["energy"])))

    ln_nz.set_ydata(res["nzfrac"])
    ln_nz.set_xdata(np.arange(len(res["nzfrac"])))

    axs[0,0].set_title(f"Final Density (v={v})")
    axs[0,1].set_title(f"Final K Density (v={v})")

    for ax in axs.flat:
        ax.relim()
        ax.autoscale_view()

    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()

# =========================
# TIME EVOLUTION ANIMATION
# =========================
fig_anim, ax_anim = plt.subplots()
im = ax_anim.pcolor(grid.x_mesh, grid.y_mesh, res["densities"][0])

def animate(i):
    im.set_array(res["densities"][i].ravel())
    ax_anim.set_title(f"Density evolution (t={i})")
    return im,

ani = FuncAnimation(fig_anim, animate,
                    frames=len(res["densities"]),
                    interval=40)
plt.show()
