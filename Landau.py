# -*- coding: utf-8 -*-
"""
Created on Wed Feb 25 14:01:05 2026

@author: kallu
"""

import pygpe.scalar as gpe
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt
import Triangular_lattice_initialisation as tp
import potential_evolution_functions as pef
from matplotlib import cm
from matplotlib.ticker import LinearLocator
from mpl_toolkits.mplot3d import Axes3D
import winsound
import pygpe.shared.vortices as vort
import matplotlib.animation as animation
import wavefunction_evolution_functions as wef
from matplotlib.widgets import Slider
from scipy.optimize import fsolve


m1=np.linspace(-10,10,20000)
m2=np.linspace(-10,10,20000)
M1,M2=np.meshgrid(m1,m2)
V_crit=38.9
# =============================================================================
# U=np.linspace(0,10,20)
# a=np.linspace(0,10,20)
# h=np.linspace(0,5,10)
# V_2=np.linspace(0,60,60)
# V_1=np.linspace(0,60,60)
# =============================================================================
U_initial=0.0
a_initial=0.0
h_initial=0.0
V_2_initial=0.0
V_1_initial=0.0

# =============================================================================
# F_1=((U/2)*(m1**4))-(a*(m1**3))+((V_crit-V_1-(h*(m2**2)))*(m1**2))
# F_2=((U/2)*(m2**4))-(a*(m2**3))+((V_crit-V_2-(h*(m1**2)))*(m2**2))
# =============================================================================

# =============================================================================
# dF_1=m1*(((2*U)*(m1**2))-(3*a*m1)+(V_crit-V_1-(h*(m2**2))))
# dF_2=m2*(((2*U)*(m2**2))-(3*a*m2)+(V_crit-V_1-(h*(m1**2))))
# =============================================================================


def total_free_energy_Landau(U,a,h,V_2,V_1):
    F_1=((U/2)*(M1**4))-(a*(M1**3))+((V_crit-V_1-(h*(M2**2)))*(M1**2))
    F_2=((U/2)*(M2**4))-(a*(M2**3))+((V_crit-V_2-(h*(M1**2)))*(M2**2))
    return F_1+F_2

def free_energy_derivative(varbls,U,a,h,V_2,V_1):
    M1,M2=varbls
    dF_1=M1*(((2*U)*(M1**2))-(3*a*M1)+(V_crit-V_1-(h*(M2**2))))
    dF_2=M2*(((2*U)*(M2**2))-(3*a*M2)+(V_crit-V_2-(h*(M1**2))))
    return [dF_1,dF_2]

initial_guess = [0.5, 0.5]

fig, ax = plt.subplots()
plt.subplots_adjust(left=0.25, bottom=0.4)

dF_tot=(M1*(((2*U_initial)*(M1**2))-(3*a_initial*M1)+(V_crit-V_1_initial-(h_initial*(M2**2)))))+(M2*(((2*U_initial)*(M2**2))-(3*a_initial*M2)+(V_crit-V_2_initial-(h_initial*(M1**2)))))
contour = ax.contour(M1, M2, dF_tot, levels=[0], colors='blue')
root_point, = ax.plot([], [], 'ro')    
ax.set_title("Roots of dF_total")
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)

# Slider positions
ax_a = plt.axes([0.25, 0.30, 0.65, 0.03])
ax_b = plt.axes([0.25, 0.25, 0.65, 0.03])
ax_c = plt.axes([0.25, 0.20, 0.65, 0.03])
ax_d = plt.axes([0.25, 0.15, 0.65, 0.03])
ax_e = plt.axes([0.25, 0.10, 0.65, 0.03])

# Create sliders
slider_U = Slider(ax_a, 'U', 0, 10, valinit=U_initial)
slider_a = Slider(ax_b, 'a', 0, 10, valinit=a_initial)
slider_h = Slider(ax_c, 'h', 0, 10, valinit=h_initial)
slider_V_1 = Slider(ax_d, 'V_1', 0, 60, valinit=V_1_initial)
slider_V_2 = Slider(ax_e, 'V_2', 0, 60, valinit=V_2_initial)

def update(val):
    U = slider_U.val
    a = slider_a.val
    h = slider_h.val
    V_1 = slider_V_1.val
    V_2 = slider_V_2.val
    
    ax.clear()
    
    dF_tot=(M1*(((2*U)*(M1**2))-(3*a*M1)+(V_crit-V_1-(h*(M2**2)))))+(M2*(((2*U)*(M2**2))-(3*a*M2)+(V_crit-V_2-(h*(M1**2)))))
    ax.contour(M1, M2, dF_tot, levels=[0], colors='blue')
    
    try:
        root = fsolve(free_energy_derivative, initial_guess, args=(U, a, h, V_1, V_2))
        ax.plot(root[0], root[1], 'ro')
        print(f"Root found at: {root}")
    except:
        print("No root found.")
    
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_title("Root of dF_total")
    
    fig.canvas.draw_idle()

# Connect sliders
slider_U.on_changed(update)
slider_a.on_changed(update)
slider_h.on_changed(update)
slider_V_1.on_changed(update)
slider_V_2.on_changed(update)

plt.show()

