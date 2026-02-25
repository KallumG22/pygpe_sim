# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import pygpe.scalar as gpe
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt

Nparticles=19
a = 1.0
a1 = a*np.array([1, 0])
a2 = a*np.array([1/2, np.sqrt(3)/2])
G_vectors = [
    np.array([0, 0]),
    a1, -a1,
    a2, -a2,
    a1 + a2, -a1 - a2, 2*a2, 2*a2+a1,2*a2+2*a1,a2+2*a1,2*a1,a1-a2,-2*a2,-2*a2-a1,-2*a2-2*a1,-a2-2*a1,-2*a1,-a1+a2
]

def initialising_func(G_vectors,co_ord,alpha0):
    list_sum=0.0
    for i in range(len(G_vectors)):
        list_sum+=alpha0[i]*(np.exp(1j*np.dot(G_vectors[i],co_ord)))
    return list_sum

G_vectors = np.array(G_vectors)

num_G = len(G_vectors)
alpha0 = np.exp(1j*np.random.rand(num_G))
n_grid=40
space_grid=a
grid_points = (n_grid, n_grid)
grid_spacings = (space_grid, space_grid)
grid = gpe.Grid(grid_points, grid_spacings)  # Creates our grid object
params = {
"g": 1000.0,
"trap": 0.0,
# Time params
"dt": 1e-2,  # Numerical time step
"nt": 1000000,  # Number of time steps
"t": 0  # Current time
}
rows, cols = n_grid, n_grid
init_grid = [[1 for _ in range(cols)] for _ in range(rows)]
for i in range(n_grid):
    for k in range(n_grid):
        #init_grid[i][k]=np.array([k,i])
        init_grid[i][k]=initialising_func(G_vectors, np.array([k-(n_grid/2),i-(n_grid/2)]), alpha0)


#print(init_grid)
#initial_wfn
wavefunction = gpe.ScalarWavefunction(grid)
wavefunction.set_wavefunction(init_grid)
wavefunction.add_noise(0, 0)
wavefunction.fft()
initial_density=wavefunction.density()
k_space_initial=wavefunction.fourier_component
k_density_initial=abs(k_space_initial)

atom_number=[]
time=[]
total_density=[]
max_avg=[]
max_min=[]
for i in range(params["nt"]):
    gpe.step_wavefunction(wavefunction, params)
    wavefunction.fft()
    total_density.append(np.sum(wavefunction.density())/((n_grid)**2))
    time.append(params["dt"]*i)
    atom_number.append(wavefunction.atom_num)
    avg_=np.sum(wavefunction.density())/((n_grid)**2)
    for k in range(n_grid):
        max_rows=[]
        min_rows=[]
        max_rows.append(max(wavefunction.density()[k]))
        min_rows.append(min(wavefunction.density()[k]))
    max_=(max(max_rows))
    min_=(min(min_rows))
    max_avg.append(max_/avg_)
    max_min.append(max_/min_)

k_space_final=wavefunction.fourier_component
k_density_final=abs(k_space_final)
final_density=wavefunction.density()
plt.imshow( final_density , cmap = 'magma' )
plt.title( "Final Density Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

# =============================================================================
# plt.imshow( k_density_final , cmap = 'magma' )
# plt.title( "Final k-Density Map" )
# plt.xlabel('kx-axis')
# plt.ylabel('ky-axis')
# plt.colorbar()
# plt.show()
# =============================================================================

# =============================================================================
# plt.plot(time,total_density,color="red")
# plt.plot(time,atom_number,color="blue")
# plt.show()
# =============================================================================
# =============================================================================
# plt.imshow( initial_density , cmap = 'magma' )
# plt.title( "Initial Density Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# =============================================================================

# =============================================================================
# plt.imshow( k_density_initial , cmap = 'magma' )
# plt.title( "Initial k-Density Map" )
# plt.xlabel('kx-axis')
# plt.ylabel('ky-axis')
# plt.colorbar()
# plt.show()
# =============================================================================

# =============================================================================
# plt.plot(time,max_avg,color="green")
# plt.show()
# =============================================================================

plt.plot(time,max_min,color="yellow")
plt.show()
