# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 10:11:29 2025

@author: kallu
"""

import pygpe.spinone as gpe
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt
import Triangular_lattice_initialisation as tp
import random
N=1
n_grid=10*(N+1)
#fudge=1e-02
a=1
b=(4*np.pi)/(a*np.sqrt(3))
V=np.sqrt(3)*0.5*(a**2)
V_f=np.sqrt(3)*0.5*(b**2)
nt=1000
dt=1e-2
c0=1
c2=0
trap=0.0
p=0.0
q=0.0
fudge=1e-2


def initialising_func(G_vectors,co_ord,alpha0):
    list_sum=0.0
    for i in range(len(G_vectors)):
        list_sum+=alpha0[i]*(np.exp(1j*((G_vectors[i][0]*co_ord[0])+(G_vectors[i][1]*co_ord[1]))))
    return list_sum
def fourier_density(wavefunction,n_grid):
    rows, cols = n_grid, n_grid
    f_comp = np.array([[[(0+0j),(0+0j),(0+0j)] for _ in range(cols)] for _ in range(rows)])
    f_dens = np.array([[(0) for _ in range(cols)] for _ in range(rows)])
    for i in range(n_grid):
        for j in range(n_grid):
            f_comp[i][j]=np.array([wavefunction.fourier_plus_component[i][j],wavefunction.fourier_zero_component[i][j],wavefunction.fourier_minus_component[i][j]])
            f_dens[i][j]=np.dot(np.abs(f_comp[i][j]),np.abs(f_comp[i][j]))
    return f_dens

real_vectors = tp.G_vectors(N,a)
G_vectors=tp.G_vectors(N,b)
num_G = len(G_vectors)
n0=num_G/V
alpha0 = np.exp(1j*np.random.rand(num_G))
space_grid=a
ft_space=b
ft_spacings=(ft_space,ft_space) 
grid_points = (n_grid, n_grid)
grid_spacings = (space_grid, space_grid)
grid = gpe.Grid(grid_points, grid_spacings) # Creates our grid object
f_space_x_original=grid.fourier_spacing_x
f_space_y_original=grid.fourier_spacing_y
grid.fourier_spacing_x, grid.fourier_spacing_y=ft_spacings

 
for i in range(n_grid):#makes grid triangular as well
    grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
    for j in range(n_grid):
        X=[grid.x_mesh[i][j],grid.y_mesh[i][j]]
        T=[[1,0.5],[0,(np.sqrt(3)/2)]]
        X_tri=np.matmul(T,X)
        grid.x_mesh[i][j]=X_tri[0]
        grid.y_mesh[i][j]=X_tri[1]
# =============================================================================
#         T_k=[[(np.sqrt(3)/2),0],[(-0.5),1]]
#         K=[grid.fourier_x_mesh[i][j],grid.fourier_y_mesh[i][j]]
#         K_tri=np.matmul(T_k,K)
#         grid.fourier_x_mesh[i][j]=K_tri[0]
#         grid.fourier_y_mesh[i][j]=K_tri[1]
# =============================================================================
for i in range(n_grid):
    for j in range(n_grid):
        T_k=[[(np.sqrt(3)/2),0],[(-0.5),1]]
        K=[(b/f_space_x_original)*grid.fourier_x_mesh[i][j],(b/f_space_y_original)*grid.fourier_y_mesh[i][j]]
        K_tri=np.matmul(T_k,K)
        grid.fourier_x_mesh[i][j]=K_tri[0]
        grid.fourier_y_mesh[i][j]=K_tri[1]
# =============================================================================
# 
# plt.plot(grid.x_mesh,grid.y_mesh, marker="x",linestyle="none")
# plt.show()
#  
# plt.plot(grid.fourier_x_mesh,grid.fourier_y_mesh, marker="x",linestyle="none")
# plt.show()
# 
# =============================================================================
params = {
"c0": c0, #Spin-independent interaction strength
"c2": c2, #Spin-dependent interaction strength
"trap": trap,
"p": p, #Linear Zeeman shift
"q": q, #Quadratic Zeeman shift
"n0": n0, #Condensate background density
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}
rows, cols = n_grid, n_grid
init_grid = np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
k_init_grid= np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
counter=0
for i in range(n_grid):
    for k in range(n_grid):
        #init_grid[i][k]=np.array([k,i])
        X=[[grid.x_mesh[i][k]],[grid.y_mesh[i][k]]]
        init_grid[i][k]=initialising_func(G_vectors, X, alpha0)
        K=[grid.fourier_x_mesh[i][k],grid.fourier_y_mesh[i][k]]
        print(np.dot(K,K)-((N*b)**2))
    if (np.dot(K,K)-((N*b)**2))<=fudge:
        k_init_grid[i][k]=(1/num_G)*alpha0[counter]
        counter+=1

spin_grid=np.array([[random.randint(1,3) for _ in range(cols)] for _ in range(rows)])
plus_grid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
zero_grid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
minus_grid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
plus_kgrid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
zero_kgrid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
minus_kgrid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])

for i in range(n_grid):
    for j in range(n_grid):
        if spin_grid[i][j]==1:
            plus_grid[i][j]=init_grid[i][j]
            plus_kgrid[i][j]=k_init_grid[i][j]
        elif spin_grid[i][j]==2:
            zero_grid[i][j]=init_grid[i][j]
            zero_kgrid[i][j]=k_init_grid[i][j]
        elif spin_grid[i][j]==3:
            minus_grid[i][j]=init_grid[i][j]
            minus_kgrid[i][j]=k_init_grid[i][j]

#print(init_grid)
#initial_wfn
wavefunction = gpe.SpinOneWavefunction(grid)
wavefunction.set_ground_state("polar", params)
wavefunction.fourier_plus_component=plus_kgrid
wavefunction.fourier_zero_component=zero_kgrid
wavefunction.fourier_minus_component=minus_kgrid
wavefunction.ifft()
#wavefunction.set_wavefunction(plus_grid,zero_grid,minus_grid)
#wavefunction.add_noise(0, 0)
wavefunction.fft()
initial_density=wavefunction.density()
#initial_k_density_component=wavefunction.fourier_plus_component
initial_k_density=fourier_density(wavefunction, n_grid)


tracked_G=tp.G_vectors(N,a)
tracked_Gx=[]
tracked_Gy=[]
for p in range(len(tracked_G)):
    tracked_Gx.append(tracked_G[p][0])
    tracked_Gy.append(tracked_G[p][1])
tracked_index=[]
tracking_array=np.zeros((nt,len(tracked_G)))
for i in range(n_grid):
    for j in range(n_grid):
        if np.dot([grid.x_mesh[i][j],grid.y_mesh[i][j]],[grid.x_mesh[i][j],grid.y_mesh[i][j]])<=((a*N)**2):
            tracked_index.append([i,j])
        else:
            pass

for i in range(nt):
    wavefunction.fft()
    gpe.step_wavefunction(wavefunction, params)
    wavefunction.fft()
    wavefunction.ifft()
    wavefunction.atom_num=num_G
    #for k in range(len(tracked_index)):
        #tracking_array[i][k]=wavefunction.density()[tracked_index[k][0]][tracked_index[k][1]]

       




#print(grid.y_mesh[N][1])
final_k_density=fourier_density(wavefunction, n_grid)
    


#plt.imshow( initial_density , cmap = 'magma' )
plt.pcolor(grid.x_mesh,grid.y_mesh,initial_density)
plt.title( "Initial Density Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

#plt.imshow( initial_k_density , cmap = 'ocean' )
plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,initial_k_density)
plt.title( "Initial K-Space Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

final_density=wavefunction.density()
#plt.imshow( final_density , cmap = 'magma' )
plt.pcolor(grid.x_mesh,grid.y_mesh,final_density)
plt.title( "Final Density Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()


#plt.imshow( final_k_density , cmap = 'ocean' )
plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,final_k_density)
plt.title( "Final K-Space Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()
def order_parameter_calc(V,V_f,wavefunction,n_grid):
    real_amplitude=V*np.sum(wavefunction.density())
    fourier_amplitude=V_f*np.sum(fourier_density(wavefunction,n_grid))
    nzfrac=(fourier_amplitude-fourier_density(wavefunction,n_grid)[0][0])/(fourier_amplitude)

time_array=[]
for i in range(nt):
    time_array.append(i*dt)
plt.plot(time_array,tracking_array[:,0],marker="x",linestyle="none")

# =============================================================================
# plt.plot(grid.x_mesh,grid.y_mesh, marker="x", linestyle="none")
# plt.show()
# plt.plot(np.abs(init_grid),marker="x", linestyle="none")
# plt.show()
# plt.plot(real_vectors[0],real_vectors[1], marker="x", linestyle="none")
# plt.show()
# 
# =============================================================================


#print(np.dot((np.abs(np.array([wavefunction.fourier_plus_component[0][1],wavefunction.fourier_zero_component[0][1],wavefunction.fourier_minus_component[0][1]]))),np.abs(np.array([wavefunction.fourier_plus_component[0][1],wavefunction.fourier_zero_component[0][1],wavefunction.fourier_minus_component[0][1]]))))        
