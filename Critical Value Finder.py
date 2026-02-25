# -*- coding: utf-8 -*-
"""
Created on Thu Dec  4 00:01:47 2025

@author: kallu
"""

import pygpe.scalar as gpe
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt
import Triangular_lattice_initialisation as tp
import potential_evolution_functions as pef

 
#h_bar=(6.626*1e-34)/(2*np.pi)
h_bar=1
N=1
n_grid=10*(N+1)
nt=100
dt=1j
g=0
m=1
Z=int(100)
W=int(100)
#v0=1
crit_ratio=41
rows, cols = n_grid, n_grid
trap=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
final_energy_list=[]
final_nz_frac_list=[]
b_lambda=[[],[]]


for z in range(Z):
    crit_ratio=35+(z/10)
    for w in range(W):
        a = 1e-8+(w*2*1e-8)
        fudge=a*1e-4
        b=(4*np.pi)/(a*np.sqrt(3))
        a_range=a*1e-1
        G_vectors = tp.G_vectors(N,b)
        real_vectors=tp.G_vectors(N,a)
        zero_vector=tp.G_vectors(0,a)
        zero_k_vectors=tp.G_vectors(0,b)
        num_G = len(G_vectors)
        alpha0 = np.exp(1j*np.random.rand(num_G))
        space_grid=a
        ft_space=b
        grid_points = (n_grid, n_grid)
        grid_spacings = (space_grid, space_grid)
        ft_spacings=(ft_space,ft_space)
        grid = gpe.Grid(grid_points, grid_spacings)# Creates our grid object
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

        for i in range(n_grid):
            for j in range(n_grid):
                T_k=[[(np.sqrt(3)/2),0],[(-0.5),1]]
                K=[(b/f_space_x_original)*grid.fourier_x_mesh[i][j],(b/f_space_y_original)*grid.fourier_y_mesh[i][j]]
                K_tri=np.matmul(T_k,K)
                grid.fourier_x_mesh[i][j]=K_tri[0]
                grid.fourier_y_mesh[i][j]=K_tri[1]
                

        real_cell=np.linalg.det(T)*(a**2)
        k_cell=np.linalg.det(T_k)*(b**2)

        params = {
        "g": g,
        "trap": trap,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": 0  # Current time
        }


        init_grid = np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
        k_init_grid=np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
        # =============================================================================
        # counter=0
        # for i in range(n_grid):
        #     for k in range(n_grid):
        #         #init_grid[i][k]=np.array([k,i])
        #         #X=[[grid.x_mesh[i][k]],[grid.y_mesh[i][k]]]
        #         #init_grid[i][k]=tp.rand_initialising_func(zero_k_vectors, X, alpha0)
        #         K=[grid.fourier_x_mesh[i][k],grid.fourier_y_mesh[i][k]]
        #         if (np.dot((K),(K)))-(((N*b)**2))<=fudge:
        #             k_init_grid[i][k]=(1/num_G)*alpha0[counter]
        #             counter+=1
        # =============================================================================

        for i in range(n_grid):
            for k in range(n_grid):
                K=[grid.fourier_x_mesh[i][k],grid.fourier_y_mesh[i][k]]
                if (np.dot((K),(K)))<=fudge:
                    k_init_grid[i][k]=np.exp(j*np.random.rand())
                    
                
                
                
        # =============================================================================
        # test=pef.real_index_finder(grid, real_vectors, n_grid, 1e-6)         
        # print(pef.real_index_finder(grid, real_vectors, n_grid, 1e-6))
        # =============================================================================

        zero_index=[]
        for i in range(n_grid):
            for j in range(n_grid):
                X=grid.x_mesh[i][j]
                Y=grid.y_mesh[i][j]
                R=(X**2)+(Y**2)
                if R<=(a*1e-3)**2:
                    zero_index.append([i,j])
                else:
                    pass
                    

        #print(init_grid)
        #initial_wfn
        wavefunction = gpe.ScalarWavefunction(grid)
        #wavefunction.set_wavefunction(init_grid)
        wavefunction.fourier_component=k_init_grid
        initial_k_density_component=wavefunction.fourier_component
        initial_k_density=np.abs(initial_k_density_component)
        wavefunction.ifft()
        #wavefunction.add_noise(0, 0)
        wavefunction.fft()
        initial_density=wavefunction.density()
        number=real_cell*(np.sum(wavefunction.density()))
        Area=real_cell*(n_grid**2)
        num_density=number/Area
        v0_m=crit_ratio*(h_bar**2)/(np.pi*(a_range**4)*num_density)
        v0=v0_m/m
        wavefunction.atom_num=real_cell*(np.sum(wavefunction.density()))
        trap=pef.real_tophat(wavefunction, grid, trap, a_range, v0, n_grid, zero_vector)
        params = {
        "g": g,
        "trap": trap,
        # Time params
        "dt": j*dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": 0  # Current time
        }
        



        tracked_G=tp.real_vectors(N,a)
        tracked_FG=tp.G_vectors(N,b)
        tracked_Gx=[]
        tracked_Gy=[]
        tracked_Fx=[]
        tracked_Fy=[]
        for p in range(len(tracked_G)):
            tracked_Gx.append(tracked_G[p][0])
            tracked_Gy.append(tracked_G[p][1])
            tracked_Fx.append(tracked_FG[p][0])
            tracked_Fy.append(tracked_FG[p][1])
        tracked_index=[]
        tracking_array=np.zeros((nt,len(tracked_G)))
        tracking_array_F=np.zeros((nt,len(tracked_FG)))
        for i in range(n_grid):
            for j in range(n_grid):
                if np.dot([grid.x_mesh[i][j],grid.y_mesh[i][j]],[grid.x_mesh[i][j],grid.y_mesh[i][j]])<=((a*N)**2):
                    tracked_index.append([i,j])
                else:
                    pass


                
        atom_number=[]      
        time_array=[]
        nzfrac_list=np.zeros(nt)
        energy_list=np.zeros(nt)
        for i in range(nt):
            time_array.append(i*dt)
            wavefunction.fft()
            trap=pef.real_tophat(wavefunction, grid, trap, a, v0, n_grid, zero_vector)
            params = {
            "g": g,
            "trap": trap,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            energy_list[i]=pef.Energy(wavefunction,grid,trap,n_grid,m,g,real_cell,k_cell,h_bar)
            nzfrac_list[i]=pef.nzfrac(wavefunction,n_grid,zero_index[0])
            gpe.step_wavefunction(wavefunction, params)
            wavefunction.fft()
            wavefunction.ifft()
            atom_number.append(real_cell*np.sum(wavefunction.density()))
            if np.abs((nzfrac_list[i]-nzfrac_list[i-1]))<=(nzfrac_list[i]*1e-6):
                final_energy_list.append(pef.Energy(wavefunction,grid,trap,n_grid,m,g,real_cell,k_cell,h_bar))
                final_nz_frac_list.append(pef.nzfrac(wavefunction,n_grid,zero_index[0]))
                b_lambda[0].append(crit_ratio)
                b_lambda[1].append(b)
                break

b_lambda[0]=np.arange(35,35+Z/10,0.1)
a_list=np.arange(1e-8,1e-8+(W*2*1e-8),2*1e-8)
b_lambda[1]=(4*np.pi)/(a_list*np.sqrt(3))

plt.plot(final_nz_frac_list,final_energy_list,marker="x",linestyle="none")
plt.xlabel("nzfrac")
plt.ylabel("Energy")
plt.title("Energy vs Final nzfrac before convergence")
plt.show()


L=np.meshgrid(b_lambda[0],b_lambda[0])
B=np.meshgrid(b_lambda[1],b_lambda[1])
E=np.array([[0.0 for _ in range(len(b_lambda[0]))] for _ in range(len(b_lambda[0]))])
NZ=np.array([[0.0 for _ in range(len(b_lambda[0]))] for _ in range(len(b_lambda[0]))])
for i in range(len(b_lambda[0])):
    for j in range(len(b_lambda[1])):
        E[i][j]=final_energy_list[(10*i)+j]
        NZ[i][j]=final_nz_frac_list[(10*i)+j]

plt.pcolor(L[0],B[1],E)
plt.xlabel("Lambda")
plt.ylabel("Reciprocal lattice spacing")
plt.title("Energy Landscape")
plt.colorbar()
plt.show()

plt.pcolor(L[0],B[1],NZ)
plt.xlabel("Lambda")
plt.ylabel("Reciprocal lattice spacing")
plt.title("nzfrac Landscape")
plt.colorbar()
plt.show()



                


       

    
