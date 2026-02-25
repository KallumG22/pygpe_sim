# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 22:41:40 2026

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
def relax_single_component(nt,timestep,avg_density,h_bar,m,n_gridx,n_gridy,a,range_scale,g,v_mag):
    rows,cols=n_gridy,n_gridx
    dt=-1j*timestep
    #real_cell=a**2
    a_range=range_scale*a
    interaction=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
    space_grid=a
    grid_points = (n_gridx, n_gridy)
    grid_spacings = (space_grid, space_grid)
    grid = gpe.Grid(grid_points, grid_spacings)
    for i in range(n_gridx):
        grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
    for i in range(n_gridy):
        grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.wave_number=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    #four_diff=grid.fourier_x_mesh[n_gridx-1][0]-grid.fourier_x_mesh[n_gridy-2][0]
    cell_area=grid.grid_spacing_product
    num_particles=avg_density*(n_gridx*n_gridy)*cell_area
    kernel = pef.softcore_kernel(grid, a_range, v_mag)
    kernel_shifted = np.fft.ifftshift(kernel)
    #kernel_k =pef.kernel_fourier(grid, kernel)
    kernel_k = np.fft.fft2(kernel_shifted) * cell_area
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    params = {
    "g": g,
    "trap": interaction,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction = gpe.ScalarWavefunction(grid)
    wavefunction.add_noise(0, 1e-3)
    wavefunction.fft()
    wavefunction.atom_num=num_particles
    interaction=pef.real_tophat(wavefunction, kernel_k,grid)
    params = {
    "g": g,
    "trap": interaction,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction_t=[]
    time_array=[]
    energy_list=[]
    for i in range(nt):
        if type(dt)==complex:
            time_array.append(dt*i*1j)
        else:
            time_array.append(dt*i)
        wavefunction.fft()
        init_particle_number=wavefunction.atom_num
        scale=num_particles/init_particle_number
        wavefunction.component=wavefunction.component*np.sqrt(scale)
        wavefunction.fft()
        wavefunction.atom_num=num_particles
        interaction=pef.real_tophat(wavefunction, kernel_k,grid)
        params = {
        "g": g,
        "trap": interaction,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        gpe.step_wavefunction(wavefunction, params)
        wavefunction.fft()
        wavefunction.ifft()
        energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,cell_area,k_cell,h_bar))
        wavefunction_t.append(wavefunction)
        if i>2:       
            if np.abs((energy_list[i]-energy_list[i-1]))<(energy_list[i-1]*1e-10):
                break
    wavefunction_t=np.array(wavefunction_t)
    return [wavefunction_t, grid, time_array, energy_list,interaction]

def relax_single_component_with_vortex(wavefunction,grid,nt,timestep,h_bar,m,a,range_scale,g,v_mag,num_vortices):
    dt=-1j*timestep
    a_range=range_scale*a
    cell_area=grid.grid_spacing_product
    num_particles=wavefunction.atom_num
    kernel = pef.softcore_kernel(grid, a_range, v_mag)
    kernel_shifted = np.fft.ifftshift(kernel)
    kernel_k = np.fft.fft2(kernel_shifted) * cell_area
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    threshold=a_range
    vortices=vort.vortex_phase_profile(grid, num_vortices, threshold)
    wavefunction.apply_phase(vortices)
    wavefunction.fft()
    wavefunction.atom_num=num_particles
    interaction=pef.real_tophat(wavefunction, kernel_k,grid)
    params = {
    "g": g,
    "trap": interaction,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction_t=[]
    time_array=[]
    energy_list=[]
    for i in range(nt):
        if type(dt)==complex:
            time_array.append(dt*i*1j)
        else:
            time_array.append(dt*i)
        wavefunction.fft()
        init_particle_number=wavefunction.atom_num
        scale=num_particles/init_particle_number
        wavefunction.component=wavefunction.component*np.sqrt(scale)
        wavefunction.fft()
        wavefunction.atom_num=num_particles
        vortices=vort.vortex_phase_profile(grid, num_vortices, threshold)
        wavefunction.apply_phase(vortices)
        interaction=pef.real_tophat(wavefunction, kernel_k,grid)
        params = {
        "g": g,
        "trap": interaction,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        gpe.step_wavefunction(wavefunction, params)
        wavefunction.fft()
        wavefunction.ifft()
        energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,cell_area,k_cell,h_bar))
        wavefunction_t.append(wavefunction)
        if i>2:       
            if np.abs((energy_list[i]-energy_list[i-1]))<(energy_list[i-1]*1e-8):
                break
    wavefunction_t=np.array(wavefunction_t)
    return [wavefunction_t, grid, time_array, energy_list,interaction]

def real_time_evolve_single_comp(nt,dt,wavefunction,grid,perturbation_type,v_mag,m,g,h_bar,a,range_scale,num_vortices):
    cell_area=grid.grid_spacing_product
    real_cell=cell_area
    a_range=a*range_scale
    nx=grid.num_points_x
    ny=grid.num_points_y
    kernel = pef.softcore_kernel(grid, a_range, v_mag)
    kernel_shifted = np.fft.ifftshift(kernel)
    #kernel_k =pef.kernel_fourier(grid, kernel)
    kernel_k = np.fft.fft2(kernel_shifted) * cell_area
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    if perturbation_type=="Small Translation":
        k_testx = 2*np.pi / (grid.num_points_x * grid.grid_spacing_x)
        k_testy =2*np.pi / (grid.num_points_y * grid.grid_spacing_y)
        k_dot= (k_testx*grid.x_mesh)+(k_testy*grid.y_mesh)
        wavefunction.component=wavefunction.component*np.exp(-1j*k_dot)
        wavefunction_t=[]
        phi_t=[]
        time_array=[]
        energy_list=[]
        interaction=pef.real_tophat(wavefunction, kernel_k, grid)
        E0=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            phi_t.append(np.angle(wavefunction.component[grid.num_points_x//2, grid.num_points_y//2]))
            energy_list.append(pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar))
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t,phi_t,time_array]
    elif perturbation_type=="Magnitude":
        zero_k_index=pef.k_index_finder(grid, [0,0], grid.num_points_x,grid.num_points_y)
        Nk = np.abs(wavefunction.fourier_component)**2
        S_k = np.abs(Nk)**2 / np.sum(wavefunction.density())
        #S_k[int(zero_k_index[0]),int(zero_k_index[1])] = 0
        S_k[nx//2][ny//2]=0
        idx = np.unravel_index(np.argmax(S_k), S_k.shape)
        Gx, Gy = grid.fourier_x_mesh[idx], grid.fourier_y_mesh[idx]    
        delta = 1e-4
        phase = np.exp(1j * (Gx*grid.x_mesh + Gy*grid.y_mesh))
        wavefunction.component *= (1 + delta * phase)
        wavefunction_t=[]
        A_t = []
        time_array=[]
        interaction=pef.real_tophat(wavefunction, kernel_k, grid)
        E0=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            n = wavefunction.density()
            A_t.append(np.sum(n * phase.conj()) * cell_area)
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t, A_t, time_array]
    elif perturbation_type=="U Quench":    
        v_mag *= 1.02  
        A_t_Higgs = []
        time_array=[]
        energy_list=[]
        wavefunction_t=[]
        interaction=pef.real_tophat(wavefunction, kernel_k, grid)
        E0=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar))
            n = wavefunction.density()
            A_t_Higgs.append(np.std(wavefunction.density()))
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t,A_t_Higgs,time_array]
    elif perturbation_type=="Phase Twist":
        theta = 1e-3  # small twist
        Lx=grid.length_x
        Ly=grid.length_y
        psi= wavefunction.component
        psi_twisted = psi * np.exp(-1j * theta * ((grid.x_mesh/Lx)+(grid.y_mesh/Ly)))
        wavefunction.component = psi_twisted
        interaction=pef.real_tophat(wavefunction, kernel_k,grid)
        E0 = pef.Energy(wavefunction, grid, interaction, m, g,real_cell, k_cell, h_bar)
        time_array=[]
        energy_list=[]
        wavefunction_t=[]
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            psi= wavefunction.component
            psi_twisted = psi * np.exp(-1j * theta * ((grid.x_mesh/Lx)+(grid.y_mesh/Ly)))
            wavefunction.component = psi_twisted
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar))
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t, energy_list,time_array]
    elif perturbation_type=="Vortex":
        threshold=a_range
        vortices=vort.vortex_phase_profile(grid, num_vortices, threshold)
        wavefunction.apply_phase(vortices)
        interaction=pef.real_tophat(wavefunction, kernel_k, grid)
        E0=pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar)
        time_array=[]
        energy_list=[]
        wavefunction_t=[]
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            num_vortices=2
            threshold=a_range
            vortices=vort.vortex_phase_profile(grid, num_vortices, threshold)
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar))
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t, energy_list,time_array]
    else:
        time_array=[]
        energy_list=[]
        wavefunction_t=[]
        interaction=pef.real_tophat(wavefunction, kernel_k,grid)
        E0=pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar)
        for i in range(nt):
            if type(dt)==complex:
                time_array.append(dt*i*1j)
            else:
                time_array.append(dt*i)
            wavefunction.fft()
            interaction=pef.real_tophat(wavefunction, kernel_k,grid)
            params = {
            "g": g,
            "trap": interaction,
            # Time params
            "dt": dt,  # Numerical time step
            "nt": nt,  # Number of time steps
            "t": nt*i  # Current time
            }
            gpe.step_wavefunction(wavefunction, params)
            E=pef.Energy(wavefunction, grid, interaction, m, g, real_cell, k_cell, h_bar)
            re_scale=E0/E
            wavefunction.component*=(np.sqrt(re_scale))
            wavefunction.fft()
            wavefunction.ifft()
            energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar))
            wavefunction_t.append(wavefunction)
        wavefunction_t=np.array(wavefunction_t)
        return [wavefunction_t, energy_list,time_array]
        
# =============================================================================
# ground_state=relax_single_component(100000, 0.0001, 1, 1, 1, 40, 40, 0.5, 4, 0, 45)
# wavefunction1=ground_state[0][-1]
# wavefunction2=ground_state[0][-1]
# wavefunction3=ground_state[0][-1]
# wavefunction4=ground_state[0][-1]
# wavefunction5=ground_state[0][-1]
# wavefunction6=ground_state[0][-1]
# grid=ground_state[1]
# plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction1.density())
# plt.title("Ground State")
# plt.show()
# final_state1=real_time_evolve_single_comp(10000, 0.0001, wavefunction1, grid, "Small Translation", 45, 1, 0, 1, 0.5, 4)
# plt.pcolor(grid.x_mesh,grid.y_mesh,final_state1[0][-1].density())
# plt.title("Small Translation")
# plt.show()
# #final_state2=real_time_evolve_single_comp(10000, 0.0001, wavefunction2, grid, "Magnitude", 45, 1, 0, 1, 0.5, 4)
# #plt.pcolor(grid.x_mesh,grid.y_mesh,final_state2[0][-1].density())
# #plt.title("Magnitude")
# #plt.show()
# final_state3=real_time_evolve_single_comp(10000, 0.0001, wavefunction3, grid, "U Quench", 45, 1, 0, 1, 0.5, 4)
# plt.pcolor(grid.x_mesh,grid.y_mesh,final_state3[0][-1].density())
# plt.title("U Quench")
# plt.show()
# final_state4=real_time_evolve_single_comp(10000, 0.0001, wavefunction4, grid, "Phase Twist", 45, 1, 0, 1, 0.5, 4)
# plt.pcolor(grid.x_mesh,grid.y_mesh,final_state4[0][-1].density())
# plt.title("Phase Twist")
# plt.show()
# final_state5=real_time_evolve_single_comp(10000, 0.0001, wavefunction5, grid, "Vortex", 45, 1, 0, 1, 0.5, 4)
# plt.pcolor(grid.x_mesh,grid.y_mesh,final_state5[0][-1].density())
# plt.title("Vortex")
# plt.show()
# final_state6=real_time_evolve_single_comp(10000, 0.0001, wavefunction6, grid, "None", 45, 1, 0, 1, 0.5, 4)
# plt.pcolor(grid.x_mesh,grid.y_mesh,final_state6[0][-1].density())
# plt.title("None")
# plt.show()
# 
# =============================================================================

def G_index_finder(grid,a,scale,n_points):
    G_list=[]
    K_shift=np.abs((np.sqrt((grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2))-(2*np.pi/(scale*a))))
    for i in range(n_points):
        idx=np.unravel_index(np.argmin(K_shift), K_shift.shape)
        G_list.append(idx)
        K_shift[idx]=1e10
    return np.array(G_list)

def density_fluctuations(wavefunction):
    n = wavefunction.density()
    return n - np.mean(n)

def structure_factor(grid, delta_n):
    n_k = np.fft.fftn(delta_n)
    return np.abs(n_k)**2

def radial_average_Sk(Sk, dx, dy, nbins=100):
    """
    Radial average of 2D structure factor Sk(kx, ky)

    dx, dy = real-space grid spacings
    """

    Nx, Ny = Sk.shape

    kx = np.fft.fftfreq(Nx, d=dx) * 2*np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2*np.pi

    kx, ky = np.meshgrid(kx, ky, indexing="ij")
    k = np.sqrt(kx**2 + ky**2)

    k_flat = k.ravel()
    Sk_flat = Sk.ravel()

    k_max = k_flat.max()
    bins = np.linspace(0, k_max, nbins+1)

    k_centers = 0.5 * (bins[1:] + bins[:-1])
    Sk_radial = np.zeros(nbins)

    for i in range(nbins):
        mask = (k_flat >= bins[i]) & (k_flat < bins[i+1])
        if np.any(mask):
            Sk_radial[i] = Sk_flat[mask].mean()

    return k_centers, Sk_radial

def extract_k_star(k, Sk, k_min=None):
    if k_min is None:
        k_min = 0.5 * k.max() / len(k)

    mask = k > k_min
    k_star = k[mask][np.argmax(Sk[mask])]
    return k_star

def two_component_relaxation(nt,timestep,avg_density1,avg_density2,h_bar,m1,m2,n_gridx,n_gridy,a,range_scale1,range_scale2,range_scale3,g1,g2,v_mag1,v_mag2,v_mag3):
    rows,cols=n_gridy,n_gridx
    dt=-1j*timestep
    a_range1=range_scale1*a
    a_range2=range_scale2*a
    a_range3=range_scale3*a
    interaction1=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
    interaction2=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
    space_grid=a
    grid_points = (n_gridx, n_gridy)
    grid_spacings = (space_grid, space_grid)
    grid = gpe.Grid(grid_points, grid_spacings)
    for i in range(n_gridx):
        grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
    for i in range(n_gridy):
        grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.wave_number=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    cell_area=grid.grid_spacing_product
    num_particles1=avg_density1*(n_gridx*n_gridy)*cell_area
    num_particles2=avg_density2*(n_gridx*n_gridy)*cell_area
    kernel1 = pef.softcore_kernel(grid, a_range1, v_mag1)
    kernel_shifted1 = np.fft.ifftshift(kernel1)
    kernel_k1 = np.fft.fft2(kernel_shifted1) * cell_area
    U_k1 = cell_area * np.real(kernel_k1)
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    kernel2 = pef.softcore_kernel(grid, a_range2, v_mag2)
    kernel_shifted2 = np.fft.ifftshift(kernel2)
    kernel_k2 = np.fft.fft2(kernel_shifted2) * cell_area
    U_k2 = cell_area * np.real(kernel_k2)
    kernel3 = pef.softcore_kernel(grid, a_range3, v_mag3)
    kernel_shifted3 = np.fft.ifftshift(kernel3)
    kernel_k3 = np.fft.fft2(kernel_shifted3) * cell_area
    U_k3 = cell_area * np.real(kernel_k3)
    params1 = {
    "g": g1,
    "trap": interaction1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    params2 = {
    "g": g2,
    "trap": interaction2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction1 = gpe.ScalarWavefunction(grid)
    wavefunction1.add_noise(0, 1e-6)
    wavefunction1.fft()
    init_particle_number1=wavefunction1.atom_num
    scale1=num_particles1/init_particle_number1
    wavefunction1.component=wavefunction1.component*np.sqrt(scale1)
    wavefunction1.atom_num=num_particles1
    wavefunction1.fft()
    wavefunction2 = gpe.ScalarWavefunction(grid)
    wavefunction2.add_noise(0, 1e-6)
    wavefunction2.fft()
    init_particle_number2=wavefunction2.atom_num
    scale2=num_particles2/init_particle_number2
    wavefunction2.component=wavefunction2.component*np.sqrt(scale2)
    wavefunction2.atom_num=num_particles2
    wavefunction2.fft()
    interaction1=pef.real_tophat(wavefunction1, kernel_k1,grid)+pef.real_tophat(wavefunction2, kernel_k3,grid)
    interaction2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.real_tophat(wavefunction1, kernel_k3,grid)
    params1 = {
    "g": g1,
    "trap": interaction1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    params2 = {
    "g": g2,
    "trap": interaction2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction_t1=[]
    time_array=[]
    energy_list1=[]
    wavefunction_t2=[]
    energy_list2=[]
    total_energy_list=[]
    v1_list=[]
    v2_list=[]
    step_number=0
    converged=0
    for i in range(nt):
        if type(dt)==complex:
            time_array.append(dt*i*1j)
        else:
            time_array.append(dt*i)
        wavefunction1.fft()
        wavefunction2.fft()
        interaction1=pef.real_tophat(wavefunction1, kernel_k1,grid)+pef.real_tophat(wavefunction2, kernel_k3,grid)
        interaction2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.real_tophat(wavefunction1, kernel_k3,grid) 
        params1 = {
        "g": g1,
        "trap": interaction1,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        params2 = {
        "g": g2,
        "trap": interaction2,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        gpe.step_wavefunction(wavefunction1, params1)
        gpe.step_wavefunction(wavefunction2, params2)
        E1=pef.Energy(wavefunction1,grid,interaction1,m1,g1,cell_area,k_cell,h_bar)
        E2=pef.Energy(wavefunction2,grid,interaction2,m2,g2,cell_area,k_cell,h_bar)
        energy_list1.append(E1)
        energy_list2.append(E2)
        wavefunction1.fft()
        wavefunction2.fft()
        wavefunction1.ifft()
        wavefunction2.ifft()
        init_particle_number1=wavefunction1.atom_num
        scale1=num_particles1/init_particle_number1
        wavefunction1.component=wavefunction1.component*np.sqrt(scale1)
        wavefunction1.fft()
        wavefunction1.atom_num=num_particles1
        init_particle_number2=wavefunction2.atom_num
        scale2=num_particles2/init_particle_number2
        wavefunction2.component=wavefunction2.component*np.sqrt(scale2)
        wavefunction2.atom_num=num_particles2
        wavefunction2.fft()
        wavefunction_t1.append(wavefunction1)
        wavefunction_t2.append(wavefunction2)
        v1_list.append(interaction1)
        v2_list.append(interaction2)
        step_number+=1
        total_energy_list.append(E1+E2)
        if i>2:
            if np.abs((total_energy_list[i]-total_energy_list[i-1]))<(total_energy_list[i-1]*1e-10):
                converged=1
                break
    return [wavefunction_t1,wavefunction_t2, grid, time_array, total_energy_list,energy_list1,energy_list2,step_number,converged,v1_list,v2_list]

def K_index_mask(grid,K_order):
    K_shift=np.abs((np.sqrt((grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2))-K_order))
    mask=K_shift>=0.1
    return mask

def superfluid_fraction_twist(wf,wf_other, v_grid, grid, m, hbar,g,kernel_k_intra,kernel_k_inter):
    qx = 2*np.pi / (grid.length_x * 20)
    qy = 2*np.pi / (grid.length_y * 20)
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    real_cell=grid.grid_spacing_product
    E_0=pef.Energy(wf,grid,v_grid,m,g,real_cell,k_cell,hbar)
    x=grid.x_mesh
    y=grid.y_mesh
    phasex=np.exp(1j*qx*x)
    inv_phasex=np.exp(-1j*qx*x)
    phasey=np.exp(1j*qy*y)
    inv_phasey=np.exp(-1j*qy*y)
    wf.component=wf.component*phasex
    trapx=pef.real_tophat(wf, kernel_k_intra,grid)+pef.real_tophat(wf_other, kernel_k_inter,grid)
    E_qx=pef.Energy(wf,grid,trapx,m,g,real_cell,k_cell,hbar)
    Nx=real_cell * np.sum(np.abs(wf.component**2))
    wf.component=wf.component*inv_phasex
    wf.component=wf.component*phasey
    trapy=pef.real_tophat(wf, kernel_k_intra,grid)+pef.real_tophat(wf_other, kernel_k_inter,grid)
    E_qy=pef.Energy(wf,grid,trapy,m,g,real_cell,k_cell,hbar)
    Ny=real_cell * np.sum(np.abs(wf.component**2))
    wf.component=wf.component*inv_phasey
    #fs_x = (2*m / ((hbar**2) * Nx)) * (E_qx - E_0) / qx**2
    #fs_y = (2*m / ((hbar**2) * Ny)) * (E_qy - E_0) / qy**2
    fs_x = (E_qx - E_0) / E_qx
    fs_y = (E_qy - E_0) / E_qy
    return np.array([fs_x,fs_y])

def superfluid_fraction_twist_one_component(wf, v_grid, grid, m, hbar,g,kernel_k):
    qx = 2*np.pi / (grid.length_x * 20)
    qy = 2*np.pi / (grid.length_y * 20)
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    real_cell=grid.grid_spacing_product
    E_0=pef.Energy(wf,grid,v_grid,m,g,real_cell,k_cell,hbar)
    x=grid.x_mesh
    y=grid.y_mesh
    phasex=np.exp(1j*qx*x)
    inv_phasex=np.exp(-1j*qx*x)
    phasey=np.exp(1j*qy*y)
    inv_phasey=np.exp(-1j*qy*y)
    wf.component=wf.component*phasex
    trapx=pef.real_tophat(wf, kernel_k,grid)
    E_qx=pef.Energy(wf,grid,trapx,m,g,real_cell,k_cell,hbar)
    Nx=real_cell * np.sum(np.abs(wf.component**2))
    wf.component=wf.component*inv_phasex
    wf.component=wf.component*phasey
    trapy=pef.real_tophat(wf, kernel_k,grid)
    E_qy=pef.Energy(wf,grid,trapy,m,g,real_cell,k_cell,hbar)
    Ny=real_cell * np.sum(np.abs(wf.component**2))
    wf.component=wf.component*inv_phasey
    #fs_x = (2*m / ((hbar**2) * Nx)) * (E_qx - E_0) / qx**2
    #fs_y = (2*m / ((hbar**2) * Ny)) * (E_qy - E_0) / qy**2
    fs_x = (E_qx - E_0) / E_qx
    fs_y = (E_qy - E_0) / E_qy
    return np.array([fs_x,fs_y])

def supersolid_fraction_and_lattice_constant(wf,dx,dy,grid):
    dens_fluc=density_fluctuations(wf)
    Nk=np.abs(wf.fourier_component)**2
    ring=Nk.copy()
    S_k=structure_factor(grid,dens_fluc)
    stats=radial_average_Sk(S_k, dx, dy)
    k_centres=stats[0]
    S_k_radial=stats[1]
    k_peak=extract_k_star(k_centres, S_k_radial)
    a=(2*np.pi/k_peak)
    ring_mask=K_index_mask(grid, k_peak)
    ring[ring_mask]=0
    f_ss=np.sum(ring)/np.sum(Nk)
    return np.array([a,f_ss])
    
        
def two_component_relaxation_delta(nt,timestep,avg_density1,avg_density2,h_bar,m1,m2,n_gridx,n_gridy,a,range_scale1,range_scale2,range_scale3,g1,g2,v_mag1,v_mag2,v_mag3):
    rows,cols=n_gridy,n_gridx
    dt=-1j*timestep
    a_range1=range_scale1*a
    a_range2=range_scale2*a
    a_range3=range_scale3*a
    interaction1=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
    interaction2=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
    space_grid=a
    grid_points = (n_gridx, n_gridy)
    grid_spacings = (space_grid, space_grid)
    grid = gpe.Grid(grid_points, grid_spacings)
    for i in range(n_gridx):
        grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
    for i in range(n_gridy):
        grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.wave_number=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    cell_area=grid.grid_spacing_product
    num_particles1=avg_density1*(n_gridx*n_gridy)*cell_area
    num_particles2=avg_density2*(n_gridx*n_gridy)*cell_area
    kernel1 = pef.softcore_kernel(grid, a_range1, v_mag1)
    kernel_shifted1 = np.fft.ifftshift(kernel1)
    kernel_k1 = np.fft.fft2(kernel_shifted1) * cell_area
    U_k1 = cell_area * np.real(kernel_k1)
    k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y
    kernel2 = pef.softcore_kernel(grid, a_range2, v_mag2)
    kernel_shifted2 = np.fft.ifftshift(kernel2)
    kernel_k2 = np.fft.fft2(kernel_shifted2) * cell_area
    U_k2 = cell_area * np.real(kernel_k2)
    kernel3 = pef.softcore_kernel(grid, a_range3, v_mag3)
    kernel_shifted3 = np.fft.ifftshift(kernel3)
    kernel_k3 = np.fft.fft2(kernel_shifted3) * cell_area
    U_k3 = cell_area * np.real(kernel_k3)
    params1 = {
    "g": g1,
    "trap": interaction1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    params2 = {
    "g": g2,
    "trap": interaction2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction1 = gpe.ScalarWavefunction(grid)
    wavefunction1.add_noise(0, 1e-6)
    wavefunction1.fft()
    init_particle_number1=wavefunction1.atom_num
    scale1=num_particles1/init_particle_number1
    wavefunction1.component=wavefunction1.component*np.sqrt(scale1)
    wavefunction1.atom_num=num_particles1
    wavefunction1.fft()
    wavefunction2 = gpe.ScalarWavefunction(grid)
    wavefunction2.add_noise(0, 1e-6)
    wavefunction2.fft()
    init_particle_number2=wavefunction2.atom_num
    scale2=num_particles2/init_particle_number2
    wavefunction2.component=wavefunction2.component*np.sqrt(scale2)
    wavefunction2.atom_num=num_particles2
    wavefunction2.fft()
    interaction1=pef.real_tophat(wavefunction1, kernel_k1,grid)+pef.delta_int(wavefunction2, v_mag3)
    interaction2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.delta_int(wavefunction1, v_mag3)
    params1 = {
    "g": g1,
    "trap": interaction1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    params2 = {
    "g": g2,
    "trap": interaction2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": 0  # Current time
    }
    wavefunction_t1=[]
    time_array=[]
    energy_list1=[]
    wavefunction_t2=[]
    energy_list2=[]
    total_energy_list=[]
    v1_list=[]
    v2_list=[]
    step_number=0
    converged=0
    for i in range(nt):
        if type(dt)==complex:
            time_array.append(dt*i*1j)
        else:
            time_array.append(dt*i)
        wavefunction1.fft()
        wavefunction2.fft()
        interaction1=pef.real_tophat(wavefunction1, kernel_k1,grid)+pef.delta_int(wavefunction2, v_mag3)
        interaction2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.delta_int(wavefunction1, v_mag3) 
        params1 = {
        "g": g1,
        "trap": interaction1,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        params2 = {
        "g": g2,
        "trap": interaction2,
        # Time params
        "dt": dt,  # Numerical time step
        "nt": nt,  # Number of time steps
        "t": nt*i  # Current time
        }
        gpe.step_wavefunction(wavefunction1, params1)
        gpe.step_wavefunction(wavefunction2, params2)
        E1=pef.Energy(wavefunction1,grid,interaction1,m1,g1,cell_area,k_cell,h_bar)
        E2=pef.Energy(wavefunction2,grid,interaction2,m2,g2,cell_area,k_cell,h_bar)
        energy_list1.append(E1)
        energy_list2.append(E2)
        wavefunction1.fft()
        wavefunction2.fft()
        wavefunction1.ifft()
        wavefunction2.ifft()
        init_particle_number1=wavefunction1.atom_num
        scale1=num_particles1/init_particle_number1
        wavefunction1.component=wavefunction1.component*np.sqrt(scale1)
        wavefunction1.fft()
        wavefunction1.atom_num=num_particles1
        init_particle_number2=wavefunction2.atom_num
        scale2=num_particles2/init_particle_number2
        wavefunction2.component=wavefunction2.component*np.sqrt(scale2)
        wavefunction2.atom_num=num_particles2
        wavefunction2.fft()
        wavefunction_t1.append(wavefunction1)
        wavefunction_t2.append(wavefunction2)
        v1_list.append(interaction1)
        v2_list.append(interaction2)
        step_number+=1
        total_energy_list.append(E1+E2)
        if i>2:
            if np.abs((total_energy_list[i]-total_energy_list[i-1]))<(total_energy_list[i-1]*1e-10):
                converged=1
                break
    return [wavefunction_t1,wavefunction_t2, grid, time_array, total_energy_list,energy_list1,energy_list2,step_number,converged,v1_list,v2_list]
       
def extract_roton_static(wavefunction, grid, real_cell, nbins=200):

    density = wavefunction.density()
    Ntot = np.sum(density) * real_cell

    # FFT of density
    density_k = np.fft.fftn(density)
    S_k = (np.abs(density_k)**2) / Ntot

    # Build k magnitude grid
    kx = grid.fourier_x_mesh
    ky = grid.fourier_y_mesh
    k_mag = np.sqrt(kx**2 + ky**2)

    # Flatten for radial averaging
    k_flat = k_mag.flatten()
    S_flat = S_k.flatten()

    bins = np.linspace(0, k_flat.max(), nbins)
    digitized = np.digitize(k_flat, bins)

    S_radial = np.array([
        S_flat[digitized == i].mean()
        for i in range(1, len(bins))
        if np.any(digitized == i)
    ])

    k_centers = 0.5*(bins[1:] + bins[:-1])[:len(S_radial)]

    # Ignore k=0
    idx = np.argmax(S_radial[1:]) + 1

    k_star = k_centers[idx]

    return k_star, k_centers, S_radial

def extract_roton_dynamic(n_t, grid, dt):

    Nt = n_t.shape[0]

    # Spatial FFT for each time slice
    rho_k_t = np.fft.fftn(n_t, axes=(1,2))

    # Temporal FFT
    S_kw = np.abs(np.fft.fft(rho_k_t, axis=0))**2

    omega = np.fft.fftfreq(Nt, dt) * 2*np.pi

    kx = grid.fourier_x_mesh
    ky = grid.fourier_y_mesh
    k_mag = np.sqrt(kx**2 + ky**2)

    # Radial averaging of ω peaks
    dispersion = []

    for i in range(k_mag.shape[0]):
        for j in range(k_mag.shape[1]):
            spectrum = S_kw[:, i, j]
            peak_idx = np.argmax(spectrum[1:]) + 1
            dispersion.append((k_mag[i,j], abs(omega[peak_idx])))

    dispersion = np.array(dispersion)

    # Bin in k
    k_vals = dispersion[:,0]
    omega_vals = dispersion[:,1]

    bins = np.linspace(0, k_vals.max(), 150)
    digitized = np.digitize(k_vals, bins)

    omega_radial = np.array([
        omega_vals[digitized == i].mean()
        for i in range(1, len(bins))
        if np.any(digitized == i)
    ])

    k_centers = 0.5*(bins[1:] + bins[:-1])[:len(omega_radial)]

    # Roton gap
    idx = np.argmin(omega_radial[1:]) + 1

    return k_centers[idx], omega_radial[idx], k_centers, omega_radial

def scan_roton_vs_U(U_list, threshold=1e-3):

    roton_gaps = []

    for U in U_list:
        info = relax_single_component(100000,0.001,1,1,1,40,40,0.5,4,0,U)  #  imaginary-time solver
        wavefunction=info[0][-1]
        grid=info[1]
        real_cell=grid.grid_spacing_product
        k_star, k_vals, S_vals = extract_roton_static(wavefunction, grid, real_cell)

        # crude gap proxy: peak height
        gap_proxy = 1 / np.max(S_vals)

        roton_gaps.append(gap_proxy)

        print("U =", U, "gap proxy =", gap_proxy)

    roton_gaps = np.array(roton_gaps)

    # detect critical U
    crit_idx = np.argmin(roton_gaps)

    return U_list[crit_idx], roton_gaps    