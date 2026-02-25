# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 15:45:56 2026

@author: kallu
"""
import pygpe.scalar as gpe
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt
import Triangular_lattice_initialisation as tp
import potential_evolution_functions as pef
import winsound
import pygpe.shared.vortices as vort
import matplotlib.animation as animation
import wavefunction_evolution_functions as wef
time_step=0.0001
imag=-1j
real=1 
avg_density1=1
avg_density2=1
#h_bar=(6.626*1e-34)/(2*np.pi)
h_bar=1
N=1
a = 0.5
n_grid=20*(N+1)
real_cell=a**2
num_particles1=avg_density1*(n_grid**2)*real_cell
num_particles2=avg_density2*(n_grid**2)*real_cell
fudge=a*1e-4
b=(2*np.pi)/a
a1_scale=4
a2_scale=4
a3_scale=4
a1_range=a1_scale*a
a2_range=a2_scale*a
a3_range=a3_scale*a
nt=100000
dt=time_step*imag
g1=0
g2=0
g3=0.1
m1=1
m2=1
#v0=1
v_mag1=45
v_mag2=45
v_mag3=0
rows, cols = n_grid, n_grid
trap1=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
trap2=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])

space_grid=a
ft_space=b
grid_points = (n_grid, n_grid)
grid_spacings = (space_grid, space_grid)
ft_spacings=(ft_space,ft_space)
grid = gpe.Grid(grid_points, grid_spacings)
mask11 = (grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2) <= 0.8*(2*np.pi/(a1_range))
mask22=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2) <= 0.8*(2*np.pi/(a2_range))
mask12=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2) <= 0.8*(2*np.pi/(a3_range))
mask3 = (grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2) >= (2*np.pi/(2*a))
G_vectors = tp.G_vectors(N,b)
real_vectors=tp.G_vectors(N,a)
zero_vector=tp.G_vectors(0,a)
zero_k_vectors=tp.G_vectors(0,b)
num_G = len(G_vectors)
for i in range(n_grid):
    grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
grid.wave_number=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
four_diff=grid.fourier_x_mesh[n_grid-1][0]-grid.fourier_x_mesh[n_grid-2][0]
grid_R=(grid.x_mesh**2)+(grid.y_mesh**2)
cell_area=grid.grid_spacing_product

kernel1 = pef.softcore_kernel(grid, a1_range, v_mag1)
kernel1_shifted = np.fft.ifftshift(kernel1)
kernel_k1 = np.fft.fft2(kernel1_shifted) * cell_area
U_k1 = cell_area * np.real(kernel_k1)
K1=grid.wave_number
print("Kernel 1 integral:", np.sum(kernel1) * cell_area)

kernel2 = pef.softcore_kernel(grid, a2_range, v_mag2)
kernel_shifted2 = np.fft.ifftshift(kernel2)
kernel_k2 = np.fft.fft2(kernel_shifted2) * cell_area
U_k2 = cell_area * np.real(kernel_k2)
K2=grid.wave_number
print("Kernel 2 integral:", np.sum(kernel2) * cell_area)

kernel3 = pef.softcore_kernel(grid, a3_range, v_mag3)
kernel_shifted3 = np.fft.ifftshift(kernel3)
kernel_k3 = np.fft.fft2(kernel_shifted3) * cell_area
U_k3 = cell_area * np.real(kernel_k3)
K3=grid.wave_number
print("Kernel 3 integral:", np.sum(kernel3) * cell_area)
b=grid.fourier_spacing_x
scale1=a1_range/a
scale2=a2_range/a
G_vectors_range1 = tp.G_vectors(N,b/scale1)
G_vectors_range2 = tp.G_vectors(N,b/scale2)
G_vectors_grid=tp.G_vectors(N,b)
real_vectors_range1=tp.G_vectors(N,a1_range)
real_vectors_range2=tp.G_vectors(N,a2_range)
real_vectors_grid=tp.G_vectors(N,a)
tracked_real_grid=[]
tracked_real_range1=[]
tracked_real_range2=[]
tracked_k_grid=[]
tracked_k_range1=[]
tracked_k_range2=[]
for i in range(num_G):
    tracked_real_grid.append(pef.real_index_finder(grid, real_vectors_grid[i], n_grid, fudge))
    tracked_real_range1.append(pef.real_index_finder(grid, real_vectors_range1[i], n_grid, fudge))
    tracked_k_grid.append(pef.real_index_finder(grid, G_vectors_grid[i], n_grid, fudge))
    tracked_k_range1.append(pef.real_index_finder(grid, G_vectors_range1[i], n_grid, fudge))
    tracked_k_range2.append(pef.real_index_finder(grid, G_vectors_range2[i], n_grid, fudge))
    tracked_real_range2.append(pef.real_index_finder(grid, real_vectors_range2[i], n_grid, fudge))

for i in range(n_grid):
    for j in range(n_grid):
        if grid_R[i][j]==0.0:
            zero_index=[i,j]
        if grid.wave_number[i][j]==0.0:
            zero_k_index=[i,j]
            
real_cell=grid.grid_spacing_product
k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y

params1 = {
"g": g1,
"trap": trap1,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}

params2 = {
"g": g2,
"trap": trap2,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}

#k_init_grid=np.array([[(1*np.exp(np.random.rand()*1j)) for _ in range(cols)] for _ in range(rows)])
#k_init_grid[zero_k_index[0],zero_k_index[1]]=np.exp(np.random.rand()*1j)
wavefunction1=gpe.ScalarWavefunction(grid)
wavefunction1.add_noise(0, 1e-6)
wavefunction1.fft()
wavefunction2=gpe.ScalarWavefunction(grid)
wavefunction2.add_noise(0, 1e-6)
wavefunction2.fft()
init_particle_number1=wavefunction1.atom_num
scale1=num_particles1/init_particle_number1
wavefunction1.component=wavefunction1.component*np.sqrt(scale1)
wavefunction1.fft()
wavefunction1.atom_num=num_particles1
init_particle_number2=wavefunction2.atom_num
scale2=num_particles2/init_particle_number2
wavefunction2.component=wavefunction2.component*np.sqrt(scale2)
wavefunction2.fft()
wavefunction2.atom_num=num_particles2
#wavefunction1.fourier_component=k_init_grid
#wavefunction2.fourier_component=k_init_grid
initial_k_density_component1=wavefunction1.fourier_component
initial_k_density_component2=wavefunction2.fourier_component
initial_k_density1=np.abs(initial_k_density_component1)**2
initial_k_density2=np.abs(initial_k_density_component2)**2
wavefunction1.ifft()
wavefunction2.ifft()
initial_density1=wavefunction1.density()
initial_density2=wavefunction2.density()
#v0_m=crit_ratio*(h_bar**2)/(np.pi*(a_range**4)*num_density)
#v0=v0_m/m
v1=v_mag1
v2=v_mag2
v3=v_mag3
trap1=pef.real_tophat(wavefunction1, kernel_k2,grid)+pef.real_tophat(wavefunction2, kernel_k3,grid)+pef.delta_int(wavefunction2, g3)
trap2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.real_tophat(wavefunction1, kernel_k3,grid)+pef.delta_int(wavefunction1, g3) 
params1 = {
"g": g1,
"trap": trap1,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}
params2 = {
"g": g2,
"trap": trap2,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}

species_1_realt=[]
species_2_realt=[]
total_realt=[]
spin_realt=[]
species_1_kt=[]
species_2_kt=[]
total_kt=[]
spin_kt=[]
atom_number1=[]      
time_array=[]
spin_time_array=[]
nzfrac_list1=[]
energy_list1=[]
atom_number2=[]      
nzfrac_list2=[]
energy_list2=[]
total_energy_list=[]
chem_pot1=[]
chem_pot2=[]
step_number=0
keep_going=0
steps_beyond_use=[]
condensate_list1=[]
condensate_list2=[]
condensate_list3=[]
condensate_list4=[]
sff_list1x=[]
sff_list1y=[]
ssf_list1=[]
fourier_computed_lattice_constant_list1=[]
sff_list2x=[]
sff_list2y=[]
ssf_list2=[]
ssf_list3=[]
ssf_list4=[]
mixing_t=[]
mixing_fraction_t=[]
fourier_computed_lattice_constant_list2=[]
fourier_computed_lattice_constant_list3=[]
fourier_computed_lattice_constant_list4=[]
#while i<=nt and keep_going==0:
G_list1=wef.G_index_finder(grid, a, a1_scale, 12)
G_list2=wef.G_index_finder(grid, a, a2_scale, 12)
G_list3=wef.G_index_finder(grid, a, a3_scale, 12)
K_list1=[]
K_list2=[]
K_list3=[]
for i in range(len(G_list1)):
    K_list1.append(np.array([grid.fourier_x_mesh[G_list1[i][0]][G_list1[i][1]],grid.fourier_y_mesh[G_list1[i][0]][G_list1[i][1]]]))
K_list1=np.array(K_list1)
for i in range(len(G_list2)):
    K_list2.append(np.array([grid.fourier_x_mesh[G_list2[i][0]][G_list2[i][1]],grid.fourier_y_mesh[G_list2[i][0]][G_list2[i][1]]]))
K_list2=np.array(K_list2)
for i in range(len(G_list3)):
    K_list3.append(np.array([grid.fourier_x_mesh[G_list3[i][0]][G_list3[i][1]],grid.fourier_y_mesh[G_list3[i][0]][G_list3[i][1]]]))
K_list3=np.array(K_list3)
phase1_t=[]
phase2_t=[]
phase_diff_t=[]
print("Total norm:", np.sum(wavefunction1.density())*real_cell)
N_prod=grid.num_points_x*grid.num_points_y
print("Total k norm:", np.sum((np.abs((wavefunction1.fourier_component)**2)/(4*N_prod))))
for i in range(nt):
    if type(dt)==complex:
        time_array.append(dt*i*1j)
    else:
        time_array.append(dt*i)
    wavefunction1.fft()
    wavefunction2.fft()
    trap1=pef.real_tophat(wavefunction1, kernel_k1,grid)+pef.real_tophat(wavefunction2, kernel_k3,grid)+pef.delta_int(wavefunction2, g3)
    trap2=pef.real_tophat(wavefunction2, kernel_k2,grid)+pef.real_tophat(wavefunction1, kernel_k3,grid)+pef.delta_int(wavefunction1, g3) 
    params1 = {
    "g": g1,
    "trap": trap1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": nt*i  # Current time
    }
    params2 = {
    "g": g2,
    "trap": trap2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": nt*i  # Current time
    }
    previous_wavefunction1=wavefunction1.component
    previous_wavefunction2=wavefunction2.component
    gpe.step_wavefunction(wavefunction1, params1)
    gpe.step_wavefunction(wavefunction2, params2)
    energy_list1.append(pef.Energy(wavefunction1,grid,trap1,m1,g1,real_cell,k_cell,h_bar))
    energy_list2.append(pef.Energy(wavefunction2,grid,trap2,m2,g2,real_cell,k_cell,h_bar))
    nzfrac_list1.append(pef.nzfrac(wavefunction1,n_grid,zero_index))
    nzfrac_list2.append(pef.nzfrac(wavefunction2,n_grid,zero_index))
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
    wavefunction2.fft()
    wavefunction2.atom_num=num_particles2
    U0_numeric1 = np.sum(kernel1) * cell_area
    chem_pot1.append(avg_density1*U0_numeric1)
    U0_numeric2 = np.sum(kernel2) * cell_area
    chem_pot2.append(avg_density2*U0_numeric2)
    atom_number1.append(real_cell*np.sum(wavefunction1.density()))
    atom_number2.append(real_cell*np.sum(wavefunction2.density()))
    total_energy_list.append(pef.Energy(wavefunction1,grid,trap1,m1,g1,real_cell,k_cell,h_bar)+pef.Energy(wavefunction2,grid,trap2,m2,g2,real_cell,k_cell,h_bar))
    step_number+=1
    Nk1 = np.abs(wavefunction1.fourier_component)**2
    Nk2 = np.abs(wavefunction2.fourier_component)**2
    dens_fluc1=wavefunction1.density()-np.mean(wavefunction1.density())
    dens_fluc2=wavefunction2.density()-np.mean(wavefunction2.density())
    S_k1=wef.structure_factor(grid,dens_fluc1)
    stats1=wef.radial_average_Sk(S_k1, a, a)
    k_centres1=stats1[0]
    S_k_radial1=stats1[1]
    k_peak1=wef.extract_k_star(k_centres1, S_k_radial1)
    a_1=(2*np.pi/k_peak1)
    fourier_computed_lattice_constant_list1.append(a_1)
    f0_1 = Nk1[zero_k_index[0], zero_k_index[1]] / np.sum(Nk1)
    condensate_list1.append(f0_1)
    S_k2=wef.structure_factor(grid,dens_fluc2)
    stats2=wef.radial_average_Sk(S_k2, a, a)
    k_centres2=stats2[0]
    S_k_radial2=stats2[1]
    k_peak2=wef.extract_k_star(k_centres2, S_k_radial2)
    a_2=(2*np.pi/k_peak2)
    fourier_computed_lattice_constant_list2.append(a_2)
    f0_2 = Nk2[zero_k_index[0], zero_k_index[1]] / np.sum(Nk2)
    condensate_list2.append(f0_2)
    k_dens1=np.abs(wavefunction1.fourier_component)**2
    k_dens2=np.abs(wavefunction2.fourier_component)**2
    quasi_spin_gs_real=wavefunction2.density()-wavefunction1.density()
    quasi_spin_gs_fourier=k_dens2-k_dens1
    total_density_real=wavefunction2.density()+wavefunction1.density()
    total_density_fourier=k_dens1+k_dens2
    Nk3 = total_density_fourier
    Nk4 = quasi_spin_gs_fourier
    dens_fluc3=total_density_real-np.mean(total_density_real)
    dens_fluc4=quasi_spin_gs_real-np.mean(quasi_spin_gs_real)
    mixing=np.abs(quasi_spin_gs_real)/total_density_real
    mixing_fraction=np.sum(np.abs(mixing))/(num_particles1+num_particles2)
    mixing_t.append(mixing)
    mixing_fraction_t.append(mixing_fraction)
    S_k3=wef.structure_factor(grid,dens_fluc3)
    stats3=wef.radial_average_Sk(S_k3, a, a)
    k_centres3=stats3[0]
    S_k_radial3=stats3[1]
    k_peak3=wef.extract_k_star(k_centres3, S_k_radial3)
    a_3=(2*np.pi/k_peak3)
    fourier_computed_lattice_constant_list3.append(a_3)
    f0_3 = Nk3[zero_k_index[0], zero_k_index[1]] / np.sum(Nk3)
    condensate_list3.append(f0_3)
    species_1_realt.append(wavefunction1.density())
    species_2_realt.append(wavefunction2.density())
    total_realt.append(total_density_real)
    spin_realt.append(quasi_spin_gs_real)
    species_1_kt.append(k_dens1)
    species_2_kt.append(k_dens2)
    total_kt.append(total_density_fourier)
    spin_kt.append(quasi_spin_gs_fourier)
    real_comp1=0.5*(wavefunction1.component+wavefunction1.component.conjugate())
    imag_comp1=-0.5*1j*(wavefunction1.component-wavefunction1.component.conjugate())
    phase1=imag_comp1/real_comp1
    real_comp2=0.5*(wavefunction2.component+wavefunction2.component.conjugate())
    imag_comp2=-0.5*1j*(wavefunction2.component-wavefunction2.component.conjugate())
    phase2=imag_comp2/real_comp2
    phase_diff=phase2-phase1
    phase1_t.append(phase1)
    phase2_t.append(phase2)
    phase_diff_t.append(phase_diff)
    sff_list1x.append(wef.superfluid_fraction_twist(wavefunction1,wavefunction2, trap1, grid, m1, h_bar, g1,kernel_k1,kernel_k3)[0])
    sff_list2x.append(wef.superfluid_fraction_twist(wavefunction2,wavefunction1, trap2, grid, m2, h_bar, g2,kernel_k2,kernel_k3)[0])
    sff_list1y.append(wef.superfluid_fraction_twist(wavefunction1,wavefunction2, trap1, grid, m1, h_bar, g1,kernel_k1,kernel_k3)[1])
    sff_list2y.append(wef.superfluid_fraction_twist(wavefunction2,wavefunction1, trap2, grid, m2, h_bar, g2,kernel_k2,kernel_k3)[1])
    f_ss1=0.0
    f_ss2=0.0
    f_ss3=0.0
    f_ss4=0.0
    tol=1e-8
    step_number+=1
    for j in range(n_grid):
        for l in range(n_grid):
            k = np.array([grid.fourier_x_mesh[j,l], grid.fourier_y_mesh[j,l]])
            for G in K_list1:
                if np.linalg.norm(k - G) < tol:
                    f_ss1+=Nk1[j][l]
            for H in K_list2:
                if np.linalg.norm(k - H) < tol:
                    f_ss2+=Nk2[j][l]
            for L in K_list3:
                if np.linalg.norm(k - L) < tol:
                    f_ss3+=Nk3[j][l]
    f_ss1 = np.sum(f_ss1)/np.sum(Nk1)
    ssf_list1.append(f_ss1)
    f_ss2 = np.sum(f_ss2)/np.sum(Nk2)
    ssf_list2.append(f_ss2)
    f_ss3 = np.sum(f_ss3)/np.sum(Nk3)
    ssf_list3.append(f_ss3)
    
# =============================================================================
#     while i>0:
#         if (energy_list[i]>energy_list[i-1]):
#             dt=dt/2
#             wavefunction.component=previous_wavefunction
#             i=i-1
#         else:
#             pass
# =============================================================================
    if np.sum(quasi_spin_gs_fourier)>0.0 and np.sum(quasi_spin_gs_real)>0.0:
        S_k4=wef.structure_factor(grid,dens_fluc4)
        stats4=wef.radial_average_Sk(S_k4, a, a)
        k_centres4=stats4[0]
        S_k_radial4=stats4[1]
        k_peak4=wef.extract_k_star(k_centres4, S_k_radial4)
        a_4=(2*np.pi/k_peak4)
        fourier_computed_lattice_constant_list4.append(a_4)
        f0_4 = Nk4[zero_k_index[0], zero_k_index[1]] / np.sum(Nk4)
        condensate_list4.append(f0_4)
        for M in G_vectors_range2:
            if np.linalg.norm(k - M) < tol:
                f_ss4+=Nk4[j][l]
        f_ss4 = np.sum(f_ss4)/np.sum(Nk4)
        ssf_list4.append(f_ss4)
        for j in range(n_grid):
            for l in range(n_grid):
                k = np.array([grid.fourier_x_mesh[j,l], grid.fourier_y_mesh[j,l]])
                for M in K_list3:
                    if np.linalg.norm(k - M) < tol:
                        f_ss4+=Nk4[j][l]
        f_ss4 = np.sum(f_ss4)/np.sum(Nk4)
        ssf_list4.append(f_ss4)
        if type(dt)==complex:
            spin_time_array.append(dt*i*1j)
        else:
            spin_time_array.append(dt*i)
    if i>2:
        if np.abs((total_energy_list[i]-total_energy_list[i-1]))<(total_energy_list[i-1]*1e-6):
            keep_going=1
            steps_beyond_use.append(step_number)
            break
    
print("Final Step Number=", step_number)
print("Final Mixing Fraction (Higher means more separation up to a max of 2 (Total Separation), Lower means more mixing down to 0 (Overlapping Exactly)):", mixing_fraction_t[-1])   

species_1_realt=np.array(species_1_realt)
species_2_realt=np.array(species_2_realt)
total_realt=np.array(total_realt)
spin_realt=np.array(spin_realt) 
Nt1, Nx1, Ny1 = species_1_realt.shape
Nt2, Nx2, Ny2 = species_2_realt.shape
Nt3, Nx3, Ny3 = total_realt.shape
Nt4, Nx4, Ny4 = spin_realt.shape

# =============================================================================
# fig1, ax1 = plt.subplots()
# im1 = ax1.imshow(species_1_realt[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
# cbar1 = plt.colorbar(im1, ax=ax1)
# cbar1.set_label("Density Relaxation (1)")
# ax1.set_xlabel("x")
# ax1.set_ylabel("y")
# ax1.set_title("Density evolution")
# def update1(frame):
#     im1.set_array(species_1_realt[frame])
#     ax1.set_title(f"t = {frame * dt:.3f}")
#     return (im1,)
# relax1 = animation.FuncAnimation(fig1,update1,frames=Nt1,interval=1,blit=False)
# relax1.save("density_relaxation_species_1.gif", writer="pillow", fps=100)
# plt.close(fig1)
# 
# fig2, ax2 = plt.subplots()
# im2 = ax2.imshow(species_2_realt[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
# cbar2 = plt.colorbar(im2, ax=ax2)
# cbar2.set_label("Density Relaxation (2)")
# ax2.set_xlabel("x")
# ax2.set_ylabel("y")
# ax2.set_title("Density evolution")
# def update2(frame):
#     im2.set_array(species_2_realt[frame])
#     ax2.set_title(f"t = {frame * dt:.3f}")
#     return (im2,)
# relax2 = animation.FuncAnimation(fig2,update2,frames=Nt2,interval=1,blit=False)
# relax2.save("density_relaxation_species_2.gif", writer="pillow", fps=100)  
# plt.close(fig2) 
# 
# fig3, ax3 = plt.subplots()
# im3 = ax3.imshow(total_realt[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
# cbar3 = plt.colorbar(im3, ax=ax3)
# cbar3.set_label("Density Relaxation (3)")
# ax3.set_xlabel("x")
# ax3.set_ylabel("y")
# ax3.set_title("Density evolution")
# def update3(frame):
#     im3.set_array(total_realt[frame])
#     ax3.set_title(f"t = {frame * dt:.3f}")
#     return (im3,)
# relax3 = animation.FuncAnimation(fig3,update3,frames=Nt3,interval=1,blit=False)
# relax3.save("density_relaxation_species_3.gif", writer="pillow", fps=100)
# plt.close(fig3) 
# 
# fig4, ax4 = plt.subplots()
# im4 = ax4.imshow(spin_realt[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
# cbar4 = plt.colorbar(im4, ax=ax4)
# cbar4.set_label("Density Relaxation (4)")
# ax4.set_xlabel("x")
# ax4.set_ylabel("y")
# ax4.set_title("Density evolution")
# def update4(frame):
#     im4.set_array(spin_realt[frame])
#     ax4.set_title(f"t = {frame * dt:.3f}")
#     return (im4,)
# relax4 = animation.FuncAnimation(fig4,update4,frames=Nt4,interval=1,blit=False)
# relax4.save("density_relaxation_species_4.gif", writer="pillow", fps=100) 
# plt.close(fig4)
# =============================================================================
winsound.Beep(1000, 500)       

wavefunction1.fft()
wavefunction2.fft()
k_dens1=np.abs(wavefunction1.fourier_component)**2
k_dens2=np.abs(wavefunction2.fourier_component)**2
       
final_k_density_component1=wavefunction1.fourier_component
final_k_density1=np.abs(final_k_density_component1)**2
final_k_density_component2=wavefunction2.fourier_component
final_k_density2=np.abs(final_k_density_component2)**2

plt.pcolor(grid.x_mesh,grid.y_mesh,initial_density1)
plt.title( "Initial Density Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,initial_density2)
plt.title( "Initial Density Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

#plt.imshow( initial_k_density , cmap = 'ocean' )
plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,initial_k_density1)
plt.title( "Initial K-Space Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,initial_k_density2)
plt.title( "Initial K-Space Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction1.density())
plt.title( "Final Density Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction2.density())
plt.title( "Final Density Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

#plt.imshow( final_k_density , cmap = 'ocean' )
plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,final_k_density1)
plt.title( "Final K-Space Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,final_k_density2)
plt.title( "Final K-Space Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.plot(time_array,nzfrac_list1,marker="x")
plt.title( "Fraction not in zero state vs time (Species 1)")
plt.xlabel('time')
plt.ylabel('nzfrac')
plt.show()

plt.plot(time_array,nzfrac_list2,marker="x")
plt.title( "Fraction not in zero state vs time (Species 2)")
plt.xlabel('time')
plt.ylabel('nzfrac')
plt.show()

plt.plot(time_array,energy_list1,marker="x")
plt.title( "Energy vs time (Species 1)")
plt.xlabel('time')
plt.ylabel('Energy')
plt.show()

plt.plot(time_array,energy_list2,marker="x")
plt.title( "Energy vs time (Species 2)")
plt.xlabel('time')
plt.ylabel('Energy')
plt.show()

plt.plot(nzfrac_list1,energy_list1,marker="x")
plt.title( "Energy vs nzfrac (Species 1)")
plt.xlabel('nz_frac')
plt.ylabel('Energy')
plt.show()

plt.plot(nzfrac_list2,energy_list2,marker="x")
plt.title( "Energy vs nzfrac (Species 2)" )
plt.xlabel('nz_frac')
plt.ylabel('Energy')
plt.show()

plt.plot(time_array,atom_number1,marker="x",linestyle="none")
plt.title( "Atoms vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('N# Atoms')
plt.show()

plt.plot(time_array,atom_number2,marker="x",linestyle="none")
plt.title( "Atoms vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('N# Atoms')
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,(final_k_density1-initial_k_density1))
plt.title( "Change in K Space Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,(final_k_density2-initial_k_density2))
plt.title( "Change in K Space Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,(wavefunction1.density()-initial_density1))
plt.title( "Change in Density Map (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,(wavefunction2.density()-initial_density2))
plt.title( "Change in Density Map (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.plot(time_array,total_energy_list,marker="x")
plt.title( "Total Energy vs time")
plt.xlabel('time')
plt.ylabel('Energy')
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,trap1)
plt.title( "Potential (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,trap2)
plt.title( "Potential (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction2.density()+wavefunction1.density())
plt.title( "Total Density Modulation")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction2.density()-wavefunction1.density())
plt.title( "Density Difference (Quasi-Spin)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,k_dens2-k_dens1)
plt.title( "Fourier Density Difference (Quasi-Spin)")
plt.xlabel('kx-axis')
plt.ylabel('ky-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,k_dens2+k_dens1)
plt.title( "Fourier Density Total")
plt.xlabel('kx-axis')
plt.ylabel('ky-axis')
plt.colorbar()
plt.show()

plt.plot(time_array,condensate_list1,marker="x",linestyle="none")
plt.title( "Condensate Fraction vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,sff_list1x,marker="x",linestyle="none")
plt.title( "Superfluid Fraction (x-direction) vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,sff_list1y,marker="x",linestyle="none")
plt.title( "Superfluid Fraction (y-direction) vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,ssf_list1,marker="x",linestyle="none")
plt.title( "Supersolid Fraction vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('Supersolid Fraction')
plt.show()

plt.plot(time_array,fourier_computed_lattice_constant_list1,marker="x",linestyle="none")
plt.title( "Fourier Lattice Constant vs Time (Species 1)")
plt.xlabel('Time')
plt.ylabel('Fourier Computed Lattice Constant')
plt.show()

plt.plot(time_array,condensate_list2,marker="x",linestyle="none")
plt.title( "Condensate Fraction vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,sff_list2x,marker="x",linestyle="none")
plt.title( "Superfluid Fraction (x-direction) vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,sff_list2y,marker="x",linestyle="none")
plt.title( "Superfluid Fraction (y-direction) vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()


plt.plot(time_array,ssf_list2,marker="x",linestyle="none")
plt.title( "Supersolid Fraction vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('Supersolid Fraction')
plt.show()

plt.plot(time_array,fourier_computed_lattice_constant_list2,marker="x",linestyle="none")
plt.title( "Fourier Lattice Constant vs Time (Species 2)")
plt.xlabel('Time')
plt.ylabel('Fourier Computed Lattice Constant')
plt.show()

plt.plot(time_array,condensate_list3,marker="x",linestyle="none")
plt.title( "Condensate Fraction vs Time (Species 3)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,ssf_list3,marker="x",linestyle="none")
plt.title( "Supersolid Fraction vs Time (Species 3)")
plt.xlabel('Time')
plt.ylabel('Supersolid Fraction')
plt.show()

plt.plot(time_array,fourier_computed_lattice_constant_list3,marker="x",linestyle="none")
plt.title( "Fourier Lattice Constant vs Time (Species 3)")
plt.xlabel('Time')
plt.ylabel('Fourier Computed Lattice Constant')
plt.show()

plt.plot(spin_time_array,condensate_list4,marker="x",linestyle="none")
plt.title( "Condensate Fraction vs Time (Species 4)")
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array, mixing_fraction_t,linestyle="none",marker="x")
plt.title( "Mixing Fraction vs Time")
plt.xlabel('Time')
plt.ylabel('Mixing Fraction')
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,mixing_t[-1])
plt.title( "Mixing Field" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase1_t[0].real)
plt.title( "Initial Phase (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase2_t[0].real)
plt.title( "Initial Phase (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase_diff_t[0].real)
plt.title( "Initial Phase Difference")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase1_t[-1].real)
plt.title( "Final Phase (Species 1)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase2_t[-1].real)
plt.title( "Final Phase (Species 2)")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,phase_diff_t[-1].real)
plt.title( "Final Phase Difference")
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()
# =============================================================================
# plt.plot(spin_time_array,ssf_list4,marker="x",linestyle="none")
# plt.title( "Supersolid Fraction vs Time (Species 4)" )
# plt.xlabel('Time')
# plt.ylabel('Supersolid Fraction')
# plt.show()
# =============================================================================

plt.plot(spin_time_array,fourier_computed_lattice_constant_list4,marker="x",linestyle="none")
plt.title( "Fourier Lattice Constant vs Time (Species 4)")
plt.xlabel('Time')
plt.ylabel('Fourier Computed Lattice Constant')
plt.show()


ground_states=[wavefunction1,wavefunction2]
quasi_spin_gs_real=wavefunction2.density()-wavefunction1.density()
quasi_spin_gs_fourier=k_dens2-k_dens2
total_density_real=wavefunction2.density()+wavefunction1.density()
total_density_fourier=k_dens1+k_dens2

print(step_number)
print(atom_number1[i])
print(atom_number2[i])

U_real = np.sum(kernel1) * cell_area
U_k00 = np.real(kernel_k1[0,0])
print("Diagnostic (these should be the same)", U_real, U_k00)


Nk3 = total_density_fourier**2
Nk4 = quasi_spin_gs_fourier**2
S_k3 = np.abs(Nk3)**2 
S_k4= np.abs(Nk4)**2 

S_k3[zero_k_index[0], zero_k_index[1]] = 0
S_k4[zero_k_index[0], zero_k_index[1]] = 0
idx3 = np.unravel_index(np.argmax(S_k3), S_k3.shape)
idx4 = np.unravel_index(np.argmax(S_k4), S_k4.shape)
k_peak3 = np.sqrt(grid.fourier_x_mesh[idx3]**2 +grid.fourier_y_mesh[idx3]**2)
k_peak4 = np.sqrt(grid.fourier_x_mesh[idx4]**2 +grid.fourier_y_mesh[idx4]**2)
a_3 = 2*np.pi / k_peak3
a_4 = 2*np.pi / k_peak4
print("Final Lattice Constant of Species 1=", a_1, "(Species 1 Intra Range *",a_1/(a1_range),")")
print("Final Lattice Constant of Species 2=", a_2, "(Species 1 Intra Range *",a_2/(a2_range),")")
print("Final Total Density Lattice Constant=", a_3, "(Inter-Range *",a_3/(a3_range),")")
print("Final Quasi Spin Lattice Constant=", a_4, "(Inter-Range *",a_4/(a3_range),")")
print("Final Energy=", total_energy_list[-1])
ground_state1=wavefunction1
ground_state2=wavefunction2
psi_T=np.sqrt(ground_state1.density()+ground_state2.density())
psi_QS=np.emath.sqrt(ground_state2.density()-ground_state1.density())
ground_state3=gpe.ScalarWavefunction(grid)
ground_state3.set_wavefunction(psi_T)
ground_state4=gpe.ScalarWavefunction(grid)
ground_state4.set_wavefunction(psi_QS)
kernel3 = pef.softcore_kernel(grid, a_3, v_mag1)
kernel3_shifted = np.fft.ifftshift(kernel3)
kernel_k3 = np.fft.fft2(kernel3_shifted) * cell_area
U_k3 = cell_area * np.real(kernel_k3)
kernel4 = pef.softcore_kernel(grid, a_4, v_mag1)
kernel4_shifted = np.fft.ifftshift(kernel4)
kernel_k4 = np.fft.fft2(kernel4_shifted) * cell_area
U_k4 = cell_area * np.real(kernel_k4)
trap3=pef.real_tophat(ground_state3, kernel_k3, grid)
trap4=pef.real_tophat(ground_state4, kernel_k4, grid)
# =============================================================================
# test=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
# test[int(rows/2)][int(cols/2)]=1.0
# wavefunction1.set_wavefunction(test)
# test_potential=pef.real_tophat(wavefunction1, grid, trap1, a1_range, v1, n_grid,real_cell)
# 
# plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction1.density())
# plt.title( "Test grid" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# 
# plt.pcolor(grid.x_mesh,grid.y_mesh,test_potential)
# plt.title( "Potential (Test)" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# =============================================================================
winsound.Beep(1000, 500)

nt=1000
dt=time_step*real
k=grid.wave_number[0][0]
# =============================================================================
# magnitude=1e-2*np.sum(wavefunction.density())/(n_grid**2)
# wavefunction=pef.small_perturbation(wavefunction, grid, k, magnitude)
# tracked_fourier_comp=[]
# =============================================================================
k_test = 2*np.pi / (n_grid * a)
ground_state1.component=ground_state1.component * np.exp(1j * k_test * grid.x_mesh)
ground_state2.component=ground_state2.component * np.exp(1j * k_test * grid.x_mesh)
trap1=pef.real_tophat(ground_state1, kernel_k1,grid)+pef.real_tophat(ground_state2, kernel_k3,grid)+pef.delta_int(ground_state2, g3)
trap2=pef.real_tophat(ground_state2, kernel_k2,grid)+pef.real_tophat(ground_state1, kernel_k3,grid)+pef.delta_int(ground_state1, g3)
#ground_state3.component=ground_state3.component * np.exp(1j * k_test * grid.x_mesh)
#ground_state4.component=ground_state4.component * np.exp(1j * k_test * grid.x_mesh)
E0_gs1=pef.Energy(ground_state1, grid, trap1, m1, g2, real_cell, k_cell, h_bar)
E0_gs2=pef.Energy(ground_state2, grid, trap2, m2, g2, real_cell, k_cell, h_bar)
#E0_gs3=pef.Energy(ground_state3, grid, trap3, n_grid, m1, g2, real_cell, k_cell, h_bar)
#E0_gs4=pef.Energy(ground_state4, grid, trap4, n_grid, m2, g2, real_cell, k_cell, h_bar)
phi_t1=[]
phi_t2=[]
time_array=[]
n_t1=[]
n_t2=[]
n_t3=[]
n_t4=[]
energy_list1=[]
energy_list2=[]
total_energy_list=[]
for i in range(nt):
    if type(dt)==complex:
        time_array.append(dt*i*1j)
    else:
        time_array.append(dt*i)
    ground_state1.fft()
    trap1=pef.real_tophat(ground_state1, kernel_k1,grid)+pef.real_tophat(ground_state2, kernel_k3,grid)+pef.delta_int(ground_state2, g3)
    trap2=pef.real_tophat(ground_state2, kernel_k2,grid)+pef.real_tophat(ground_state1, kernel_k3,grid)+pef.delta_int(ground_state1, g3)
    params1 = {
    "g": g1,
    "trap": trap1,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": nt*i  # Current time
    }
    ground_state2.fft()
    trap2=pef.real_tophat(ground_state2, kernel_k1,grid)
    params2 = {
    "g": g2,
    "trap": trap2,
    # Time params
    "dt": dt,  # Numerical time step
    "nt": nt,  # Number of time steps
    "t": nt*i  # Current time
    }
    previous_wavefunction1=ground_state1.component
    previous_wavefunction2=ground_state2.component
    gpe.step_wavefunction(ground_state1, params1)
    gpe.step_wavefunction(ground_state2, params2)
    E1=pef.Energy(ground_state1, grid, trap1, m1, g1, real_cell, k_cell, h_bar)
    re_scale1=E0_gs1/E1
    ground_state1.component*=(np.sqrt(re_scale1))
    ground_state1.fft()
    ground_state1.ifft()
    E2=pef.Energy(ground_state2, grid, trap2, m1, g1, real_cell, k_cell, h_bar)
    re_scale2=E0_gs2/E2
    ground_state2.component*=(np.sqrt(re_scale2))
    ground_state2.fft()
    ground_state2.ifft()
    phi_t1.append(np.angle(ground_state1.component[n_grid//2, n_grid//2]))
    phi_t2.append(np.angle(ground_state2.component[n_grid//2, n_grid//2]))
    n_t1.append(ground_state1.density())
    n_t2.append(ground_state2.density())
    n_t3.append(ground_state2.density()+ground_state1.density())
    n_t3.append(ground_state2.density()-ground_state1.density())
    energy_list1.append(pef.Energy(ground_state1, grid, trap1, m1, g1, real_cell, k_cell, h_bar))
    energy_list2.append(pef.Energy(ground_state2, grid, trap2, m2, g2, real_cell, k_cell, h_bar))
    total_energy_list.append(pef.Energy(ground_state1, grid, trap1, m1, g1, real_cell, k_cell, h_bar)+pef.Energy(ground_state2, grid, trap2, m2, g2, real_cell, k_cell, h_bar))


n_t1=np.array(n_t1)
n_t2=np.array(n_t2)
n_t3=np.array(n_t3)
n_t4=np.array(n_t4)
plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state1.density())
plt.title( "Density Map (Species 1)" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state2.density())
plt.title( "Density Map (Species 2)" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state2.density()+ground_state1.density())
plt.title( "Density Map (Species 3)" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state2.density()-ground_state1.density())
plt.title( "Density Map (Species 4)" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()
Nt1, Nx1, Ny1 = n_t1.shape
Nt2, Nx2, Ny2 = n_t2.shape
#Nt3, Nx3, Ny3 = n_t3.shape
#Nt4, Nx4, Ny4 = n_t4.shape
# =============================================================================
# fig1, ax1 = plt.subplots()
# im1 = ax1.imshow(n_t1[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
# cbar1 = plt.colorbar(im1, ax=ax1)
# cbar1.set_label("Density (1)")
# ax1.set_xlabel("x")
# ax1.set_ylabel("y")
# ax1.set_title("Density evolution")
# def update1(frame):
#     im1.set_array(n_t1[frame])
#     ax1.set_title(f"t = {frame * dt:.3f}")
#     return (im1,)
# ani1 = animation.FuncAnimation(fig1,update1,frames=Nt1,interval=1,blit=False)
# ani1.save("density_evolution_species_1.gif", writer="pillow", fps=100)  
# plt.close(fig1)
# =============================================================================
plt.plot(time_array,phi_t1,linestyle="none",marker="x")
plt.title( "Goldstone U(1) vs Time (1)" )
plt.xlabel('Time')
plt.ylabel('Goldstone U(1) Amplitude')
plt.show()

plt.plot(time_array,phi_t2,linestyle="none",marker="x")
plt.title( "Goldstone U(1) vs Time (2)" )
plt.xlabel('Time')
plt.ylabel('Goldstone U(1) Amplitude')
plt.show()

print("KE=",pef.KE(ground_state1, grid, trap1, m1, g1, real_cell, k_cell, h_bar))
print("E_U=",pef.E_U(ground_state1, grid, trap1, m1, g1, real_cell, k_cell, h_bar))