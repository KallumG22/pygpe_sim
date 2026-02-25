# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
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
plt.ion()
#%matplotlib qt

time_step=0.0001
imag=-1j
real=1
avg_density=1
#h_bar=(6.626*1e-34)/(2*np.pi)
h_bar=1
N=1
a = 0.5
ax=0.5
ay=ax*(np.sqrt(3)/2)
n_grid=20*(N+1)
fudge=a*1e-4
#b=(2*np.pi)/a
a_range=(4/1.28564869306645)*ax
nt=10000
dt=time_step*imag
g=0
#m=1e-26
m=1
#v0=1
v_mag=45
rows, cols = n_grid, n_grid
interaction=np.array([[0.0 for _ in range(cols)] for _ in range(rows)])
space_grid=a
grid_points = (n_grid, n_grid)
grid_spacings = (ax, ay)
grid = gpe.Grid(grid_points, grid_spacings)# Creates our grid object
real_cell=grid.grid_spacing_product
num_particles=avg_density*(n_grid**2)*real_cell
for i in range(n_grid):#makes grid triangular as well
    grid.fourier_y_mesh[i]=sorted( grid.fourier_y_mesh[i])
    grid.fourier_x_mesh[:,i]=sorted(grid.fourier_x_mesh[:,i])
grid.wave_number=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
four_diff=grid.fourier_x_mesh[n_grid-1][0]-grid.fourier_x_mesh[n_grid-2][0]
grid_R=(grid.x_mesh**2)+(grid.y_mesh**2)
cell_area=grid.grid_spacing_product
kernel = pef.softcore_kernel(grid, a_range, v_mag)
kernel_shifted = np.fft.ifftshift(kernel)
#kernel_k =pef.kernel_fourier(grid, kernel)
kernel_k = np.fft.fft2(kernel_shifted) * cell_area
U_k = cell_area * np.real(kernel_k)
K=grid.wave_number
print("Kernel integral:", np.sum(kernel) * cell_area)

b=grid.fourier_spacing_x
scale=a_range/a
G_vectors_range = tp.G_vectors(N,b/scale)
G_vectors_grid=tp.G_vectors(N,b)
real_vectors_range=tp.G_vectors(N,a_range)
real_vectors_grid=tp.G_vectors(N,a)
zero_vector=tp.G_vectors(0,a)
zero_k_vectors=tp.G_vectors(0,b)
num_G = len(G_vectors_range)

for i in range(n_grid):
    for j in range(n_grid):
        if grid_R[i][j]==0.0:
            zero_index=[i,j]
        if grid.wave_number[i][j]==0.0:
            zero_k_index=[i,j]

# =============================================================================
#     for j in range(n_grid):
#         X=[grid.x_mesh[i][j],grid.y_mesh[i][j]]
#         T=[[1,0.5],[0,(np.sqrt(3)/2)]]
#         X_tri=np.matmul(T,X)
#         grid.x_mesh[i][j]=X_tri[0]
#         grid.y_mesh[i][j]=X_tri[1]
# =============================================================================

# =============================================================================
# for i in range(n_grid):
#     for j in range(n_grid):
#         T_k=[[1,0],[(-1/np.sqrt(3)),2/(np.sqrt(3))]]
#         K=[(b/f_space_x_original)*grid.fourier_x_mesh[i][j],(b/f_space_y_original)*grid.fourier_y_mesh[i][j]]
#         K_tri=np.matmul(T_k,K)
#         grid.fourier_x_mesh[i][j]=K_tri[0]
#         grid.fourier_y_mesh[i][j]=K_tri[1]
# =============================================================================
        

#real_cell=np.linalg.det(T)*(a**2)
#k_cell=np.linalg.det(T_k)*(b**2)
k_cell=grid.fourier_spacing_x*grid.fourier_spacing_y

params = {
"g": g,
"trap": interaction,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}


#init_grid = np.array([[(0+0j) for _ in range(cols)] for _ in range(rows)])
#k_init_grid=np.array([[(0.01*np.exp(np.random.rand()*1j)) for _ in range(cols)] for _ in range(rows)])
#k_init_grid[zero_k_index[0],zero_k_index[1]]=np.exp(np.random.rand()*1j)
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


        

# =============================================================================
# plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,np.abs(k_init_grid))
# plt.title("Test")
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# =============================================================================
        
        
        
# =============================================================================
# test=pef.real_index_finder(grid, real_vectors, n_grid, 1e-6)         
# print(pef.real_index_finder(grid, real_vectors, n_grid, 1e-6))
# =============================================================================



#print(init_grid)
#initial_wfn
wavefunction = gpe.ScalarWavefunction(grid)
wavefunction.add_noise(0, 1e-3)
wavefunction.fft()
init_particle_number=wavefunction.atom_num
wavefunction.atom_num=num_particles
#wavefunction.set_wavefunction(init_grid)
#wavefunction.fourier_component=k_init_grid
initial_k_density_component=wavefunction.fourier_component
initial_k_density=np.abs(initial_k_density_component)**2
wavefunction.ifft()
initial_density=wavefunction.density()
# =============================================================================
# wavefunction.atom_num=real_cell*(np.sum(wavefunction.density()))
# number=real_cell*(np.sum(wavefunction.density()))
# Area=real_cell*(n_grid**2)
# num_density=number/Area
# =============================================================================
#v0_m=crit_ratio*(h_bar**2)/(np.pi*(a_range**4)*num_density)
#v0=v0_m/m
interaction=pef.real_tophat(wavefunction, kernel_k,grid)
params = {
"g": g,
"trap": interaction,
# Time params
"dt": dt,  # Numerical time step
"nt": nt,  # Number of time steps
"t": 0  # Current time
}




tracked_G=tp.real_vectors(N,a)
tracked_FG=tp.G_vectors(N,b)



tracked_real_grid=[]
tracked_real_range=[]
tracked_k_grid=[]
tracked_k_range=[]
for i in range(num_G):
    tracked_real_grid.append(pef.real_index_finder(grid, real_vectors_grid[i], n_grid, fudge))
    tracked_real_range.append(pef.real_index_finder(grid, real_vectors_range[i], n_grid, fudge))
    tracked_k_grid.append(pef.real_index_finder(grid, G_vectors_grid[i], n_grid, fudge))
    tracked_k_range.append(pef.real_index_finder(grid, G_vectors_range[i], n_grid, fudge))

density_t=[]        
atom_number=[]      
time_array=[]
nzfrac_list=[]
energy_list=[]
step_number=0
keep_going=0
steps_beyond_use=[]
chem_pot=[]
sff_list=[]
ssf_list=[]
condensate_list=[]
fourier_computed_lattice_constant_list=[]
#while i<=nt and keep_going==0:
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
    previous_wavefunction=wavefunction.component
    gpe.step_wavefunction(wavefunction, params)
    energy_list.append(pef.Energy(wavefunction,grid,interaction,m,g,real_cell,k_cell,h_bar))
    nzfrac_list.append(pef.nzfrac(wavefunction,n_grid,zero_index))
    wavefunction.fft()
    wavefunction.ifft()
    init_particle_number=wavefunction.atom_num
    wavefunction.atom_num=num_particles
    cell_area = grid.grid_spacing_product
    U0_numeric = np.sum(kernel) * cell_area
    chem_pot.append(avg_density*U0_numeric)
    atom_number.append(real_cell*np.sum(wavefunction.density()))
    Nk = np.abs(wavefunction.fourier_component)**2
    S_k = np.abs(Nk)**2 / np.sum(wavefunction.density())
    S_k[zero_k_index[0], zero_k_index[1]] = 0
    idx = np.unravel_index(np.argmax(S_k), S_k.shape)
    k_peak = np.sqrt(grid.fourier_x_mesh[idx]**2 +grid.fourier_y_mesh[idx]**2)
    a_ss = 2*np.pi / k_peak
    fourier_computed_lattice_constant_list.append(a_ss)
    f0 = Nk[zero_k_index[0], zero_k_index[1]] / np.sum(Nk)
    condensate_list.append(f0)
    sff_list.append(wef.superfluid_fraction_twist_one_component(wavefunction, interaction, grid, m, h_bar, g, kernel_k))
    density_t.append(wavefunction.density())
    tol=1e-6
    f_ss=0.0
    for j in range(n_grid):
        for l in range(n_grid):
            k = np.array([grid.fourier_x_mesh[j,l], grid.fourier_y_mesh[j,l]])
            for G in tracked_FG:
                if np.linalg.norm(k - G) < tol:
                    f_ss+=Nk[j][l]
    f_ss = np.sum(f_ss)/np.sum(Nk)
    ssf_list.append(f_ss)
    step_number+=1
    if i>2:       
        if np.abs((energy_list[i]-energy_list[i-1]))<(energy_list[i-1]*1e-6):
            keep_going=1
            steps_beyond_use.append(step_number)
            break

density_t=np.array(density_t)
ground_state=wavefunction
n = wavefunction.density()
n0 = n - np.mean(n)
C = np.fft.ifft2(np.abs(np.fft.fft2(n0))**2).real
r = np.sqrt(grid.x_mesh**2 + grid.y_mesh**2)
r_bins = np.linspace(0, np.max(r), 200)
C_r = np.zeros(len(r_bins)-1)
r_centers = 0.5*(r_bins[:-1] + r_bins[1:])
for i in range(len(r_bins)-1):
    mask = (r >= r_bins[i]) & (r < r_bins[i+1])
    if np.any(mask):
        C_r[i] = np.mean(C[mask])    
peak_idx = np.argmax(C_r[1:]) + 1
a_ss = r_centers[peak_idx]

max_ind=np.argsort(wavefunction.density(),axis=None)   
max_ind_column=np.argsort(wavefunction.density(),axis=None)%n_grid
max_ind_row=[]
for i in range(len(max_ind_column)):
    max_ind_row.append(int((max_ind[i]-max_ind_column[i])/n_grid)) 
magnitude_ordered_real_index=[max_ind_column,max_ind_row]
wavefunction.fft()      
final_k_density_component=wavefunction.fourier_component
final_k_density=np.abs(final_k_density_component)
max_k_ind=np.argsort(final_k_density)
max_k_ind_column=np.argsort(final_k_density,axis=None)%n_grid
max_k_ind_row=[]
for i in range(len(max_k_ind_row)):
    max_ind_row.append(int((max_k_ind[i]-max_k_ind_row[i])/n_grid))         
magnitude_ordered_fourier_index=[max_ind_column,max_ind_row]
magnitude_ordered_real_density=[]
magnitude_ordered_k_density=[]
magnitude_ordered_real_pos=[]
magnitude_ordered_k_pos=[]
for i in range(len(max_k_ind_column)):
    magnitude_ordered_real_density.append(wavefunction.density()[magnitude_ordered_real_index[0][i]][magnitude_ordered_real_index[1][i]])
    magnitude_ordered_k_density.append(final_k_density[magnitude_ordered_fourier_index[0][i]][magnitude_ordered_fourier_index[1][i]])
    magnitude_ordered_real_pos.append([grid.x_mesh[magnitude_ordered_real_index[0][i]][magnitude_ordered_real_index[1][i]],grid.y_mesh[magnitude_ordered_real_index[0][i]][magnitude_ordered_real_index][1][i]])
    magnitude_ordered_k_pos.append([grid.fourier_x_mesh[magnitude_ordered_fourier_index[0][i]][magnitude_ordered_fourier_index[1][i]],grid.fourier_y_mesh[magnitude_ordered_fourier_index[0][i]][magnitude_ordered_fourier_index][1][i]])
    
print(magnitude_ordered_real_index[1][i])    
    #for k in range(len(tracked_index)):
     #   tracking_array[i][k]=wavefunction.density()[tracked_index[k][0]][tracked_index[k][1]]
      #  tracking_array_F[i][k]=np.abs(wavefunction.fourier_component[tracked_index[k][0]][tracked_index[k][1]])
n=200    
top_n_real_positions=magnitude_ordered_real_pos[-n:]
top_n_real_densities=magnitude_ordered_real_density[-n:]
top_n_k_positions=magnitude_ordered_k_pos[-n:]
top_n_k_densities=magnitude_ordered_k_density[-n:]
print(top_n_real_positions[0])
top_n_x=[]
top_n_y=[]
top_n_kx=[]
top_n_ky=[]
for i in range(len(top_n_k_densities)):
    top_n_x.append(top_n_real_positions[i][0])
    top_n_y.append(top_n_real_positions[i][1])
    top_n_kx.append(top_n_k_positions[i][0])
    top_n_ky.append(top_n_k_positions[i][1])
# =============================================================================
# plt.plot(grid.x_mesh,grid.y_mesh, marker="x",linestyle="none")
# plt.show()
# 
# plt.plot(grid.fourier_x_mesh,grid.fourier_y_mesh, marker="x",linestyle="none")
# plt.show()
# =============================================================================
plt.scatter(top_n_x,top_n_y,top_n_real_densities,linestyle="None",marker="o")
plt.title( "Largest Density Positions" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.show()

plt.scatter(top_n_kx,top_n_ky,top_n_k_densities,linestyle="None",marker="o")
plt.title( "Largest Fourier Density Positions" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.show()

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

plt.pcolor(grid.x_mesh,grid.y_mesh,wavefunction.density())
plt.title( "Final Density Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

#plt.imshow( final_k_density , cmap = 'ocean' )
plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,final_k_density)
plt.title( "Final K-Space Map" )
plt.xlabel('kx-axis')
plt.ylabel('ky-axis')
plt.colorbar()
plt.show()

plt.plot(time_array,nzfrac_list,marker="x",linestyle="none")
plt.title( "Fraction not in zero state vs time" )
plt.xlabel('time')
plt.ylabel('nzfrac')
plt.show()

plt.plot(time_array,energy_list,marker="x",linestyle="none")
plt.title( "Energy vs time" )
plt.xlabel('time')
plt.ylabel('Energy')
plt.show()

plt.plot(nzfrac_list,energy_list,marker="x",linestyle="none")
plt.title( "Energy vs nzfrac" )
plt.xlabel('nz_frac')
plt.ylabel('Energy')
plt.show()

plt.plot(time_array,atom_number,marker="x",linestyle="none")
plt.title( "Atoms vs Time" )
plt.xlabel('Time')
plt.ylabel('N# Atoms')
plt.show()

plt.plot(time_array,chem_pot,marker="x",linestyle="none")
plt.title( "Chemical Potential vs Time" )
plt.xlabel('Time')
plt.ylabel('Chemical Potential')
plt.show()

plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,(final_k_density-initial_k_density))
plt.title( "Change in K Space Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.pcolor(grid.x_mesh,grid.y_mesh,(wavefunction.density()-initial_density))
plt.title( "Change in Density Map" )
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.colorbar()
plt.show()

plt.plot(time_array,sff_list,marker="x",linestyle="none")
plt.title( "Superfluid Fraction vs Time" )
plt.xlabel('Time')
plt.ylabel('Superfluid Fraction')
plt.show()

plt.plot(time_array,ssf_list,marker="x",linestyle="none")
plt.title( "Supersolid Fraction vs Time" )
plt.xlabel('Time')
plt.ylabel('Supersolid Fraction')
plt.show()

plt.plot(time_array,fourier_computed_lattice_constant_list,marker="x",linestyle="none")
plt.title( "Fourier Lattice Constant vs Time" )
plt.xlabel('Time')
plt.ylabel('Fourier Lattice Constant')
plt.show()
print("Final Lattice Constant=",fourier_computed_lattice_constant_list[-1])
fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
surf = ax.plot_surface(grid.x_mesh, grid.y_mesh, wavefunction.density(), cmap="coolwarm",
                       linewidth=0, antialiased=False)
fig.colorbar(surf, shrink=0.5, aspect=5)
ax.set_xlabel("x-axis")
ax.set_ylabel("y-axis")
ax.set_zlabel("Density")
ax.set_title("Final Density Map")
plt.show()

fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
surf = ax.plot_surface(grid.fourier_x_mesh, grid.fourier_y_mesh, final_k_density, cmap="coolwarm",
                       linewidth=0, antialiased=False)
fig.colorbar(surf, shrink=0.5, aspect=5)
ax.set_xlabel("kx-axis")
ax.set_ylabel("ky-axis")
ax.set_zlabel("Density")
ax.set_title("Final Fourier Density Map")
plt.show()

print("Kinetic scale:", 1 / (2 * a**2))
print("Max V_int:", np.max(interaction)*cell_area)
print(wavefunction.atom_num/(grid.grid_spacing_product*(n_grid**2)))
print("Average V int:", cell_area*np.sum(interaction)/(n_grid**2))
print(step_number)
print(atom_number[i])
print("Final Energy=", energy_list[-1])
Nt,Nx,Ny=density_t.shape
fig, ax = plt.subplots()
im = ax.imshow(density_t[0],origin="lower",extent=[grid.x_mesh.min(), grid.x_mesh.max(),grid.y_mesh.min(), grid.y_mesh.max()],cmap="viridis",animated=True)
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Density Relaxation")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Density evolution")
def update(frame):
    im.set_array(density_t[frame])
    ax.set_title(f"t = {frame * dt:.3f}")
    return (im,)
relax = animation.FuncAnimation(fig,update,frames=Nt,interval=1,blit=False)
relax.save("density_relaxation_single.gif", writer="pillow", fps=100)
plt.close(fig)

k_star, k_vals, S_vals = wef.extract_roton_static(ground_state, grid, real_cell)

plt.plot(k_vals, S_vals)
plt.axvline(k_star, color='r')
plt.title("Static structure factor")
plt.show()

print("Roton momentum k* =", k_star)

k_star_dyn, omega_roton, k_vals, omega_vals = wef.extract_roton_dynamic(density_t, grid, dt)

plt.plot(k_vals, omega_vals)
plt.axvline(k_star_dyn, color='r')
plt.title("Bogoliubov dispersion")
plt.show()

print("Roton momentum =", k_star_dyn)
print("Roton gap ω* =", omega_roton)
U_vals = np.linspace(39, 40, 20)

U_crit, gaps = wef.scan_roton_vs_U(U_vals)

plt.plot(U_vals, gaps)
plt.axvline(U_crit, color='r')
plt.title("Roton softening vs U")
plt.show()

print("Estimated critical U =", U_crit)
# =============================================================================
# U_real = np.sum(kernel) * cell_area
# U_k00 = np.real(kernel_k[0,0])
# print("Diagnostic (these should be the same)", U_real, U_k00)
# 
# 
# psi0 = wavefunction.component.copy()
# 
# epsilon_k = K**2 / (2 * m)
# 
# omega2 = epsilon_k * (epsilon_k + 2 * avg_density * U_k)
# omega2 = np.maximum(omega2, 0)  # avoid negative rounding issues
# omega = np.sqrt(omega2)
# 
# k_avg, omega_avg = pef.radial_average(K, omega)
# 
# plt.plot(k_avg, omega_avg, marker="x", linestyle="none")
# plt.xlabel("k")
# plt.ylabel("ω(k)")
# plt.title("Bogoliubov dispersion with soft-core interaction")
# plt.show()
# 
# Uk = np.real(kernel_k)
# 
# k_mag = np.sqrt(grid.fourier_x_mesh**2 + grid.fourier_y_mesh**2)
# 
# # radial binning
# k_bins = np.linspace(0, np.max(k_mag), 200)
# Uk_radial = np.zeros(len(k_bins)-1)
# k_centers = 0.5*(k_bins[:-1] + k_bins[1:])
# lhs = (h_bar**2 * k_centers**2)/(2*m) + 2*avg_density*Uk_radial
# # =============================================================================
# # for i in range(len(lhs)):
# #     if lhs==min(lhs):
# #         critical_index=i
# #     else:
# #         pass
# # =============================================================================
# 
# for i in range(len(k_bins)-1):
#     mask = (k_mag >= k_bins[i]) & (k_mag < k_bins[i+1])
#     if np.any(mask):
#         Uk_radial[i] = np.mean(Uk[mask])
# 
# plt.plot(k_centers, Uk_radial, 'o', label='Numerical')
# roton_index=0
# delta = 1e-4
# kx, ky = tracked_FG[roton_index]   # or pick manually
# 
# phase = np.exp(1j*(kx*grid.x_mesh + ky*grid.y_mesh))
# wavefunction.component *= (1 + delta*phase)
# 
# 
# U0 = v_mag
# R = a_range
# 
# Uk_analytic = 2*np.pi*U0*R**2 * sc.special.j1((k_centers*R)/(k_centers*R))
# Uk_analytic[0] = np.pi*U0*R**2
# 
# plt.plot(k_centers, Uk_analytic, 'x', label='Analytic')
# plt.xlabel(r'$k$')
# plt.ylabel(r'$\tilde U(k)$')
# plt.legend()
# plt.show()
# 
# 
# 
# =============================================================================
# =============================================================================
# nt=10000
# dt=time_step*real
# k=grid.wave_number[0][0]
# 
# # =============================================================================
# # magnitude=1e-2*np.sum(wavefunction.density())/(n_grid**2)
# # wavefunction=pef.small_perturbation(wavefunction, grid, k, magnitude)
# # tracked_fourier_comp=[]
# # =============================================================================
# k_test = 2*np.pi / (n_grid * a)
# ground_state1=ground_state
# ground_state1.component=ground_state1.component * np.exp(1j * k_test * grid.x_mesh)
# n_t = []
# phi_t = []
# time_array=[]
# energy_list=[]
# interaction=pef.real_tophat(ground_state1, kernel_k, grid)
# E0_gs1=pef.Energy(ground_state1, grid, interaction, m, g, real_cell, k_cell, h_bar)
# for i in range(nt):
#     if type(dt)==complex:
#         time_array.append(dt*i*1j)
#     else:
#         time_array.append(dt*i)
#     ground_state1.fft()
#     interaction=pef.real_tophat(ground_state1, kernel_k,grid)
#     params = {
#     "g": g,
#     "trap": interaction,
#     # Time params
#     "dt": dt,  # Numerical time step
#     "nt": nt,  # Number of time steps
#     "t": nt*i  # Current time
#     }
#     previous_wavefunction=ground_state1.component
#     gpe.step_wavefunction(ground_state1, params)
#     E=pef.Energy(ground_state1, grid, interaction, m, g, real_cell, k_cell, h_bar)
#     re_scale=E0_gs1/E
#     ground_state1.component*=(np.sqrt(re_scale))
#     ground_state1.fft()
#     ground_state1.ifft()
#     phi_t.append(np.angle(ground_state1.component[n_grid//2, n_grid//2]))
#     n_t.append(ground_state1.density())
#     energy_list.append(pef.Energy(ground_state1, grid, interaction, m, g, real_cell, k_cell, h_bar))
# 
# plt.plot(time_array,phi_t,linestyle="none",marker="x")
# plt.title( "Goldstone U(1) vs Time" )
# plt.xlabel('Time')
# plt.ylabel('Goldstone U(1) Amplitude')
# plt.show()
# # =============================================================================
# # plt.plot(time_array,energy_list)
# # plt.show()
# # 
# # =============================================================================
# atom_number=[]      
# time_array=[]
# nzfrac_list=[]
# energy_list=[]
# step_number=0
# keep_going=0
# steps_beyond_use=[]
# n_t = np.array(n_t)
# n_k_t = np.fft.fft2(n_t, axes=(1,2))
# n_k_mean=np.mean(n_k_t,axis=0)
# n_k_fluc=n_k_t-n_k_mean
# S_k_w = np.abs(np.fft.fft(n_k_fluc, axis=0))**2
# omega = 2*np.pi * np.fft.fftfreq(nt, d=dt)
# kx=grid.fourier_x_mesh
# ky=grid.fourier_y_mesh
# kx_index = np.arange(n_grid)
# ky_index = n_grid // 2  # ky = 0 cut
# 
# plt.imshow(np.log(S_k_w[:, kx_index, ky_index].T),aspect='auto',origin='lower',extent=[omega.min(), omega.max(),kx.min(), kx.max()])
# plt.pcolor(kx,ky,np.log(S_k_w[:,kx_index,ky_index]))
# plt.title( "Dynamic Structure Constant" )
# plt.xlabel('kx-axis')
# plt.ylabel('ky-axis')
# plt.colorbar()
# plt.show()
# 
# # =============================================================================
# # plt.imshow(np.log(S_kw[:, ky_index, :]),
# #            aspect='auto',
# #            origin='lower',
# #            extent=[kmin, kmax, wmin, wmax])
# # plt.xlabel("k")
# # plt.ylabel("ω")
# # =============================================================================
# 
# #while i<=nt and keep_going==0:
# Nk = np.abs(ground_state.fourier_component)**2
# S_k = np.abs(Nk)**2 / np.sum(ground_state.density())
# S_k[zero_k_index[0], zero_k_index[1]] = 0
# idx = np.unravel_index(np.argmax(S_k), S_k.shape)
# Gx, Gy = grid.fourier_x_mesh[idx], grid.fourier_y_mesh[idx]    
# delta = 1e-4
# phase = np.exp(1j * (Gx*grid.x_mesh + Gy*grid.y_mesh))
# ground_state2=ground_state
# ground_state2.component *= (1 + delta * phase)
# A_t = []
# time_array=[]
# energy_list=[]
# interaction=pef.real_tophat(ground_state2, kernel_k, grid)
# E0_gs2=pef.Energy(ground_state2, grid, interaction, m, g, real_cell, k_cell, h_bar)
# for i in range(nt):
#     if type(dt)==complex:
#         time_array.append(dt*i*1j)
#     else:
#         time_array.append(dt*i)
#     ground_state2.fft()
#     interaction=pef.real_tophat(ground_state2, kernel_k,grid)
#     params = {
#     "g": g,
#     "trap": interaction,
#     # Time params
#     "dt": dt,  # Numerical time step
#     "nt": nt,  # Number of time steps
#     "t": nt*i  # Current time
#     }
#     
#     previous_wavefunction=ground_state2.component
#     gpe.step_wavefunction(ground_state2, params)
#     E=pef.Energy(ground_state2, grid, interaction, m, g, real_cell, k_cell, h_bar)
#     re_scale=E0_gs2/E
#     ground_state2.component*=(np.sqrt(re_scale))
#     ground_state2.fft()
#     ground_state2.ifft()
#     energy_list.append(pef.Energy(ground_state2,grid,interaction,m,g,real_cell,k_cell,h_bar))
#     nzfrac_list.append(pef.nzfrac(ground_state2,n_grid,zero_index))
#     n = ground_state2.density()
#     A_t.append(np.sum(n * phase.conj()) * cell_area)
# 
# ground_state2.fft()      
# final_k_density_component=ground_state2.fourier_component
# final_k_density=np.abs(final_k_density_component)
# 
# plt.plot(time_array,A_t,linestyle="none",marker="x")
# plt.title( "Phason Amplitude vs Time" )
# plt.xlabel('Time')
# plt.ylabel('Phason Amplitude')
# plt.show()
# 
# plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state2.density())
# plt.title( "Final Density Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(grid.fourier_x_mesh,grid.fourier_y_mesh,final_k_density)
# plt.title( "Final K-Space Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# # =============================================================================
# # print("Kinetic scale:", 1 / (2 * a**2))
# # print("Max V_int:", np.max(interaction))
# # print("V int avg:", np.sum(interaction)/(n_grid**2))
# # print(wavefunction.atom_num/(grid.grid_spacing_product*(n_grid**2)))
# # print(step_number)
# # print(atom_number[i])
# # 
# # =============================================================================
# 
# U0_old = v_mag
# v_mag *= 1.02  # small quench
# ground_state3=ground_state
# A_t_Higgs = []
# time_array=[]
# energy_list=[]
# interaction=pef.real_tophat(ground_state3, kernel_k, grid)
# E0_gs3=pef.Energy(ground_state3, grid, interaction, m, g, real_cell, k_cell, h_bar)
# for i in range(nt):
#     if type(dt)==complex:
#         time_array.append(dt*i*1j)
#     else:
#         time_array.append(dt*i)
#     ground_state3.fft()
#     interaction=pef.real_tophat(ground_state3, kernel_k,grid)
#     params = {
#     "g": g,
#     "trap": interaction,
#     # Time params
#     "dt": dt,  # Numerical time step
#     "nt": nt,  # Number of time steps
#     "t": nt*i  # Current time
#     }
#     previous_wavefunction=ground_state3.component
#     gpe.step_wavefunction(ground_state3, params)
#     E=pef.Energy(ground_state3, grid, interaction, m, g, real_cell, k_cell, h_bar)
#     re_scale=E0_gs3/E
#     ground_state3.component*=(np.sqrt(re_scale))
#     ground_state3.fft()
#     ground_state3.ifft()
#     energy_list.append(pef.Energy(ground_state3,grid,interaction,m,g,real_cell,k_cell,h_bar))
#     n = ground_state3.density()
#     A_t_Higgs.append(np.std(ground_state3.density()))
#     
# A_t_Higgs = np.array(A_t_Higgs)
# signal = A_t - np.mean(A_t_Higgs)
# 
# freq = np.fft.fftfreq(len(signal), d=params["dt"])
# spectrum = np.abs(np.fft.fft(signal))
# 
# omega_H = 2*np.pi*freq[np.argmax(spectrum)]
# 
# plt.plot(time_array,A_t_Higgs,linestyle="none",marker="x")
# plt.title( "Higgs Amplitude vs Time" )
# plt.xlabel('Time')
# plt.ylabel('Higgs Amplitude')
# plt.show()
# 
# 
# 
# 
# 
# 
# theta = 1e-3  # small twist
# Lx = n_grid * a
# ground_state4=ground_state
# psi= ground_state4.component
# psi_twisted = psi * np.exp(1j * theta * grid.x_mesh / Lx)
# ground_state4.component = psi_twisted
# E0 = pef.Energy(wavefunction, grid, interaction, m, g,real_cell, k_cell, h_bar)
# energy_list=[]
# time_array=[]
# fs_list=[]
# for i in range(nt):
#     if type(dt)==complex:
#         time_array.append(dt*i*1j)
#     else:
#         time_array.append(dt*i)
#     ground_state3.fft()
#     interaction=pef.real_tophat(ground_state4, kernel_k,grid)
#     params = {
#     "g": g,
#     "trap": interaction,
#     # Time params
#     "dt": dt,  # Numerical time step
#     "nt": nt,  # Number of time steps
#     "t": nt*i  # Current time
#     }
#     previous_wavefunction=ground_state4.component
#     gpe.step_wavefunction(ground_state4, params)
#     energy_list.append(pef.Energy(ground_state4,grid,interaction,m,g,real_cell,k_cell,h_bar))
#     fs_list.append(2 * m * (pef.Energy(ground_state4,grid,interaction,m,g,real_cell,k_cell,h_bar) - E0) / (ground_state4.atom_num * theta**2))
#     ground_state4.fft()
#     ground_state4.ifft()
#     init_particle_number=ground_state4.atom_num
#     ground_state4.atom_num=num_particles
#     if i>2:       
#         if np.abs((energy_list[i]-energy_list[i-1]))<(energy_list[i-1]*1e-8):
#             keep_going=1
#             break
# E_theta = pef.Energy(wavefunction, grid, interaction, m, g,
#                      real_cell, k_cell, h_bar)
# fs = 2 * m * (E_theta - E0) / (ground_state4.atom_num * theta**2)
# print("Final Superfluid fraction:", fs)
# 
# plt.plot(time_array,fs_list,linestyle="none",marker="x")
# plt.title( "Superfluid Fraction vs Time" )
# plt.xlabel('Time')
# plt.ylabel('Superfluid Fraction')
# plt.show()
# # ground state
# ground_state4=ground_state
# psi0 = ground_state4.component
# E0_gs4 = pef.Energy(ground_state4,grid,interaction,m,g,real_cell,k_cell,h_bar)
# # twisted state
# theta = 1e-4
# Lx = n_grid * a
# ground_state4.component = psi0 * np.exp(1j * theta * grid.x_mesh / Lx)
# interaction=pef.real_tophat(ground_state4, kernel_k, grid)
# E_theta = pef.Energy(ground_state4, grid, interaction, m, g,
#                  real_cell, k_cell, h_bar)
# 
# fs = 2 * m * (E_theta - E0_gs4) / (ground_state.atom_num * theta**2)
# print("Final Superfluid fraction:", fs)
# 
# # Frequency in Hertz, Duration in milliseconds
# winsound.Beep(1000, 500)  # 1 kHz for 0.5 seconds
# # =============================================================================
# # #plt.plot(time_array,tracking_array[:,12],marker="x",linestyle="none")
# # #plt.plot(time_array,tracking_array_F[:,5],marker="x",linestyle="none")
# # 
# # opt_dens=sc.optimize.fsolve(pef.optimisation(wavefunction, grid, a, h_bar, m, trap, n_grid, g, real_cell, k_cell,v0),initial_density,(grid, a, h_bar, m, trap, n_grid, g, real_cell, k_cell,v0))
# # plt.pcolor(grid.x_mesh,grid.y_mesh,opt_dens)
# # plt.title( "Steady-State Density Profile" )
# # plt.xlabel('x-axis')
# # plt.ylabel('y-axis')
# # plt.colorbar()
# # plt.show()
# # 
# # 
# # =============================================================================
# 
# #trap=pef.real_tophat(wavefunction, grid, trap, a_range, v0, n_grid, real_cell)
# 
# ground_state5=ground_state
# num_vortices=2
# threshold=a_range
# vortices=vort.vortex_phase_profile(grid, num_vortices, threshold)
# ground_state5.apply_phase(vortices)
# interaction=pef.real_tophat(ground_state5, kernel_k, grid)
# E0_gs5= pef.Energy(ground_state5,grid,interaction,m,g,real_cell,k_cell,h_bar)
# plt.pcolor(grid.x_mesh,grid.y_mesh,ground_state5.density())
# plt.title( "Initial Vortex Density Map Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# plt.pcolor(grid.x_mesh,grid.y_mesh,vortices)
# plt.title( "Initial Vortices Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# time_array=[]
# energy_list=[]
# n_t=[]
# for i in range(nt):
#     if type(dt)==complex:
#         time_array.append(dt*i*1j)
#     else:
#         time_array.append(dt*i)
#     ground_state5.fft()
#     interaction=pef.real_tophat(ground_state5, kernel_k,grid)
#     params = {
#     "g": g,
#     "trap": interaction,
#     # Time params
#     "dt": dt,  # Numerical time step
#     "nt": nt,  # Number of time steps
#     "t": nt*i  # Current time
#     }
#     previous_wavefunction=ground_state5.component
#     gpe.step_wavefunction(ground_state5, params)
#     E=pef.Energy(ground_state5, grid, interaction, m, g, real_cell, k_cell, h_bar)
#     re_scale=E0_gs5/E
#     ground_state5.component*=(np.sqrt(re_scale))
#     ground_state5.fft()
#     ground_state5.ifft()
#     energy_list.append(pef.Energy(ground_state5,grid,interaction,m,g,real_cell,k_cell,h_bar))
#     n = ground_state5.density()
#     n_t.append(n)
#     
# plt.pcolor(grid.x_mesh,grid.y_mesh,n_t[-1])
# plt.title( "Final Vortex Density Map Map" )
# plt.xlabel('kx-axis')
# plt.ylabel('ky-axis')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(grid.x_mesh,grid.y_mesh,vortices)
# plt.title( "Final Vortices Map" )
# plt.xlabel('x-axis')
# plt.ylabel('y-axis')
# plt.colorbar()
# plt.show()
# 
# =============================================================================
