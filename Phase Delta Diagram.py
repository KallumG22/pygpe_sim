# -*- coding: utf-8 -*-
"""
Created on Tue Feb 24 00:54:25 2026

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
intra_num=10
inter_num=10
min_intra=35
max_intra=45
min_inter=-1.0
max_inter=1.0
intra_step=(max_intra-min_intra)/intra_num
inter_step=(max_inter-min_inter)/inter_num
max_step_number=100000
intra_list=[]
inter_list=[]
for z in range(intra_num):
    intra_list.append(min_intra+(intra_step*z))
intra_list=np.array(intra_list)
for u in range(inter_num):
    inter_list.append(min_inter+(inter_step*u))
inter_list=np.array(inter_list)
#intra_mesh=np.meshgrid(intra_list,intra_list)
#inter_mesh=np.meshgrid(inter_list,inter_list)
phase_mesh_y=np.meshgrid(intra_list,inter_list)[0]
phase_mesh_x=np.meshgrid(intra_list,inter_list)[1]
#phase_mesh_x=inter_mesh[0]
#phase_mesh_y=intra_mesh[0]
#phase_mesh_y=intra_mesh[0]
#phase_mesh_y=np.flip(phase_mesh_y,0)
scale_1=4
scale_2=4
scale_3=4
g1=0
g2=0
numx=40
numy=40
a=0.5
m1=1
m2=1
h_bar=1
array=np.array([0.0,0.0,0.0,0.0])
grid = gpe.Grid((numx,numy), (a,a))
cell_area=grid.grid_spacing_product
parameter_space=[intra_num,inter_num,min_intra,min_inter,intra_step,g1,g2,numx,numy,a,max_step_number]
params = {
"g": 0.0,
"trap": 0.0,
# Time params
"dt": 1,  # Numerical time step
"nt": 1,  # Number of time steps
"t": 0  # Current time
}
wavefunction = gpe.ScalarWavefunction(grid)
phase_data_a=np.array([[array for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sfx=np.array([[array for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sfy=np.array([[array for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_ss=np.array([[array for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_step_number=np.array([[0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_wfn1=np.array([[wavefunction for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_wfn2=np.array([[wavefunction for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_wfn3=np.array([[wavefunction.density() for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_wfn4=np.array([[wavefunction.density() for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_convergence=np.array([[0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_condensate_f=np.array([[array for _ in range(intra_num)] for _ in range(inter_num)])
for k in range(intra_num):
    for l in range(inter_num):
        v_mag1=min_intra+(intra_step*k)
        v_mag2=min_intra+(intra_step*k)
        v_mag3=-min_inter+(inter_step*l)
        kernel1 = pef.softcore_kernel(grid, a*scale_1, v_mag1)
        kernel_shifted1 = np.fft.ifftshift(kernel1)
        kernel_k1 = np.fft.fft2(kernel_shifted1) * cell_area
        kernel2 = pef.softcore_kernel(grid, a*scale_2, v_mag2)
        kernel_shifted2 = np.fft.ifftshift(kernel2)
        kernel_k2 = np.fft.fft2(kernel_shifted2) * cell_area
        kernel3 = pef.softcore_kernel(grid, a*scale_3, v_mag3)
        kernel_shifted3 = np.fft.ifftshift(kernel3)
        kernel_k3 = np.fft.fft2(kernel_shifted3) * cell_area
        total_system_ground_state=wef.two_component_relaxation_delta(max_step_number, 0.001, 1, 1, 1, 1, 1, numx, numy, a, scale_1, scale_2, scale_3, g1, g2, v_mag1, v_mag2, v_mag3)
        grid=total_system_ground_state[2]
        K=np.sqrt((grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2))
        time_array=total_system_ground_state[3]
        total_energy_list=total_system_ground_state[4]
        energy_list_1=total_system_ground_state[5]
        energy_list_2=total_system_ground_state[6]
        ground_state_1_t=[]
        ground_state_2_t=[]
        ground_state_3_t=[]
        ground_state_4_t=[]
        for i in range(len(time_array)):
            ground_state_1_t.append(total_system_ground_state[0][i])
            ground_state_2_t.append(total_system_ground_state[1][i])
            ground_state_3_t.append(total_system_ground_state[1][i].density()+total_system_ground_state[0][i].density())
            ground_state_4_t.append(total_system_ground_state[1][i].density()-total_system_ground_state[0][i].density())
        Nk1=np.abs(ground_state_1_t[-1].fourier_component)**2
        Nk2=np.abs(ground_state_2_t[-1].fourier_component)**2
        Nk3=(np.abs(ground_state_2_t[-1].fourier_component)**2)+(np.abs(ground_state_1_t[-1].fourier_component)**2)
        Nk4=(np.abs(ground_state_2_t[-1].fourier_component)**2)-(np.abs(ground_state_1_t[-1].fourier_component)**2)
        dens_fluc1=ground_state_1_t[-1].density()-np.mean(ground_state_1_t[-1].density())
        dens_fluc2=ground_state_2_t[-1].density()-np.mean(ground_state_2_t[-1].density())
        dens_fluc3=ground_state_3_t[-1]-np.mean(ground_state_3_t[-1])
        dens_fluc4=ground_state_4_t[-1]-np.mean(ground_state_4_t[-1])
        v1=total_system_ground_state[9]
        v2=total_system_ground_state[10]
        S_k1=wef.structure_factor(grid,dens_fluc1)
        stats1=wef.radial_average_Sk(S_k1, a, a)
        k_centres1=stats1[0]
        S_k_radial1=stats1[1]
        k_peak1=wef.extract_k_star(k_centres1, S_k_radial1)
        a_1=(2*np.pi/k_peak1)
        S_k2=wef.structure_factor(grid,dens_fluc2)
        stats2=wef.radial_average_Sk(S_k2, a, a)
        k_centres2=stats2[0]
        S_k_radial2=stats2[1]
        k_peak2=wef.extract_k_star(k_centres2, S_k_radial2)
        a_2=(2*np.pi/k_peak2)
        S_k3=wef.structure_factor(grid,dens_fluc3)
        stats3=wef.radial_average_Sk(S_k3, a, a)
        k_centres3=stats3[0]
        S_k_radial3=stats3[1]
        k_peak3=wef.extract_k_star(k_centres3, S_k_radial3)
        a_3=(2*np.pi/k_peak3)
        S_k4=wef.structure_factor(grid,dens_fluc4)
        stats4=wef.radial_average_Sk(S_k4, a, a)
        k_centres4=stats4[0]
        S_k_radial4=stats4[1]
        k_peak4=wef.extract_k_star(k_centres4, S_k_radial4)
        a_4=(2*np.pi/k_peak4)
        ring1_mask=wef.K_index_mask(grid, k_peak1)
        ring2_mask=wef.K_index_mask(grid, k_peak2)
        ring3_mask=wef.K_index_mask(grid, k_peak3)
        ring4_mask=wef.K_index_mask(grid, k_peak4)
        f_sf1x = wef.superfluid_fraction_twist(ground_state_1_t[-1], ground_state_2_t[-1], v1, grid, m1, h_bar, g1, kernel_k1, kernel_k3)[0]
        f_sf2x = wef.superfluid_fraction_twist(ground_state_2_t[-1], ground_state_1_t[-1], v2, grid, m2, h_bar, g2, kernel_k2, kernel_k3)[0]
        f_sf1y = wef.superfluid_fraction_twist(ground_state_1_t[-1], ground_state_2_t[-1], v1, grid, m1, h_bar, g1, kernel_k1, kernel_k3)[1]
        f_sf2y = wef.superfluid_fraction_twist(ground_state_2_t[-1], ground_state_1_t[-1], v2, grid, m2, h_bar, g2, kernel_k2, kernel_k3)[1]
        condensate_f1 = Nk1[numx//2][numy//2]/np.sum(Nk1)
        condensate_f2 = Nk2[numx//2][numy//2]/np.sum(Nk2)
        condensate_f3 = Nk3[numx//2][numy//2]/np.sum(Nk3)
        condensate_f4 = np.abs(Nk4[numx//2][numy//2])/np.sum(np.abs(Nk4))
        ring1=Nk1.copy()
        ring2=Nk2.copy()
        ring3=Nk3.copy()
        ring4=Nk4.copy()
        ring1[ring1_mask]=0
        ring2[ring2_mask]=0
        ring3[ring3_mask]=0
        ring4[ring4_mask]=0
        f_ss1=np.sum(ring1)/np.sum(Nk1)
        f_ss2=np.sum(ring2)/np.sum(Nk2)
        f_ss3=np.sum(ring3)/np.sum(Nk3)
        f_ss4=np.sum(np.abs(ring4))/np.sum(np.abs(Nk4))
        a_list=np.array([a_1,a_2,a_3,a_4])
        f_sfx_list=np.array([f_sf1x,f_sf2x,(f_sf1x+f_sf2x)/2,(f_sf2x-f_sf1x)/2])
        f_sfy_list=np.array([f_sf1y,f_sf2y,(f_sf1y+f_sf2y)/2,(f_sf2y-f_sf1y)/2])
        f_ss_list=np.array([f_ss1,f_ss2,f_ss3,f_ss4])
        condensate_f_list=([condensate_f1,condensate_f2,condensate_f3,condensate_f4])
        phase_data_a[k][l]=a_list
        phase_data_f_sfx[k][l]=f_sfx_list
        phase_data_f_ss[k][l]=f_ss_list
        phase_data_step_number[k][l]=total_system_ground_state[7]
        phase_data_convergence[k][l]=total_system_ground_state[8]
        phase_data_wfn1[k][l]=ground_state_1_t[-1]
        phase_data_wfn2[k][l]=ground_state_2_t[-1]
        phase_data_wfn3[k][l]=ground_state_3_t[-1]
        phase_data_wfn4[k][l]=ground_state_4_t[-1]

phase_data_a1=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf1x=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf1y=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_ss1=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_a2=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf2x=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf2y=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_ss2=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_a3=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf3x=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf3y=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_ss3=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_a4=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf4x=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_sf4y=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_f_ss4=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_condensate_f1=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_condensate_f2=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_condensate_f3=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
phase_data_condensate_f4=np.array([[0.0 for _ in range(intra_num)] for _ in range(inter_num)])
for k in range(intra_num):
    for l in range(inter_num):
        phase_data_condensate_f1[k][l]=phase_data_condensate_f[k][l][0]
        phase_data_condensate_f2[k][l]=phase_data_condensate_f[k][l][1]
        phase_data_condensate_f3[k][l]=phase_data_condensate_f[k][l][2]
        phase_data_condensate_f4[k][l]=phase_data_condensate_f[k][l][3]
        phase_data_a1[k][l]=phase_data_a[k][l][0]
        phase_data_a2[k][l]=phase_data_a[k][l][1]
        phase_data_a3[k][l]=phase_data_a[k][l][2]
        phase_data_a4[k][l]=phase_data_a[k][l][3]
        phase_data_f_sf1x[k][l]=phase_data_f_sfx[k][l][0]
        phase_data_f_sf2x[k][l]=phase_data_f_sfx[k][l][1]
        phase_data_f_sf3x[k][l]=phase_data_f_sfx[k][l][2]
        phase_data_f_sf4x[k][l]=phase_data_f_sfx[k][l][3]
        phase_data_f_sf1y[k][l]=phase_data_f_sfy[k][l][0]
        phase_data_f_sf2y[k][l]=phase_data_f_sfy[k][l][1]
        phase_data_f_sf3y[k][l]=phase_data_f_sfy[k][l][2]
        phase_data_f_sf4y[k][l]=phase_data_f_sfy[k][l][3]
        phase_data_f_ss1[k][l]=phase_data_f_ss[k][l][0]
        phase_data_f_ss2[k][l]=phase_data_f_ss[k][l][1]
        phase_data_f_ss3[k][l]=phase_data_f_ss[k][l][2]
        phase_data_f_ss4[k][l]=phase_data_f_ss[k][l][3]

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_a1)
plt.title( "Raw Lattice Constant (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_a2)
plt.title( "Raw Lattice Constant (Species 2)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_a3)
plt.title( "Raw Lattice Constant (Total Density)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_a4)
plt.title( "Raw Lattice Constant (Qausi Spin)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_a1)
plt.title( "Raw Lattice Constant (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf1x)
plt.title( "Raw x Superfluid Fraction (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf1y)
plt.title( "Raw y Superfluid Fraction (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()


plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf2x)
plt.title( "Raw x Superfluid Fraction (Species 2)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf2y)
plt.title( "Raw y Superfluid Fraction (Species 2)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf3x)
plt.title( "Raw x Superfluid Fraction (Total Density)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf3y)
plt.title( "Raw y Superfluid Fraction (Total Density)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf4x)
plt.title( "Raw x Superfluid Fraction (Quasi Spin)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_sf4y)
plt.title( "Raw y Superfluid Fraction (Quasi Spin)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_ss1)
plt.title( "Raw Supersolid Fraction (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_ss2)
plt.title( "Raw Supersolid Fraction (Species 2)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_ss3)
plt.title( "Raw Supersolid Fraction (Total Density)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_f_ss4)
plt.title( "Raw Supersolid Fraction (Quasi Spin)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_step_number)
plt.title( "Step Number Reached During Relaxation")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

step_number_mask=phase_data_convergence==0
convergence=phase_data_convergence.copy()

plt.pcolor(phase_mesh_x,phase_mesh_y,convergence)
plt.title( "Convergence")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()


plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_condensate_f1)
plt.title( "Total Condensate Fraction (Species 1)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_condensate_f2)
plt.title( "Total Condensate Fraction (Species 2)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_condensate_f3)
plt.title( "Total Condensate Fraction (Species 3)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

plt.pcolor(phase_mesh_x,phase_mesh_y,phase_data_condensate_f4)
plt.title( "Total Condensate Fraction (Species 4)")
plt.xlabel('Inter-Species Lambda')
plt.ylabel('Intra-Species Lambda')
plt.colorbar()
plt.show()

winsound.Beep(1000, 500)

# =============================================================================
# convergence_screened_a1=phase_data_a1.copy()
# convergence_screened_a1[step_number_mask]=0
# convergence_screened_a2=phase_data_a2.copy()
# convergence_screened_a2[step_number_mask]=0
# convergence_screened_a3=phase_data_a3.copy()
# convergence_screened_a3[step_number_mask]=0
# convergence_screened_a4=phase_data_a4.copy()
# convergence_screened_a4[step_number_mask]=0
# convergence_screened_f_sf1x=phase_data_f_sf1x.copy()
# convergence_screened_f_sf1y=phase_data_f_sf1y.copy()
# convergence_screened_f_sf1x[step_number_mask]=0
# convergence_screened_f_sf1y[step_number_mask]=0
# convergence_screened_f_sf2x=phase_data_f_sf2x.copy()
# convergence_screened_f_sf2y=phase_data_f_sf2y.copy()
# convergence_screened_f_sf2x[step_number_mask]=0
# convergence_screened_f_sf2y[step_number_mask]=0
# convergence_screened_f_sf3x=phase_data_f_sf3x.copy()
# convergence_screened_f_sf3y=phase_data_f_sf3y.copy()
# convergence_screened_f_sf3x[step_number_mask]=0
# convergence_screened_f_sf3y[step_number_mask]=0
# convergence_screened_f_sf4x=phase_data_f_sf4x.copy()
# convergence_screened_f_sf4y=phase_data_f_sf4y.copy()
# convergence_screened_f_sf4x[step_number_mask]=0
# convergence_screened_f_sf4y[step_number_mask]=0
# convergence_screened_f_ss1=phase_data_f_ss1.copy()
# convergence_screened_f_ss1[step_number_mask]=0
# convergence_screened_f_ss2=phase_data_f_ss2.copy()
# convergence_screened_f_ss2[step_number_mask]=0
# convergence_screened_f_ss3=phase_data_f_ss3.copy()
# convergence_screened_f_ss3[step_number_mask]=0
# convergence_screened_f_ss4=phase_data_f_ss4.copy()
# convergence_screened_f_ss4[step_number_mask]=0
# convergence_screened_total_condensate1=phase_data_condensate_f[0].copy()
# convergence_screened_total_condensate1[step_number_mask]=0
# convergence_screened_total_condensate2=phase_data_condensate_f[1].copy()
# convergence_screened_total_condensate2[step_number_mask]=0
# convergence_screened_total_condensate3=phase_data_condensate_f[2].copy()
# convergence_screened_total_condensate3[step_number_mask]=0
# convergence_screened_total_condensate4=phase_data_condensate_f[3].copy()
# convergence_screened_total_condensate4[step_number_mask]=0
# 
# superfluid_mask1x=convergence_screened_f_sf1x<np.mean(phase_data_f_sf1x)
# convergence_screened_f_sf1x[superfluid_mask1x]=0
# superfluid_mask2x=convergence_screened_f_sf2x<np.mean(phase_data_f_sf2x)
# convergence_screened_f_sf2x[superfluid_mask2x]=0
# superfluid_mask3x=convergence_screened_f_sf3x<np.mean(phase_data_f_sf3x)
# convergence_screened_f_sf3x[superfluid_mask3x]=0
# superfluid_mask4x=convergence_screened_f_sf4x<np.mean(phase_data_f_sf4x)
# convergence_screened_f_sf4x[superfluid_mask4x]=0
# 
# superfluid_mask1y=convergence_screened_f_sf1y<np.mean(phase_data_f_sf1y)
# convergence_screened_f_sf1y[superfluid_mask1y]=0
# superfluid_mask2y=convergence_screened_f_sf2y<np.mean(phase_data_f_sf2y)
# convergence_screened_f_sf2y[superfluid_mask2y]=0
# superfluid_mask3y=convergence_screened_f_sf3y<np.mean(phase_data_f_sf3y)
# convergence_screened_f_sf3y[superfluid_mask3y]=0
# superfluid_mask4y=convergence_screened_f_sf4y<np.mean(phase_data_f_sf4y)
# convergence_screened_f_sf4y[superfluid_mask4y]=0
# 
# 
# supersolid_mask1=convergence_screened_f_ss1<np.mean(phase_data_f_ss1)
# convergence_screened_f_ss1[supersolid_mask1]=0
# supersolid_mask2=convergence_screened_f_ss2<np.mean(phase_data_f_ss2)
# convergence_screened_f_ss2[supersolid_mask2]=0
# supersolid_mask3=convergence_screened_f_ss3<np.mean(phase_data_f_ss4)
# convergence_screened_f_ss3[supersolid_mask3]=0
# supersolid_mask4=convergence_screened_f_ss4<np.mean(phase_data_f_ss4)
# convergence_screened_f_ss4[supersolid_mask4]=0
# 
# 
# 
# mixed_phase1=np.array([[0.0 for _ in range(intra_range)] for _ in range(inter_range)])
# mixed_phase2=np.array([[0.0 for _ in range(intra_range)] for _ in range(inter_range)])
# mixed_phase3=np.array([[0.0 for _ in range(intra_range)] for _ in range(inter_range)])
# mixed_phase4=np.array([[0.0 for _ in range(intra_range)] for _ in range(inter_range)])
# for k in range(intra_range):
#     for l in range(inter_range):
#         if convergence_screened_f_sf1x[k][l]>0 or convergence_screened_f_sf1y[k][l]>0:
#             mixed_phase1[k][l]+=1.0
#             if convergence_screened_f_ss1[k][l]>0:
#                 mixed_phase1[k][l]+=0.5
#         elif convergence_screened_f_ss1[k][l]>0:
#             mixed_phase1[k][l]+=0.5
#         if convergence_screened_f_sf2x[k][l]>0 or convergence_screened_f_sf2y[k][l]>0:
#             mixed_phase2[k][l]+=1.0
#             if convergence_screened_f_ss2[k][l]>0:
#                 mixed_phase2[k][l]+=0.5
#         elif convergence_screened_f_ss2[k][l]>0:
#             mixed_phase2[k][l]+=0.5
#         if convergence_screened_f_sf3x[k][l]>0 or convergence_screened_f_sf3y[k][l]>0:
#             mixed_phase3[k][l]+=1.0
#             if convergence_screened_f_ss3[k][l]>0:
#                 mixed_phase3[k][l]+=0.5
#         elif convergence_screened_f_ss3[k][l]>0:
#             mixed_phase3[k][l]+=0.5
#         if convergence_screened_f_sf4x[k][l]>0 or convergence_screened_f_sf4y[k][l]>0:
#             mixed_phase4[k][l]+=1.0
#             if convergence_screened_f_ss4[k][l]>0:
#                 mixed_phase4[k][l]+=0.5
#         elif convergence_screened_f_ss4[k][l]>0:
#             mixed_phase4[k][l]+=0.5
#             
#             
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_a1)
# plt.title( "Screened Lattice Constant (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_a2)
# plt.title( "Screened Lattice Constant (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_a3)
# plt.title( "Screened Lattice Constant (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_a4)
# plt.title( "Screened Lattice Constant (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf1x)
# plt.title( "Screened x Superfluid Fraction (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf1y)
# plt.title( "Screened y Superfluid Fraction (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf2x)
# plt.title( "Screened x Superfluid Fraction (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf2y)
# plt.title( "Screened y Superfluid Fraction (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf3x)
# plt.title( "Screened y Superfluid Fraction (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf3y)
# plt.title( "Screened y Superfluid Fraction (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf4x)
# plt.title( "Screened x Superfluid Fraction (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_sf4y)
# plt.title( "Screened y Superfluid Fraction (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_ss1)
# plt.title( "Screened Supersolid Fraction (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_ss2)
# plt.title( "Screened Supersolid Fraction (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_ss3)
# plt.title( "Screened Supersolid Fraction (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_f_ss4)
# plt.title( "Screened Supersolid Fraction (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_total_condensate1)
# plt.title( "Screened Condensate Fraction (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_total_condensate2)
# plt.title( "Screened Condensate Fraction (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_total_condensate3)
# plt.title( "Screened Condensate Fraction (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,convergence_screened_total_condensate4)
# plt.title( "Screened Condensate Fraction (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,mixed_phase1)
# plt.title( "Dominant Phase (0=Non-Converged, 0.5=Supersolid, 1.0=Superfluid, 1.5=Mixed) (Species 1)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,mixed_phase2)
# plt.title( "Dominant Phase (0=Non-Converged, 0.5=Supersolid, 1.0=Superfluid, 1.5=Mixed) (Species 2)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,mixed_phase3)
# plt.title( "Dominant Phase (0=Non-Converged, 0.5=Supersolid, 1.0=Superfluid, 1.5=Mixed) (Total Density)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# plt.pcolor(phase_mesh_x,phase_mesh_y,mixed_phase4)
# plt.title( "Dominant Phase (0=Non-Converged, 0.5=Supersolid, 1.0=Superfluid, 1.5=Mixed) (Qausi Spin)")
# plt.xlabel('Inter-Species Lambda')
# plt.ylabel('Intra-Species Lambda')
# plt.colorbar()
# plt.show()
# 
# winsound.Beep(1000, 500)
# =============================================================================
