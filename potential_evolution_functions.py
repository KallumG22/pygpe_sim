# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 15:36:58 2025

@author: kallu
"""
import numpy as np
import scipy as sp

def J1(x):
    # Series expansion for small x
    small = x < 1e-3
    out = np.zeros_like(x)

    # Use series
    xs = x[small]
    out[small] = xs/2 - xs**3/16 + xs**5/384

    # Use asymptotic for large x
    xl = x[~small]
    out[~small] = np.sqrt(2/(np.pi*xl)) * np.cos(xl - 3*np.pi/4)

    return out


def real_index_finder(grid,lattice_vector,n_gridx,n_gridy):
    x=grid.x_mesh
    y=grid.y_mesh
    rx=x-lattice_vector[0]
    ry=y-lattice_vector[1]
    R_sqr=(rx**2)+(ry**2)
    flattened=np.argmin(R_sqr)
    column_index=flattened%n_gridy
    row_index=(flattened-column_index)/n_gridx
    index=[column_index,row_index]
    index=np.array(index)
    return index
    
            

def k_index_finder(grid,recip_lattice_vector,n_gridx,n_gridy):
    kx=grid.fourier_x_mesh
    ky=grid.fourier_y_mesh
    krx=kx-recip_lattice_vector[0]
    kry=ky-recip_lattice_vector[1]
    KR_sqr=(krx**2)+(kry**2)
    flattened=np.argmin(KR_sqr)
    column_index=flattened%n_gridy
    row_index=(flattened-column_index)/n_gridx
    index=[column_index,row_index]
    index=np.array(index)
    return index
                
                
            

# =============================================================================
# def real_tophat(wavefunction, grid, v_grid, a, v0, n_grid, real_cell):
#     rows=n_grid
#     cols=n_grid
#     v_grid=np.array([[(0.0) for _ in range(cols)] for _ in range(rows)])
#     for i in range(n_grid):
#         for j in range(n_grid):
#             r=np.array([grid.x_mesh[i][j],grid.y_mesh[i][j]])
#             for k in range(n_grid):
#                 for l in range(n_grid):
#                     r_prime=([grid.x_mesh[k][l],grid.y_mesh[k][l]])
#                     diff=r-r_prime
#                     if np.sqrt(np.dot(diff,diff))<=a:
#                         dens1=wavefunction.density()[i][j]
#                         dens2=wavefunction.density()[k][l]
#                         v_grid[i][j]+=(dens2)*v0*real_cell
#                         #v_grid[i][j]+=(np.sqrt(dens2))*v0
#                     else:
#                         pass
#     return v_grid
# =============================================================================

# =============================================================================
# def real_tophat(wavefunction, grid, v_grid, a, v0, n_grid, real_cell):
#     rows=n_grid
#     cols=n_grid
#     v_grid=np.array([[(0.0) for _ in range(cols)] for _ in range(rows)])
#     #r=[grid.x_mesh,grid.y_mesh]
#     rx=grid.x_mesh
#     ry=grid.y_mesh
#     for i in range(n_grid):
#         for k in range(n_grid):
#             rx_prime=grid.x_mesh[i][k]
#             ry_prime=grid.y_mesh[i][k]
#             diff_x=rx-rx_prime
#             diff_y=ry-ry_prime
#             diff=[diff_x,diff_y]
#             r_diff=np.sqrt((diff[0]**2)+(diff[1]**2))
#             for n in range(n_grid):
#                 for m in range(n_grid):
#                     if r_diff[n][m]<=a:
#                         v_grid[i][k]+=v0*wavefunction.density()[n][m]*real_cell
#                     else:
#                         v_grid[i][k]+=0.0
#     return v_grid
# =============================================================================


def softcore_kernel(grid, radius, V):
    """
    Top-hat interaction kernel U(|r|).
    """
    h_bar=1
    m=1
    n0=1
    kernel = np.zeros_like(grid.x_mesh)
    mask = (grid.x_mesh**2 + grid.y_mesh**2) <= radius**2

    # Normalize kernel so that integral = U0
    kernel[mask] = (V) / (np.pi*(radius**2))

    return kernel

def kernel_fourier(grid, kernel):
    return np.fft.fftn(np.fft.ifftshift(kernel))

def real_tophat(wavefunction, kernel_k,grid):
    """
    Compute V_int(r) = (U * |psi|^2)(r)
    """
    density = wavefunction.density()
    cell_area = grid.grid_spacing_product
    density_k = np.fft.fftn(density)
    V_k = cell_area*kernel_k * density_k
    #V = cell_area*np.real(np.fft.ifftn(V_k))
    V = np.real(np.fft.ifftn(V_k))

    return V
    


# =============================================================================
# def real_dipole(wavefunction, grid, const, moment, n_grid,fudge):
#     rows=n_grid
#     cols=n_grid
#     v_grid=np.array([[(0.0) for _ in range(cols)] for _ in range(rows)])
#     for i in range(n_grid):
#         for j in range(n_grid):
#             r1=[grid.x_mesh[i][j],grid.y_mesh[i][j]]
#             for m in range(n_grid):
#                 for n in range(n_grid):
#                     r2=[grid.x_mesh[m][n],grid.y_mesh[m][n]]
#                     diff=r2-r1
#                     if np.dot(diff,diff)<=fudge:
#                         pass
#                     else:
#                         R=np.sqrt(np.dot(diff,diff))
#                         M=np.sqrt(np.dot(moment,moment))
#                         cos_theta=np.dot(R,M)/(R*M)
#                         dens1=wavefunction.density()[i][j]
#                         dens2=wavefunction.density()[m][n]
#                         v_grid[i][j]+=np.sqrt(dens1*dens2)(const**2)*(1-3*(cos_theta**2))/(R**3)
# =============================================================================
def real_dipole(wavefunction, grid, const, moment, n_grid,fudge,real_cell):
    density = wavefunction.density()
    cell_area = grid.grid_spacing_product
    density_k = np.fft.fftn(density)
    
# =============================================================================
# def fourier_dipole(wavefunction, grid, const, moment, n_grid,fudge):
#     wavefunction.fft()
#     rows=n_grid
#     cols=n_grid
#     v_grid=np.array([[(0.0) for _ in range(cols)] for _ in range(rows)])
#     for i in range(n_grid):
#         for j in range(n_grid):
#             k1=[grid.fourier_x_mesh[i][j],grid.fourier_y_mesh[i][j]]
#             for m in range(n_grid):
#                 for n in range(n_grid):
#                     k2=[grid.fourier_x_mesh[m][n],grid.fourier_y_mesh[m][n]]
#                     diff=k2-k1
#                     if np.dot(diff,diff)<=fudge:
#                         pass
#                     else:
#                         R=np.sqrt(np.dot(diff,diff))
#                         M=np.sqrt(np.dot(moment,moment))
#                         cos_theta=np.dot(R,M)/(R*M)
#                         dens1=np.abs(wavefunction.fourier_component[i][j])
#                         dens2=np.abs(wavefunction.fourier_component[m][n])
#                         v_grid[i][j]+=(np.sqrt(dens1*dens2))*(const**2)*(3*(cos_theta**2)-1)
#     return v_grid
# =============================================================================

            
    
def nzfrac(wavefunction,n_grid,zero_index):
    k_total_density=0.0
    wavefunction.fft()
    for i in range(n_grid):
        for j in range(n_grid):
            k_total_density+=np.abs(wavefunction.fourier_component[i][j])**2
    zero_density=np.abs(wavefunction.fourier_component[zero_index[0],zero_index[1]])**2
    return (k_total_density-zero_density)/k_total_density


def Energy(wavefunction,grid,v_grid,m,g,real_cell,k_cell,h_bar):
    wavefunction.fft()
    K_sqrd=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    N=grid.num_points_x*grid.num_points_y
    KE = np.sum((h_bar**2 / (2*m)) *K_sqrd *(np.abs(wavefunction.fourier_component)**2)/(4*N))
    dens = wavefunction.density()
    wavefunction.ifft()
    E_g = 0.5 * g * np.sum(dens**2) * real_cell
    E_U = 0.5 * np.sum(dens * v_grid) * real_cell
    return KE + E_g + E_U

def Energy_component(wavefunction,grid,v_grid,m,g,real_cell,k_cell,h_bar):
    density=np.abs(wavefunction)**2
    N=grid.num_points_x*grid.num_points_y
    fourier_component=np.fft.fft2(wavefunction)/N
    K_sqrd=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    KE = np.sum((h_bar**2 / (2*m)) *K_sqrd *(np.abs(fourier_component)**2))/(4*N)
    dens = density
    E_g = 0.5 * g * np.sum(dens**2) * real_cell
    E_U = 0.5 * np.sum(dens * v_grid) * real_cell
    return KE + E_g + E_U
 
def KE(wavefunction,grid,v_grid,m,g,real_cell,k_cell,h_bar):
    wavefunction.fft()
    K_sqrd=(grid.fourier_x_mesh**2)+(grid.fourier_y_mesh**2)
    N=grid.num_points_x*grid.num_points_y
    KE = np.sum((h_bar**2 / (2*m)) *K_sqrd *(np.abs(wavefunction.fourier_component)**2))/(4*N)
    return KE

def E_U(wavefunction,grid,v_grid,m,g,real_cell,k_cell,h_bar):
    dens = wavefunction.density()
    E_U = 0.5 * np.sum(dens * v_grid) * real_cell
    return E_U

           
def CNM(wavefunction,grid,lattice_spacing,h_bar,m,v_grid,n_grid,g,real_cell,k_cell):
    rows=n_grid
    cols=n_grid
    diff_grid=np.array([[(0.0) for _ in range(cols)] for _ in range(rows)])
    for i in range(n_grid):
        for j in range(n_grid):
            dens1=wavefunction.density()[i][j]
            if i==0:
                dens1_minus=wavefunction.density()[-1][j]
                dens1_plus=wavefunction.density()[1][j]
                ddx=(dens1_plus-dens1_minus)/(2*lattice_spacing)
                ddx2=(dens1_plus+dens1_minus-(2*dens1))/(lattice_spacing**2)
                if j==0:
                    dens2_minus=wavefunction.density()[i][-1]
                    dens2_plus=wavefunction.density()[i][1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)                
                        
                elif j==(n_grid-1):
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][0]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
                else:
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][j+1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
                    
            elif i==(n_grid-1):
                dens1_minus=wavefunction.density()[i-1][j]
                dens1_plus=wavefunction.density()[0][j]
                ddx=(dens1_plus-dens1_minus)/(2*lattice_spacing)
                ddx2=(dens1_plus+dens1_minus-(2*dens1))/(lattice_spacing**2)
                if j==0:
                    dens2_minus=wavefunction.density()[i][-1]
                    dens2_plus=wavefunction.density()[i][1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)                
                        
                elif j==(n_grid-1):
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][0]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
                else:
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][j+1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
                    
            else:
                dens1_minus=wavefunction.density()[i-1][j]
                dens1_plus=wavefunction.density()[i+1][j]
                ddx=(dens1_plus-dens1_minus)/(2*lattice_spacing)
                ddx2=(dens1_plus+dens1_minus-(2*dens1))/(lattice_spacing**2)
                if j==0:
                    dens2_minus=wavefunction.density()[i][-1]
                    dens2_plus=wavefunction.density()[i][1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)                
                        
                elif j==(n_grid-1):
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][0]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
                else:
                    dens2_minus=wavefunction.density()[i][j-1]
                    dens2_plus=wavefunction.density()[i][j+1]
                    ddy=(dens2_plus-dens2_minus)/(2*lattice_spacing)
                    ddy2=(dens2_plus+dens2_minus-(2*dens1))/(lattice_spacing**2)
            dell_sqrd=(ddx**2)*(ddy**2)
            dell_dell=ddx2+ddy2
            diff_grid[i][j]=(((h_bar**2)/(4*m))*(((dell_sqrd)/(2*dens1**2))-(dell_dell/dens1)))+v_grid[i][j]
        return diff_grid
            
            
def optimisation(wavefunction,grid,lattice_spacing,h_bar,m,v_grid,n_grid,g,real_cell,k_cell,v0):
    func=0.0
    for i in range(n_grid):
        for j in range(n_grid):
            func+=CNM(wavefunction,grid,lattice_spacing,h_bar,m,v_grid,n_grid,g,real_cell,k_cell)[i][j]
    v_grid=real_tophat(wavefunction, grid, v_grid, lattice_spacing, v0, n_grid, real_cell)
    return func
            
    
def radial_average(k, omega, nbins=100):
    k_flat = k.flatten()
    o_flat = omega.flatten()

    bins = np.linspace(0, k_flat.max(), nbins)
    omega_avg = np.zeros(nbins-1)
    k_avg = np.zeros(nbins-1)

    for i in range(nbins-1):
        mask = (k_flat >= bins[i]) & (k_flat < bins[i+1])
        if np.any(mask):
            omega_avg[i] = np.mean(o_flat[mask])
            k_avg[i] = np.mean(k_flat[mask])

    return k_avg, omega_avg

def small_perturbation(wavefunction,grid,k,magnitude):
    R=np.sqrt((grid.x_mesh**2)+(grid.y_mesh**2))
    dot=np.dot(k,R)
    wavefunction.component=wavefunction.component*(1+(magnitude*np.cos(dot)))
    return wavefunction
    
def extract_lattice_constant_fft(density, grid):
    n_k = np.fft.fftn(density)
    S_k = np.abs(n_k)**2

    # radial wavevector magnitude
    kx = grid.fourier_x_mesh
    ky = grid.fourier_y_mesh
    k_mag = np.sqrt(kx**2 + ky**2)

    # mask out k≈0
    mask = k_mag > 1e-6

    # find dominant Bragg peak
    idx = np.argmax(S_k[mask])
    G = k_mag[mask][idx]

    a_lat = 2*np.pi / G
    return a_lat
  
def delta_int(wavefunction,g_mag):
    density=wavefunction.density()
    return g_mag*density