# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 14:48:39 2025

@author: kallu
"""

import numpy as np
import matplotlib.pyplot as plt
N=10 #Number of rings you want
tri_grid=4*(N+1) #needs to be even for this to work and for N rings must be minimum 4*(N+1)
a = 1e-6 #no restrictions, just sets scale (i.e. lattice constant)
# =============================================================================
#This bit sets up the full triangular lattice, more or less just a freaky co-ordinate transform
#basically just assigns a triangular co-ordinate to each lattice point relative to the central point which is assigned (0,0) (index [tri_grid,tri_grid])
# =============================================================================
# rows, cols = tri_grid, tri_grid
# tri_init_grid = [[1 for _ in range(cols)] for _ in range(rows)]
# for i in range(tri_grid):
#     for k in range(tri_grid):
#         #init_grid[i][k]=np.array([k,i])
#         if (i-(tri_grid/2))%2==0:
#             tri_init_grid[i][k]=np.array([a*(k-(tri_grid/2)),(0.5*a*np.sqrt(3))*(i-(tri_grid/2))])
#         else:
#             tri_init_grid[i][k]=np.array([(a*(k-(tri_grid/2))+(0.5*a)),(0.5*a*np.sqrt(3))*(i-(tri_grid/2))])
# =============================================================================
# =============================================================================            
# =============================================================================
#This bit was just so I could test whether it was producing only and all of the correct vectors 
#a1 = a*np.array([1, 0])
#a2 = a*np.array([1/2, np.sqrt(3)/2])

# G_vectors = [
#     np.array([0, 0]),
#     a1, -a1,
#     a2, -a2,
#     a1 + a2, -a1 - a2, 2*a2, 2*a2+a1,2*a2+2*a1,a2+2*a1,2*a1,a1-a2,-2*a2,-2*a2-a1,-2*a2-2*a1,-a2-2*a1,-2*a1,-a1+a2
# ]
# =============================================================================
#This bit just gives the transform between the index space and the actual co-ordinates 
#k=2 #Number of a1 vectors away from G0
#l=-1 #Number of a2 vectors away from G0
#x=l/2
#m=k+(l/2)
#n=2*x
#u=18 #index in previous G_vectors array (for testing)
#For testing, or if you want to extract a specific lattice vector from the grid 
# print(np.dot(G_vectors[u],tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)]))        
# print(G_vectors[u])
# print(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
# =============================================================================
#This is all just checking it works
# =============================================================================
#This just plots the whole grid if you need it for whatever reason
# =============================================================================
# x_coords=[]
# y_coords=[]
# for i in range(tri_grid):
#     for k in range(tri_grid):
#         x_coords.append(tri_init_grid[i][k][0])
#         y_coords.append(tri_init_grid[i][k][1])
# plt.plot(x_coords, y_coords, marker='o', color='k', linestyle='none')
# plt.show()
# =============================================================================
# =============================================================================
#This actually produces the rings and associated lattice vectors
# =============================================================================
# shift_factor=a*1e-2 #Allows for toggling with the locus so floating point errors don't eliminate points which should be in the lattice
# G_vectors=[]#Lattice vector storage
# for n in range(-N,(N+1)):
#     for m in range(-N,(N+1)):
#         if np.linalg.norm(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])>(a*N):
#             pass
#         else:
#             G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
# =============================================================================
# =============================================================================
#         if N<=6:
#             mag=np.dot(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)],tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#             if mag>((a*N)**2):
#                 pass
#             else:
#                 G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#         else:
#             y=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][1]
#             x=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][0]
#             h=N*a*np.sqrt(3)/2
#             grad=np.sqrt(3)
#             intercept=N*a*grad
#             if y<=((grad*x)+intercept+(shift_factor)) and y<=((-grad*x)+intercept+(shift_factor)) and y>=((-grad*x)-intercept-(shift_factor)) and y>=((grad*x)-intercept-(shift_factor)) and y>=-h and y<=h:
#                 G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#             else:
#                 pass
# =============================================================================
#You'll notice a very convenient fact, that being that each ring falls within the circle of radius (a*N) for ring sizes up to 6a
#After this had to construct the locus of a hexagon to make it work, also had to fiddle to get some erroneous points back in
#This plots the rings (more so I could check than anything else)
# =============================================================================
# G_x=[]
# G_y=[]
# for i in range(len(G_vectors)):
#     G_x.append(G_vectors[i][0])
#     G_y.append(G_vectors[i][1])
# plt.plot(G_x,G_y,marker='x', color='k', linestyle='none')
# plt.show()
# =============================================================================

def real_vectors(N_rings,a_constant):
    N=N_rings #Number of rings you want
    tri_grid=4*(N+1) #needs to be even for this to work and for N rings must be minimum 4*(N+1)
    a=a_constant #no restrictions, just sets scale (i.e. lattice constant)
    # =============================================================================
    #This bit sets up the full triangular lattice, more or less just a freaky co-ordinate transform
    #basically just assigns a triangular co-ordinate to each lattice point relative to the central point which is assigned (0,0) (index [tri_grid,tri_grid])
    rows, cols = tri_grid, tri_grid
    tri_init_grid = [[1 for _ in range(cols)] for _ in range(rows)]
    T=[[1,0.5],[0,(np.sqrt(3)/2)]]
    for i in range(tri_grid):
        for k in range(tri_grid):
            tri_init_grid[i][k]=np.matmul(T,[[a*(k-(tri_grid/2))],[(0.5*a*np.sqrt(3))*(i-(tri_grid/2))]])
    # =============================================================================            
    #shift_factor=a*fudge_factor #Allows for toggling with the locus so floating point errors don't eliminate points which should be in the lattice
    real_vectors=[]#Lattice vector storage
    for n in range(-N,(N+1)):
        for m in range(-N,(N+1)):
            if np.linalg.norm(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])>(a*N):
                pass
            else:
                real_vectors.append(np.array(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)]))
# =============================================================================
#             if N<=6:
#                 mag=np.dot(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)],tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#                 if mag>((a*N)**2):
#                     pass
#                 else:
#                     G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#             else:
#                 y=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][1]
#                 x=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][0]
#                 h=N*a*np.sqrt(3)/2
#                 grad=np.sqrt(3)
#                 intercept=N*a*grad
#                 if y<=((grad*x)+intercept+(shift_factor)) and y<=((-grad*x)+intercept+(shift_factor)) and y>=((-grad*x)-intercept-(shift_factor)) and y>=((grad*x)-intercept-(shift_factor)) and y>=-h and y<=h:
#                     G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#                 else:
#                     pass
# =============================================================================
    return real_vectors

def G_vectors(N_rings,b_constant):
    N=N_rings #Number of rings you want
    tri_grid=4*(N+1) #needs to be even for this to work and for N rings must be minimum 4*(N+1)
    a=b_constant #no restrictions, just sets scale (i.e. lattice constant)
    # =============================================================================
    #This bit sets up the full triangular lattice, more or less just a freaky co-ordinate transform
    #basically just assigns a triangular co-ordinate to each lattice point relative to the central point which is assigned (0,0) (index [tri_grid,tri_grid])
    rows, cols = tri_grid, tri_grid
    tri_init_grid = [[1 for _ in range(cols)] for _ in range(rows)]
    T=[[(np.sqrt(3)/2),0],[(-0.5),1]]
    for i in range(tri_grid):
        for k in range(tri_grid):
            tri_init_grid[i][k]=np.matmul(T,[[a*(k-(tri_grid/2))],[(0.5*a*np.sqrt(3))*(i-(tri_grid/2))]])
    # =============================================================================            
    #shift_factor=a*fudge_factor #Allows for toggling with the locus so floating point errors don't eliminate points which should be in the lattice
    G_vectors=[]#Lattice vector storage
    for n in range(-N,(N+1)):
        for m in range(-N,(N+1)):
            if np.linalg.norm(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])>(a*N):
                pass
            else:
                G_vectors.append(np.array(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)]))
# =============================================================================
#             if N<=6:
#                 mag=np.dot(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)],tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#                 if mag>((a*N)**2):
#                     pass
#                 else:
#                     G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#             else:
#                 y=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][1]
#                 x=tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)][0]
#                 h=N*a*np.sqrt(3)/2
#                 grad=np.sqrt(3)
#                 intercept=N*a*grad
#                 if y<=((grad*x)+intercept+(shift_factor)) and y<=((-grad*x)+intercept+(shift_factor)) and y>=((-grad*x)-intercept-(shift_factor)) and y>=((grad*x)-intercept-(shift_factor)) and y>=-h and y<=h:
#                     G_vectors.append(tri_init_grid[int((tri_grid/2)+n)][int((tri_grid/2)+m)])
#                 else:
#                     pass
# =============================================================================
    return G_vectors

def rand_initialising_func(G_vectors,co_ord,alpha0):
    list_sum=0.0
    for i in range(len(G_vectors)):
        #list_sum+=alpha0[i]*(np.exp(1j*np.dot(G_vectors[i],co_ord)))
        list_sum+=alpha0[i]*(np.exp(1j*((G_vectors[i][0]*co_ord[0])+(G_vectors[i][1]*co_ord[1]))))
    return list_sum[0]


