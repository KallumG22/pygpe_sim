# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
##Read Me: The sections and their purposes have been denoted above each one with "##" preceeding them. Each section is then also ended with "##". All sections are intended to be run independently of one another and should be hashed or unhashed as such. 
## Similarly, if part of a section has been double hashed, it was used for testing or checking the results of the code and does not need to be run with the rest of the section. 
import numpy as np
import scipy as sp
import matplotlib as plt
import matplotlib.pyplot as pyp
#Constant definitions
M=2*(10**30)
mh=1.67*(10**-27)
kb=1.380649*(10**-23)
G=6.6743*(10**-11)
gdens0=5*(10**-7)
AU=1.5*(10**11)
intdens=1000
a=10**-6
N=200000
L=1.5
Nx=151
h=L/Nx
R=100*AU

##Basic functional definitions
def omega(M,R):
    return np.sqrt(M*G/(R**3))
def Temp(R):
    return 264/(np.sqrt(R/AU))
def soundspeed(R):
    return np.sqrt((Temp(R)*kb)/(2*mh))
def Hscale(M,R):
    return soundspeed(R)/omega(M,R)
def midplanegdens(R):
    return gdens0*((R/AU)**(-3))
def gasdens(M,z,R):
    return midplanegdens(R)*(np.exp(-(z**2)/(2*(Hscale(M,R)**2))))
def ts(M,z,R):
    return np.sqrt(np.pi/8)*(intdens*a/(soundspeed(R)*gasdens(M,(z*Hscale(M,R)),R)))
def uz(M,z,R,a):
    return -1*(omega(M,R)**2)*ts(M,z,R)*z
def uzprime(M,z,R):
    return -1*(omega(M,R))*ts(M,z,R)*(z)
def Dt(M,z,R):
    return h/np.abs(uzprime(M,z[-1],R))

def upwind(M,z,z1,R,rho_0,rho_1,dt):
    rto=dt/h
    a1=rto*np.abs(uzprime(M,z,R))
    a2=rto*np.abs(uzprime(M,z1,R))
    rho_new=((1-a1)*rho_0)+(a2*rho_1)
    return rho_new

def time_s(M,R,N):
    return N/omega(M,R)   
##First section just testing out the advection upwind method
#zprime=list(np.linspace(0,L,num=Nx))
def initialrho(M,zprime,R):
    rho_t0=[]
    for i in range(len(zprime)):
        rho_t0.append((0.01/midplanegdens(R))*gasdens(M,(zprime[i]*Hscale(M,R)),R))
    return rho_t0
def rhog_func(M,zprime,R):
    rhog=[]
    for i in range(len(zprime)):
        rhog.append(gasdens(M,(zprime[i]*Hscale(M,R)),R)/midplanegdens(R))
    return rhog
    

#tprime_end=soundspeed(R)/np.abs(uzprime(M,zprime[-1],R))
def timestep(M,zprime,R,rho_t):
    for i in range(len(zprime)):
        if i<(len(zprime)-1):
            rho_t[i]=upwind(M,zprime[i],zprime[i+1],R,rho_t[i],rho_t[i+1],(tprime_end/N))
        else:
            rho_t[i]=0.0
    return rho_t

# t_list=np.linspace(0,tprime_end,N)
# rho_init=initialrho(M,zprime,R)
# rho_z0_t=[]
# rho_t=(initialrho(M,zprime,R))

# for i in range(len(t_list)):
#     if rho_t[0]<=1.0:
#         rho_t=(timestep(M,zprime,R,rho_t))
#         rho_z0_t.append(rho_t[0])
#     else:
#         final_tprime=t_list[i]    
#         print(final_tprime)
#         break
# Omega=omega(M,R)
# final_t=time_s(M,R,final_tprime)
# final_t_real=tprime_end/(omega(M,R)*86400*365*(10**6))
# final_t_Myr=final_t/(86400*365*(10**6))
# print("dt=", tprime_end/N)
# print("Final time in seconds=", final_t)
# print("Final time in Myr=", final_t_Myr)
# print("Grid speed=", h/(tprime_end/N))
# print("U prime max=", np.abs(uzprime(M,zprime[-1],R)))
# pyp.plot(zprime,rho_init)
# pyp.plot(zprime,rho_t)
# pyp.plot(t_list,rho_z0_t)
# pyp.show()
##

##Section for producing advection formation times for a range of radius values.
# R_list=np.linspace(1,50*AU,50)
# t_final_list_Myr=[]
# for j in range(len(R_list)):
#     tprime_end=soundspeed(R_list[j])/np.abs(uzprime(M,zprime[-1],R_list[j]))
#     t_list=np.linspace(0,tprime_end,N)
#     rho_init=initialrho(M,zprime,R_list[j])
#     rho_z0_t=[]
#     rho_t=(initialrho(M,zprime,R_list[j]))
#     for i in range(len(t_list)):
#         if rho_t[0]<=1.0:
#             rho_t=(timestep(M,zprime,R_list[j],rho_t))
#             rho_z0_t.append(rho_t[0])
#         else:
#             final_tprime=t_list[i]    
#             final_t=time_s(M,R_list[j],final_tprime)
#             final_t_Myr=final_t/(86400*365*(10**6))
#             t_final_list_Myr.append(final_t_Myr)
#             break

#pyp.plot(R_list[1:51],t_final_list_Myr[1:51])
#pyp.title("Distance to Sun vs Time to Reach Relative Density")
#pyp.xlabel("Distance to Sun/m")
#pyp.ylabel("Time to reach 1.0 Relative Density/Myr")
#pyp.savefig("Distance vs Density Time Smooth")
#pyp.show()


## pyp.plot(zprime,rho_t)
## pyp.plot(zprime,rho_init)
## pyp.xlabel("Scaled z Value")
## pyp.ylabel("Scaled Dust Density")
## pyp.title("Dust Density z Distribution at 50AU")
## pyp.savefig("Dust Density z Distribution at 50AU")    
##

def upwind(M,z,z1,R,rho_0,rho_1,dt):
    rto=dt/h
    a1=rto*np.abs(uzprime(M,z,R))
    a2=rto*np.abs(uzprime(M,z1,R))
    rho_new=((1-a1)*rho_0)+(a2*rho_1)
    return rho_new

def upwind2(M,zprime,rho_pre,rho,rho_post,rhog_pre,rhog,rhog_post,R,dt,alpha):
    u_pre=rho_pre/rhog_pre
    u=rho/rhog
    u_post=rho_post/rhog_post
    du=(u_post-u)/(h)
    d2u=(u_pre-(2*u)+u_post)/(h**2)
    diff=-alpha*rhog*((-zprime*du)+d2u)*dt
    return diff

def timestep_improved(M,zprime,rho_t,rhog,R,alpha):
    for i in range(len(zprime)):
        if i==0:
            rho_t[i]=upwind(M,zprime[i],zprime[i+1],R,rho_t[i],rho_t[i+1],(tprime_end/N))-upwind2(M,zprime[i],rho_t[i+1],rho_t[i],rho_t[i+1],rhog[i+1],rhog[i],rhog[i+1],R,(tprime_end/N),alpha)
        elif i<(len(zprime)-1):
            rho_t[i]=upwind(M,zprime[i],zprime[i+1],R,rho_t[i],rho_t[i+1],(tprime_end/N))-upwind2(M,zprime[i],rho_t[i-1],rho_t[i],rho_t[i+1],rhog[i-1],rhog[i],rhog[i+1],R,(tprime_end/N),alpha)
        else:
            rho_t[i]=0.0
    return rho_t

##This section was used to determine alpha in the advection-diffusion regime
# L=1.5
# Nx=151
# N=200000
# alpha=1e-4
# zprime=np.linspace(0,L,num=(Nx+1))
# tprime_end=soundspeed(R)/np.abs(uzprime(M,zprime[-1],R))
# t_list=np.linspace(0,tprime_end,N)
# rho_init=initialrho(M,zprime,R)
# rho_t=(initialrho(M,zprime,R))
# rhog=rhog_func(M,zprime,R)
# rho=[rho_init]
# for i in range(N):
#     rho_t=(timestep_improved(M,zprime,rho_t,rhog,R,alpha))
# z=[]
# for j in range(len(zprime)):
#     z.append(zprime[j]*Hscale(M,R)/AU)
# # pyp.plot(zprime,rho[1])
# # pyp.plot(zprime,rhog)

# # for i in range(len(rho)):
# #     pyp.plot(zprime,rho[i])
# pyp.plot(z,rho_t)
# pyp.title("Scaled Density vs z position at R=100AU")
# pyp.xlabel("z position/AU")
# pyp.ylabel("Scaled Density")
# pyp.savefig("Alpha determination graph alpha=1e-4")
# pyp.show() 
##

##This section is the code for determining the minimum dust particle size to allow for planetary formation at gas giant radii from the sun
L=2.0
Nx=500
h=L/Nx
R=30*AU
a_list=[1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10]
a=a_list[5]
alpha=1e-4
tprime_end=(86400*365*(10**6))*omega(M,R)
zprime=np.linspace(0,L,num=(Nx+1))
N_min1=np.abs(uzprime(M,zprime[-1],R))*Nx*tprime_end/L
N_min2=2*tprime_end*alpha/(h**2)
if N_min1>=N_min2:
    N=int(1.5*N_min1)
else:
    N=int(1.5*N_min2)

print("Number of timesteps=", N)    
if N>1e10:
    print("N too large for computer")
    quit()

t_list=np.linspace(0,tprime_end,N)
rho_init=initialrho(M,zprime,R)
rho_t=(initialrho(M,zprime,R))
rhog=rhog_func(M,zprime,R)
rho=[rho_init]
print("dt=", tprime_end/N)
print("Grid speed=", h/(tprime_end/N))
print("U prime max=", np.abs(uzprime(M,zprime[-1],R)))
print("Diffusion Condition=", ((h**2)/(2*(tprime_end/N)*alpha)))
rho_0=[]
difference=[0.0]
for i in range(N):
    if difference[i]>=0.0:
        if rho_t[0]<=1.0:
            rho_t=(timestep_improved(M,zprime,rho_t,rhog,R,alpha))
            rho_0.append(rho_t[0])
            if i==0:
                difference.append(0.0)
            else:
                difference.append(rho_0[i]-rho_0[i-1])
        else:
            final_index=i
            final_tprime=t_list[i]    
            print(final_tprime)
            print("Final index=", i)
            print("Reached 1.0")
            break
    else:
        final_index=i
        final_tprime=t_list[i]    
        print(final_tprime)
        print("Final index=", i)
        print("Started decreasing")
        break
print("Max central density=", max(rho_0))
print("This occured at index=", rho_0.index(max(rho_0)))
final_tprime=t_list[i]
print("Final index=", i)          
Omega=omega(M,R)
final_t=time_s(M,R,final_tprime)
final_t_Myr=final_t/(86400*365*(10**6))
print("Final time in seconds=", final_t)
print("Final time in Myr=", final_t_Myr)
pyp.plot(zprime,rho_t)
pyp.title("Scaled Density vs scaled z for R=30AU, a=1e-1m")
pyp.xlabel("z'")
pyp.ylabel("Scaled Density")
# pyp.savefig("Neptune minimum particle size a=1e-1m")
##


##This small section allowed for checking the evolution of the central (z=0) density against time as a means of checking what was going on
# # rho_0=[]
# t=[]
# for j in range(len(rho_0)):
# #     rho_0.append(rho[j][0])
#       t.append(t_list[j])
# pyp.plot(t,rho_0)
##
pyp.show()
##



##This was the initial version of the above and is not necessary
# for j in range(len(a_list)):
#     a=a_list[j]
#     for i in range(k):
#         if rho_t[0]<=1.0:
#             rho_t=(timestep_improved(M,zprime,rho_t,rhog,R,alpha))
#             rho.append(rho_t)
#         else:
#             final_index=i
#             final_tprime=t_list[i]    
#             print(final_tprime)
#             print("Final index=", i)
#             break
#     final_tprime=t_list[i]
#     print("Final index=", i)          
#     Omega=omega(M,R)
#     final_t=time_s(M,R,final_tprime)
#     final_t_Myr=final_t/(86400*365*(10**6))
#     print("dt=", tprime_end/N)
#     print("Final time in seconds=", final_t)
#     print("Final time in Myr=", final_t_Myr)
#     print("Grid speed=", h/(tprime_end/N))
#     print("U prime max=", np.abs(uzprime(M,zprime[-1],R)))
#     print("CFL condition=", ((h**2)/(2*(tprime_end/N)*alpha)))
#     pyp.plot(zprime,rho_t)
#     pyp.show()
##

##This section measures the strength of numerical diffusion from the advection approximation at the gas giant radii from the sun to demonstrate it is negligible
def NumericalDiffusion(M,zprime,R,dt,h):
    rto=dt/h
    a=rto*np.abs(uzprime(M,zprime,R))
    ldtrm=np.abs(uzprime(M,zprime,R))*h/2
    return ldtrm*(1-a)
tprime_end=(86400*365*(10**6))*omega(M,R)
L=2.0
alpha=1e-4
#Jupiter
N_jupiter=1240083258
R_jupiter=5*AU
dt_jupiter=tprime_end/N_jupiter
Nz_jupiter=500
L_jupiter=L
h_jupiter=L_jupiter/Nz_jupiter
zprime_jupiter=list(np.linspace(0,L_jupiter,num=Nz_jupiter))
D_jupiter=NumericalDiffusion(M, zprime_jupiter[-1], R_jupiter,dt_jupiter, h_jupiter)
rhog_jupiter=rhog_func(M, zprime_jupiter, R_jupiter)
print("Strength of actual diffusion=", rhog_jupiter[0]*alpha)
print("Strength of Numerical Diffusion for Jupiter, D=", D_jupiter)  

#Saturn
N_saturn=1474715834
R_saturn=10*AU
dt_saturn=tprime_end/N_saturn
Nz_saturn=500
L_saturn=L
h_saturn=L_saturn/Nz_saturn
zprime_saturn=list(np.linspace(0,L_saturn,num=Nz_saturn))
D_saturn=NumericalDiffusion(M, zprime_saturn[-1], R_saturn,dt_saturn, h_saturn)
rhog_saturn=rhog_func(M, zprime_saturn, R_saturn)
print("Strength of actual diffusion=", rhog_saturn[0]*alpha)
print("Strength of Numerical Diffusion for Saturn, D=", D_saturn) 

#Uranus
N_uranus=1731397330
R_uranus=19*AU
dt_uranus=tprime_end/N_uranus
Nz_uranus=500
L_uranus=L
h_uranus=L_uranus/Nz_uranus
zprime_uranus=list(np.linspace(0,L_uranus,num=Nz_uranus))
D_uranus=NumericalDiffusion(M, zprime_uranus[-1], R_uranus,dt_uranus, h_uranus)
rhog_uranus=rhog_func(M, zprime_uranus, R_uranus)
print("Strength of actual diffusion=", rhog_uranus[0]*alpha)
print("Strength of Numerical Diffusion for Uranus, D=", D_uranus) 

#Neptune
N_neptune=1940835186
R_neptune=30*AU
dt_neptune=tprime_end/N_neptune
Nz_neptune=500
L_neptune=L
h_neptune=L_neptune/Nz_neptune
zprime_neptune=list(np.linspace(0,L_neptune,num=Nz_neptune))
D_neptune=NumericalDiffusion(M, zprime_neptune[-1], R_neptune,dt_neptune, h_neptune)
rhog_neptune=rhog_func(M, zprime_neptune, R_neptune)
print("Strength of actual diffusion=", rhog_neptune[0]*alpha)
print("Strength of Numerical Diffusion for Neptune, D=", D_neptune)   
##
   



