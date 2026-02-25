#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kk_fig23_scan.py

Standalone (CPU) reproduction-oriented code following Kunimi & Kato (arXiv:1205.2126v3)
Appendix I/II:
  - Solve GP in truncated reciprocal lattice basis (triangular) by self-consistent diagonalization.
  - For each interaction strength g, find *metastable* SS state at q=0 (do NOT require it to be the ground state).
  - Optionally scan ground-state SS at q=0; if absent, relax at finite q values to find a GS SS candidate.
  - For that SS branch, find critical qa where:
      * Dynamical instability (DI): max |Im ε| crosses threshold
      * Landau instability (LI): min Re ε (positive-norm, ~real modes) crosses 0
  - Also plot uniform SF Landau curve q_c = min_k E(k)/k.

Key fixes vs earlier attempts:
  - Never gate SS calculation on "phase0" being SS; metastable SS is solved directly.
  - Robust DI test: ignores Goldstone/near-zero modes and uses an absolute + relative Im threshold.
  - Avoid k=0 and ultra-tiny k that produce spurious Im parts.
  - Continuation in q within each g and continuation in g within each chunk.
  - Multiprocessing over g chunks (safe on Windows via __main__).

Outputs:
  <out>.csv
  <out>_fig2_like.png
  <out>_fig3_like.png

Dependencies: numpy, scipy, matplotlib
"""

from __future__ import annotations


# ---- limit BLAS threads (important for multiprocessing) ----
import os as _os
for _v in [
    "OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"
]:
    _os.environ.setdefault(_v, "1")

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray
from scipy.linalg import eigh, eig
from scipy.special import j1
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
from pathlib import Path


# ========================== Interaction ==========================

def vbar_softcore(k: float, g: float) -> float:
    """V̄(k)=2 g J1(k)/k with limit V̄(0)=g (units ħ=m=a=n0=1)."""
    if k == 0.0:
        return float(g)
    return float(2.0 * g * (j1(k) / k))


def vbar_softcore_arr(k: NDArray[np.float64], g: float) -> NDArray[np.float64]:
    k = np.asarray(k, dtype=np.float64)
    out = np.empty_like(k)
    m = k < 1e-12
    out[m] = g
    ks = k[~m]
    out[~m] = 2.0 * g * (j1(ks) / ks)
    return out


# ========================== Lattice / basis ==========================

@dataclass(frozen=True)
class ReciprocalBasis:
    kind: str
    lam: float
    hk: NDArray[np.int64]        # (NG,2)
    G: NDArray[np.float64]       # (NG,2)
    G2: NDArray[np.float64]      # (NG,)
    idx_of_hk: Dict[Tuple[int, int], int]
    pair_i: NDArray[np.int64]
    pair_j: NDArray[np.int64]
    pair_dhk: NDArray[np.int64]
    uniq_dhk: NDArray[np.int64]
    dhk_to_didx: Dict[Tuple[int, int], int]
    uniq_kmag: NDArray[np.float64]


def _reciprocal_primitive_tri(lam: float) -> Tuple[np.ndarray, np.ndarray]:
    b1 = (2.0 * np.pi / lam) * np.array([1.0, -1.0 / np.sqrt(3.0)])
    b2 = (2.0 * np.pi / lam) * np.array([0.0,  2.0 / np.sqrt(3.0)])
    return b1, b2


def build_reciprocal_basis_tri(lam: float, NG: int = 61, search_M: int = 10) -> ReciprocalBasis:
    b1, b2 = _reciprocal_primitive_tri(lam)

    cand: List[Tuple[float, int, int, float, float]] = []
    for h in range(-search_M, search_M + 1):
        for k in range(-search_M, search_M + 1):
            G = h * b1 + k * b2
            g2 = float(G[0] * G[0] + G[1] * G[1])
            cand.append((g2, h, k, float(G[0]), float(G[1])))
    cand.sort(key=lambda t: t[0])

    hk = np.zeros((NG, 2), dtype=np.int64)
    G = np.zeros((NG, 2), dtype=np.float64)
    G2 = np.zeros((NG,), dtype=np.float64)
    idx_of_hk: Dict[Tuple[int, int], int] = {}

    used = set()
    out = 0
    for g2, h, k, gx, gy in cand:
        if (h, k) in used:
            continue
        used.add((h, k))
        hk[out] = (h, k)
        G[out] = (gx, gy)
        G2[out] = g2
        idx_of_hk[(h, k)] = out
        out += 1
        if out >= NG:
            break
    if out < NG:
        raise RuntimeError("Increase search_M to get enough G vectors")

    ii, jj, dd = [], [], []
    for i in range(NG):
        hi, ki = int(hk[i, 0]), int(hk[i, 1])
        for j in range(NG):
            hj, kj = int(hk[j, 0]), int(hk[j, 1])
            ii.append(i)
            jj.append(j)
            dd.append((hi - hj, ki - kj))
    pair_i = np.array(ii, dtype=np.int64)
    pair_j = np.array(jj, dtype=np.int64)
    pair_dhk = np.array(dd, dtype=np.int64)

    uniq = np.unique(pair_dhk, axis=0)
    dhk_to_didx = {(int(d[0]), int(d[1])): idx for idx, d in enumerate(uniq)}

    uniq_kmag = np.zeros((uniq.shape[0],), dtype=np.float64)
    for idx, (dh, dk) in enumerate(uniq):
        dG = float(dh) * b1 + float(dk) * b2
        uniq_kmag[idx] = float(np.hypot(dG[0], dG[1]))

    return ReciprocalBasis(
        kind="tri", lam=lam, hk=hk, G=G, G2=G2, idx_of_hk=idx_of_hk,
        pair_i=pair_i, pair_j=pair_j, pair_dhk=pair_dhk,
        uniq_dhk=uniq, dhk_to_didx=dhk_to_didx, uniq_kmag=uniq_kmag
    )


# ========================== GP solver (Appendix I) ==========================

def phase_align(C: NDArray[np.complex128], idx0: int) -> NDArray[np.complex128]:
    c0 = C[idx0]
    if abs(c0) == 0.0:
        return C
    ph = c0 / abs(c0)
    C2 = C / ph
    if C2[idx0].real < 0:
        C2 = -C2
    return C2


def normalize_density(C: NDArray[np.complex128], n0: float = 1.0) -> NDArray[np.complex128]:
    nrm = float(np.vdot(C, C).real)
    if nrm <= 0:
        raise RuntimeError("Bad norm")
    return C * np.sqrt(n0 / nrm)


def compute_rho_deltas(C: NDArray[np.complex128], basis: ReciprocalBasis) -> NDArray[np.complex128]:
    ND = basis.uniq_dhk.shape[0]
    rho = np.zeros((ND,), dtype=np.complex128)
    for i, j, (dh, dk) in zip(basis.pair_i, basis.pair_j, basis.pair_dhk):
        didx = basis.dhk_to_didx[(int(dh), int(dk))]
        rho[didx] += np.conjugate(C[i]) * C[j]
    return rho


def gp_energy_per_particle(C: NDArray[np.complex128], basis: ReciprocalBasis, g: float, q: float) -> float:
    qGx = q + basis.G[:, 0]
    qGy = 0.0 + basis.G[:, 1]
    kin = 0.5 * float(np.sum((qGx*qGx + qGy*qGy) * (np.abs(C)**2)))

    rho = compute_rho_deltas(C, basis)
    Vk = vbar_softcore_arr(basis.uniq_kmag, g)
    vint = 0.5 * float(np.sum(Vk * (np.abs(rho)**2)))
    return float(kin + vint)


def build_gp_hamiltonian(C: NDArray[np.complex128], basis: ReciprocalBasis, g: float, q: float) -> NDArray[np.complex128]:
    NG = basis.G.shape[0]
    rho = compute_rho_deltas(C, basis)
    Vk = vbar_softcore_arr(basis.uniq_kmag, g)
    S = Vk * rho  # S_Δ

    H = np.zeros((NG, NG), dtype=np.complex128)

    qGx = q + basis.G[:, 0]
    qGy = 0.0 + basis.G[:, 1]
    diag = 0.5 * (qGx*qGx + qGy*qGy) + vbar_softcore(0.0, g)
    H[np.arange(NG), np.arange(NG)] = diag.astype(np.complex128)

    hk = basis.hk
    for i in range(NG):
        hi, ki = int(hk[i, 0]), int(hk[i, 1])
        for j in range(NG):
            if i == j:
                continue
            hj, kj = int(hk[j, 0]), int(hk[j, 1])
            dh, dk = (hj - hi, kj - ki)
            didx = basis.dhk_to_didx[(dh, dk)]
            if dh == 0 and dk == 0:
                continue
            H[i, j] = S[didx]

    H = 0.5 * (H + H.conjugate().T)
    return H


@dataclass
class GPSolution:
    C: NDArray[np.complex128]
    mu: float
    energy: float
    iters: int
    converged: bool


def make_seed_tri_ss(basis: ReciprocalBasis, amp: float = 0.08) -> NDArray[np.complex128]:
    NG = basis.G.shape[0]
    C = np.zeros((NG,), dtype=np.complex128)
    idx0 = basis.idx_of_hk.get((0, 0), int(np.argmin(basis.G2)))

    # first shell
    g2 = basis.G2
    nonzero = g2[g2 > 1e-14]
    g2min = float(nonzero.min())
    shell = np.where(np.abs(g2 - g2min) / max(g2min, 1e-12) < 1e-6)[0]
    for idx in shell:
        C[idx] = amp + 0j

    used = float(np.sum(np.abs(C)**2))
    if used >= 1.0:
        C[shell] *= np.sqrt(0.5 / used)
        used = float(np.sum(np.abs(C)**2))
    C[idx0] = np.sqrt(max(1.0 - used, 0.0)) + 0j
    C = normalize_density(C, 1.0)
    C = phase_align(C, idx0)
    return C


def first_shell_indices(basis: ReciprocalBasis) -> NDArray[np.int64]:
    """Indices of the first nonzero |G| shell (excluding hk=(0,0))."""
    idx0 = basis.idx_of_hk.get((0, 0), int(np.argmin(basis.G2)))
    g2 = basis.G2
    nonzero = g2[g2 > 1e-14]
    g2min = float(nonzero.min())
    shell = np.where(np.abs(g2 - g2min) / max(g2min, 1e-12) < 1e-6)[0]
    shell = shell[shell != idx0]
    return shell.astype(np.int64)


def boost_modulation(
    C: NDArray[np.complex128],
    basis: ReciprocalBasis,
    factor: float = 1.6,
) -> NDArray[np.complex128]:
    """Amplify nonzero modes to keep the solver in the SS basin (renormalized)."""
    idx0 = basis.idx_of_hk.get((0, 0), int(np.argmin(basis.G2)))
    Cb = C.astype(np.complex128, copy=True)
    mask = np.ones((Cb.shape[0],), dtype=bool)
    mask[idx0] = False
    Cb[mask] *= float(factor)
    Cb = normalize_density(Cb, 1.0)
    Cb = phase_align(Cb, idx0)
    return Cb


def build_pinning_matrix(basis: ReciprocalBasis, pin_amp: float) -> NDArray[np.complex128]:
    """Small external periodic potential at the first-shell wavevectors.

    This is *not* part of the physical model; it is only a numerical aid to
    keep continuation on a metastable SS branch when the basin is tiny.

    V(r) ~ pin_amp * sum_{G in first-shell} cos(G·r)
    => V_{ΔG} nonzero for ΔG in first-shell.
    """
    if pin_amp == 0.0:
        return np.zeros((basis.G.shape[0], basis.G.shape[0]), dtype=np.complex128)

    NG = basis.G.shape[0]
    Hpin = np.zeros((NG, NG), dtype=np.complex128)

    # Identify first-shell Δhk by magnitude.
    shellG2 = float(basis.G2[first_shell_indices(basis)[0]])
    # Fill off-diagonal couplings for Δ on the first shell.
    for i, j, (dh, dk) in zip(basis.pair_i, basis.pair_j, basis.pair_dhk):
        if i == j:
            continue
        # Compute |ΔG|^2 from integer Δhk (lam scaling cancels ordering).
        # We can compare using the precomputed uniq_kmag via didx.
        didx = basis.dhk_to_didx[(int(dh), int(dk))]
        dkmag = float(basis.uniq_kmag[didx])
        # First-shell radius in k-space:
        kmag_shell = float(np.sqrt(shellG2))
        if abs(dkmag - kmag_shell) < 1e-10:
            Hpin[int(i), int(j)] = complex(pin_amp)

    # Hermitize.
    return 0.5 * (Hpin + Hpin.conjugate().T)


def solve_gp_selfconsistent(
    g: float,
    q: float,
    basis: ReciprocalBasis,
    C_init: NDArray[np.complex128],
    max_iter: int = 220,
    mix: float = 0.35,
    tol_C: float = 1e-10,
    tol_E: float = 1e-12,
    n_eig_keep: int = 6,
    select_mode: str = "min_energy",
    C_ref: Optional[NDArray[np.complex128]] = None,
    Hpin: Optional[NDArray[np.complex128]] = None,
) -> GPSolution:
    NG = basis.G.shape[0]
    idx0 = basis.idx_of_hk.get((0, 0), int(np.argmin(basis.G2)))

    C = phase_align(normalize_density(C_init.astype(np.complex128, copy=True), 1.0), idx0)
    E_prev = gp_energy_per_particle(C, basis, g, q)

    if Hpin is not None:
        Hpin_use = Hpin.astype(np.complex128, copy=False)
    else:
        Hpin_use = None

    for it in range(1, max_iter + 1):
        H = build_gp_hamiltonian(C, basis, g, q)
        if Hpin_use is not None:
            H = H + Hpin_use
        w, v = eigh(H)  # ascending
        
        keep = min(n_eig_keep, NG)

        # Choose which eigenvector to follow.
        # - "min_energy": choose the candidate (among first keep) with minimal GP energy (ground-state seeking).
        # - "follow_overlap": choose the candidate with maximum overlap to current C (or C_ref if provided),
        #   which allows following metastable branches (SS in coexistence region).
        if select_mode not in ("min_energy", "follow_overlap"):
            raise ValueError(f"Unknown select_mode={select_mode}")

        # Early iterations: lock to external reference (previous-g state) if provided.
        # Later iterations: switch to self-overlap to allow small deformations.
        ref = C if (C_ref is None or it > 25) else C_ref

        bestE = float("inf")
        bestO = -1.0
        best_mu = float(w[0])
        bestC = v[:, 0].astype(np.complex128)

        for n in range(keep):
            Cc = normalize_density(v[:, n].astype(np.complex128), 1.0)
            Cc = phase_align(Cc, idx0)

            if select_mode == "follow_overlap":
                ov = float(abs(np.vdot(ref, Cc)))
                if ov > bestO:
                    bestO = ov
                    best_mu = float(w[n])
                    bestC = Cc
            else:
                En = gp_energy_per_particle(Cc, basis, g, q)
                if En < bestE:
                    bestE = En
                    best_mu = float(w[n])
                    bestC = Cc
        Cn = (1.0 - mix) * C + mix * bestC
        Cn = phase_align(normalize_density(Cn, 1.0), idx0)

        dC = float(np.linalg.norm(Cn - C) / max(np.linalg.norm(C), 1e-14))
        E_new = gp_energy_per_particle(Cn, basis, g, q)
        dE = abs(E_new - E_prev) / max(abs(E_prev), 1e-14)

        C, E_prev = Cn, E_new
        if (dC < tol_C) and (dE < tol_E):
            return GPSolution(C=C, mu=best_mu, energy=E_new, iters=it, converged=True)

    return GPSolution(C=C, mu=float("nan"), energy=E_prev, iters=max_iter, converged=False)


def b1mag(C: NDArray[np.complex128], basis: ReciprocalBasis) -> float:
    idx0 = basis.idx_of_hk.get((0, 0), int(np.argmin(basis.G2)))
    mask = np.ones((C.shape[0],), dtype=bool)
    mask[idx0] = False
    return float(np.sqrt(np.sum(np.abs(C[mask]) ** 2)))


def is_ss_state(C: NDArray[np.complex128], basis: ReciprocalBasis, thr: float = 1e-4) -> bool:
    return b1mag(C, basis) > thr


# ========================== BdG (Appendix II) ==========================

@dataclass
class _BdgCache:
    NG: int
    dG: NDArray[np.float64]          # (NG,NG,2) Gi-Gp
    delta_idx: NDArray[np.int32]     # (NG,NG) didx for Δ=hk_j-hk_i
    shift_idx: NDArray[np.int32]     # (ND,NG) p+Δ index or -1
    sum_idx: NDArray[np.int32]       # (NG,NG,NG) idx(hk_i+hk_j-hk_p) or -1
    uniq_kmag: NDArray[np.float64]   # (ND,) |ΔG|

_BDG_CACHE: Dict[Tuple[str, float, int], _BdgCache] = {}

def _get_bdg_cache(basis: ReciprocalBasis) -> _BdgCache:
    key = (basis.kind, float(basis.lam), int(basis.G.shape[0]))
    c = _BDG_CACHE.get(key, None)
    if c is not None:
        return c

    NG = basis.G.shape[0]
    hk = basis.hk
    ND = basis.uniq_dhk.shape[0]

    dG = basis.G[:, None, :] - basis.G[None, :, :]  # Gi-Gp

    delta_idx = np.zeros((NG, NG), dtype=np.int32)
    for i in range(NG):
        hi, ki = int(hk[i, 0]), int(hk[i, 1])
        for j in range(NG):
            hj, kj = int(hk[j, 0]), int(hk[j, 1])
            dh, dk = (hj - hi, kj - ki)
            delta_idx[i, j] = int(basis.dhk_to_didx[(dh, dk)])

    shift_idx = -np.ones((ND, NG), dtype=np.int32)
    for d in range(ND):
        dh, dk = int(basis.uniq_dhk[d, 0]), int(basis.uniq_dhk[d, 1])
        for p in range(NG):
            hp, kp = int(hk[p, 0]), int(hk[p, 1])
            idx = basis.idx_of_hk.get((hp + dh, kp + dk), None)
            if idx is not None:
                shift_idx[d, p] = int(idx)

    sum_idx = -np.ones((NG, NG, NG), dtype=np.int32)
    for i in range(NG):
        hi, ki = int(hk[i, 0]), int(hk[i, 1])
        for j in range(NG):
            hj, kj = int(hk[j, 0]), int(hk[j, 1])
            for p in range(NG):
                hp, kp = int(hk[p, 0]), int(hk[p, 1])
                idx = basis.idx_of_hk.get((hi + hj - hp, ki + kj - kp), None)
                if idx is not None:
                    sum_idx[i, j, p] = int(idx)

    c = _BdgCache(NG=NG, dG=dG, delta_idx=delta_idx, shift_idx=shift_idx, sum_idx=sum_idx, uniq_kmag=basis.uniq_kmag.copy())
    _BDG_CACHE[key] = c
    return c



def build_bdg_matrix(
    g: float,
    q: float,
    kvec: NDArray[np.float64],
    basis: ReciprocalBasis,
    C: NDArray[np.complex128],
    mu: float,
) -> NDArray[np.complex128]:
    """
    Faster BdG assembly:
      - Vectorized Vk± via broadcasting
      - Vectorized S± via cached Δ maps + matrix products
      - W± computed with NG matmuls (loop over i only)
    """
    cache = _get_bdg_cache(basis)
    NG = cache.NG
    ND = basis.uniq_dhk.shape[0]

    # Vk±(i,p) = V̄(| ±k + (Gi-Gp) |)
    dxp = cache.dG[:, :, 0] + float(kvec[0])
    dyp = cache.dG[:, :, 1] + float(kvec[1])
    kmag_plus = np.hypot(dxp, dyp)
    dxm = cache.dG[:, :, 0] - float(kvec[0])
    dym = cache.dG[:, :, 1] - float(kvec[1])
    kmag_minus = np.hypot(dxm, dym)

    Vk_plus = vbar_softcore_arr(kmag_plus, g)
    Vk_minus = vbar_softcore_arr(kmag_minus, g)

    absC2 = (np.abs(C) ** 2).astype(np.float64)

    # D±
    qkGp = basis.G + np.array([q + float(kvec[0]), float(kvec[1])], dtype=np.float64)[None, :]
    qkGm = basis.G + np.array([q - float(kvec[0]), -float(kvec[1])], dtype=np.float64)[None, :]
    Dp = 0.5 * np.sum(qkGp * qkGp, axis=1) - mu + g + (Vk_plus @ absC2)
    Dm = 0.5 * np.sum(qkGm * qkGm, axis=1) - mu + g + (Vk_minus @ absC2)

    # rho and V̄(Δ)
    rho = compute_rho_deltas(C, basis)                 # (ND,)
    Vk_delta = vbar_softcore_arr(cache.uniq_kmag, g)   # (ND,)
    base = Vk_delta * rho                              # (ND,) complex

    # X[d,p] = conj(C[p+Δ]) * C[p]
    idx = cache.shift_idx                              # (ND,NG)
    idx_clip = np.clip(idx, 0, NG - 1)
    conjC_shift = np.conjugate(C[idx_clip])
    conjC_shift[idx < 0] = 0.0
    X = conjC_shift * C[None, :]                       # (ND,NG) complex

    # dot terms: dotp[i,d] = Σ_p Vk_plus[i,p] X[d,p]
    dotp = Vk_plus @ X.T                               # (NG,ND) complex
    dotm = Vk_minus @ X.T                              # (NG,ND) complex

    didx = cache.delta_idx                             # (NG,NG)

    # S±
    Sp = base[didx] + dotp[np.arange(NG)[:, None], didx]
    Sm = base[didx] + dotm[np.arange(NG)[:, None], didx]
    np.fill_diagonal(Sp, 0.0)
    np.fill_diagonal(Sm, 0.0)

    # W±
    Wp = np.zeros((NG, NG), dtype=np.complex128)
    Wm = np.zeros((NG, NG), dtype=np.complex128)
    for i in range(NG):
        idxij = cache.sum_idx[i]                       # (NG,NG) over (j,p)
        idx_clip2 = np.clip(idxij, 0, NG - 1)
        Csum = C[idx_clip2]
        Csum[idxij < 0] = 0.0
        T = Csum * C[None, :]                          # (j,p)
        Wp[i, :] = T @ Vk_plus[i, :].astype(np.complex128)
        Wm[i, :] = T @ Vk_minus[i, :].astype(np.complex128)

    # Assemble
    A = np.diag(Dp.astype(np.complex128)) + Sp
    B = -Wp
    Cbl = np.conjugate(Wm)
    D = -np.diag(Dm.astype(np.complex128)) - np.conjugate(Sm)

    M = np.block([[A, B],
                  [Cbl, D]])
    return M



def k_list_tri(
    basis: ReciprocalBasis,
    nk: int,
    nk_low: int,
    kmin_factor: float,
    klo_factor: float,
    kmax_factor: float,
    include_polar: bool = False,
    polar_angles: int = 6,
) -> NDArray[np.float64]:
    """
    Hybrid k sampling:
      - log-spaced low-k + linear mid-k along 3 symmetry directions
      - optionally add a few polar angles

    Returned list is sorted by |k| so DI long-wavelength shows up early and
    bdg_metrics can early-exit quickly.
    """
    b1, b2 = _reciprocal_primitive_tri(basis.lam)
    b1 = np.array(b1, dtype=np.float64)
    b2 = np.array(b2, dtype=np.float64)
    bmin = min(float(np.hypot(*b1)), float(np.hypot(*b2)))
    kBZ = 0.5 * bmin

    kmax = float(kmax_factor) * kBZ
    kmin = max(1e-12, float(kmin_factor) * kBZ)
    klo = max(kmin, float(klo_factor) * kBZ)

    u1 = b1 / np.hypot(*b1)
    u2 = b2 / np.hypot(*b2)
    u3 = (b1 + b2); u3 = u3 / np.hypot(*u3)
    dirs = [u1, u2, u3]

    ks: List[np.ndarray] = []

    radii_low = np.geomspace(kmin, klo, nk_low)
    radii = np.linspace(kmin, kmax, nk)

    for u in dirs:
        for r in radii_low:
            ks.append(r * u)
        for r in radii:
            ks.append(r * u)

    if include_polar:
        angles = np.linspace(0.0, np.pi, polar_angles, endpoint=False)
        radii2 = np.linspace(kmin, kmax, max(10, nk // 2))
        for th in angles:
            u = np.array([np.cos(th), np.sin(th)], dtype=np.float64)
            for r in radii2:
                ks.append(r * u)

    K = np.array(ks, dtype=np.float64)

    # prune approximate duplicates
    keep = [0]
    for i in range(1, K.shape[0]):
        if np.min(np.hypot(*(K[i] - K[keep]).T)) > 1e-10:
            keep.append(i)
    K = K[keep]

    # sort by |k| (important for early DI exit)
    km = np.hypot(K[:, 0], K[:, 1])
    return K[np.argsort(km)]



@dataclass
class BdGMetrics:
    max_im: float
    min_re_posnorm: float

def bdg_metrics(
    g: float,
    q: float,
    basis: ReciprocalBasis,
    C: NDArray[np.complex128],
    mu: float,
    k_list: NDArray[np.float64],
    im_abs: float,
    im_rel: float,
    w_zero_cut: float,
    re_tol: float,
    need_li: bool,
) -> BdGMetrics:
    """
    DI: max |Im ε| among modes with |ε| > w_zero_cut and |Re ε| > w_zero_cut
        and compared to max(im_abs, im_rel * max|Re ε|)

    LI: among modes with |Im ε| <= im_abs, positive σ-norm, take min Re ε.
    """
    NG = basis.G.shape[0]

    max_im = 0.0
    min_re = float("inf")

    for kv in k_list:
        M = build_bdg_matrix(g=g, q=q, kvec=kv, basis=basis, C=C, mu=mu)
        if need_li:
            w, vr = eig(M)
        else:
            w = np.linalg.eigvals(M)
            vr = None

        re = np.real(w)
        im = np.abs(np.imag(w))

        # robust DI: ignore near-zero eigenvalues (Goldstones) and extremely small Re
        mask = (np.abs(w) > w_zero_cut) & (np.abs(re) > w_zero_cut)
        re_scale = float(np.max(np.abs(re[mask]))) if np.any(mask) else float(np.max(np.abs(re)))
        im_tol_eff = max(im_abs, im_rel * max(re_scale, 1e-12))

        if np.any(mask):
            mi = float(np.max(im[mask]))
        else:
            mi = float(np.max(im))
        if mi > max_im:
            max_im = mi
        if (not need_li) and (max_im > im_tol_eff):
            # early exit for DI search
            return BdGMetrics(max_im=max_im, min_re_posnorm=float("nan"))

        if need_li and vr is not None:
            # positive-norm, almost-real modes
            for n in range(w.shape[0]):
                if abs(np.imag(w[n])) > im_abs:
                    continue
                if abs(w[n]) < w_zero_cut:
                    continue
                v = vr[:, n]
                A = v[:NG]
                B = v[NG:]
                sig = float(np.sum(np.abs(A)**2) - np.sum(np.abs(B)**2))
                if sig <= 1e-8:
                    continue
                min_re = min(min_re, float(np.real(w[n])))

    if min_re == float("inf"):
        min_re = float("nan")

    return BdGMetrics(max_im=max_im, min_re_posnorm=min_re)


# ========================== Critical-q search on SS branch ==========================

@dataclass
class SSState:
    lam: float
    basis: ReciprocalBasis
    C: NDArray[np.complex128]
    mu: float
    E: float



def solve_ss_at_q(
    g: float,
    q: float,
    lam_hint: float,
    C_hint: Optional[NDArray[np.complex128]],
    NG: int,
    lam_span: float,
    lam_n: int,
    max_iter: int,
    gp_mix: float = 0.35,
    gp_keep: int = 6,
    gp_tol_C: float = 1e-10,
    gp_tol_E: float = 1e-12,
    seed_boost: float = 0.0,
    pin_amp: float = 0.0,
    pin_max_iter: int = 300,
    ss_follow: bool = True,
    ss_thr: float = 1e-6,
    ss_floor: float = 1e-6,
    lam_min: float = 0.4,
    lam_max: float = 4.0,
    lam_mode: str = "local",
) -> Optional[SSState]:
    """
    Find an SS solution at fixed q.

    FAST PATH:
      1) Try exactly lam_hint once (continuation) using C_hint.
      2) Only if that fails, scan a small local lambda grid around lam_hint.
    """
    # --- try lam_hint first ---
    # Sanitize lambda hint and enforce an SS-amplitude floor to avoid accepting
    # numerical-noise 'SS' solutions (which otherwise cause lam to jump and break continuation).
    lam_hint = float(lam_hint)
    if (not np.isfinite(lam_hint)) or (lam_hint <= 0.0):
        lam_hint = float(lam_min)
    lam_hint = float(np.clip(lam_hint, float(lam_min), float(lam_max)))
    lam_mode_l = str(lam_mode).lower().strip()
    ss_thr_eff = float(max(float(ss_thr), float(ss_floor)))
    basis0 = build_reciprocal_basis_tri(float(lam_hint), NG=NG)
    if C_hint is not None and C_hint.shape[0] == NG:
        C0 = C_hint.copy()
    else:
        C0 = make_seed_tri_ss(basis0, amp=0.08)

    # Optionally boost modulation to stay in the SS basin (useful near spinodals).
    if (seed_boost is not None) and (seed_boost > 1e-12) and (C_hint is None):
        C0 = boost_modulation(C0, basis0, factor=float(seed_boost))

    sol0 = solve_gp_selfconsistent(
        g=g, q=q, basis=basis0, C_init=C0,
        max_iter=max_iter, mix=float(gp_mix),
        tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
        n_eig_keep=int(gp_keep),
        select_mode=("follow_overlap" if ss_follow else "min_energy"),
        C_ref=(C_hint if ss_follow else None),
    )
    if sol0.converged and is_ss_state(sol0.C, basis0, thr=ss_thr_eff):
        mu0 = float((np.vdot(sol0.C, build_gp_hamiltonian(sol0.C, basis0, g, q) @ sol0.C) / np.vdot(sol0.C, sol0.C)).real)
        return SSState(lam=float(lam_hint), basis=basis0, C=sol0.C.copy(), mu=mu0, E=sol0.energy)

    # --- rescue: try pinning (tiny external periodic potential), then remove pin ---
    if (not sol0.converged or not is_ss_state(sol0.C, basis0, thr=ss_thr_eff)) and (pin_amp is not None) and (pin_amp != 0.0):
        Hpin0 = build_pinning_matrix(basis0, float(pin_amp))
        solp = solve_gp_selfconsistent(
            g=g, q=q, basis=basis0, C_init=C0,
            max_iter=int(pin_max_iter), mix=float(min(gp_mix, 0.25)),
            tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
            n_eig_keep=int(max(gp_keep, 24)),
            select_mode=("follow_overlap" if ss_follow else "min_energy"),
            C_ref=(C_hint if ss_follow else None),
            Hpin=Hpin0,
        )
        if solp.converged and is_ss_state(solp.C, basis0, thr=ss_thr_eff):
            # Now remove the pin and re-converge in the true model.
            solu = solve_gp_selfconsistent(
                g=g, q=q, basis=basis0, C_init=solp.C,
                max_iter=max_iter, mix=float(gp_mix),
                tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
                n_eig_keep=int(max(gp_keep, 24)),
                select_mode=("follow_overlap" if ss_follow else "min_energy"),
                C_ref=(C_hint if ss_follow else None),
            )
            if solu.converged and is_ss_state(solu.C, basis0, thr=ss_thr_eff):
                mu0 = float((np.vdot(solu.C, build_gp_hamiltonian(solu.C, basis0, g, q) @ solu.C) / np.vdot(solu.C, solu.C)).real)
                return SSState(lam=float(lam_hint), basis=basis0, C=solu.C.copy(), mu=mu0, E=solu.energy)

        # If we're doing strict continuation (lock mode) and we already had a continuation hint,
    # do NOT scan lambdas: scanning tends to hop to unrelated (often SF-like) solutions.
    if (C_hint is not None) and (lam_mode_l == "lock"):
        return None

# --- fallback: scan around lam_hint ---
    lams = lam_hint * (1.0 + np.linspace(-lam_span, lam_span, lam_n))
    lams = np.clip(lams, float(lam_min), float(lam_max))

    best: Optional[SSState] = None
    for lam in lams:
        basis = build_reciprocal_basis_tri(float(lam), NG=NG)
        if C_hint is not None and C_hint.shape[0] == NG:
            C0 = C_hint.copy()
        else:
            C0 = make_seed_tri_ss(basis, amp=0.08)

        if (seed_boost is not None) and (seed_boost > 1e-12) and (C_hint is None):
            C0 = boost_modulation(C0, basis, factor=float(seed_boost))

        sol = solve_gp_selfconsistent(
            g=g, q=q, basis=basis, C_init=C0,
            max_iter=max_iter, mix=float(gp_mix),
            tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
            n_eig_keep=int(gp_keep),
            select_mode=("follow_overlap" if ss_follow else "min_energy"),
            C_ref=(C_hint if ss_follow else None),
        )

        if (not sol.converged) or (not is_ss_state(sol.C, basis, thr=ss_thr_eff)):
            # rescue with pinning, then remove pin
            if (pin_amp is not None) and (pin_amp != 0.0):
                Hpin = build_pinning_matrix(basis, float(pin_amp))
                solp = solve_gp_selfconsistent(
                    g=g, q=q, basis=basis, C_init=C0,
                    max_iter=int(pin_max_iter), mix=float(min(gp_mix, 0.25)),
                    tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
                    n_eig_keep=int(max(gp_keep, 24)),
                    select_mode=("follow_overlap" if ss_follow else "min_energy"),
                    C_ref=(C_hint if ss_follow else None),
                    Hpin=Hpin,
                )
                if solp.converged and is_ss_state(solp.C, basis, thr=ss_thr_eff):
                    sol = solve_gp_selfconsistent(
                        g=g, q=q, basis=basis, C_init=solp.C,
                        max_iter=max_iter, mix=float(gp_mix),
                        tol_C=float(gp_tol_C), tol_E=float(gp_tol_E),
                        n_eig_keep=int(max(gp_keep, 24)),
                        select_mode=("follow_overlap" if ss_follow else "min_energy"),
                        C_ref=(C_hint if ss_follow else None),
                    )
            if (not sol.converged) or (not is_ss_state(sol.C, basis, thr=ss_thr_eff)):
                continue

        mu = float((np.vdot(sol.C, build_gp_hamiltonian(sol.C, basis, g, q) @ sol.C) / np.vdot(sol.C, sol.C)).real)
        cand = SSState(lam=float(lam), basis=basis, C=sol.C.copy(), mu=mu, E=sol.energy)
        if best is None:
            best = cand
        else:
            if ss_follow and (C_hint is None) and (C_hint.shape[0] == NG):
                if abs(np.vdot(C_hint, cand.C)) > abs(np.vdot(C_hint, best.C)):
                    best = cand
            else:
                if cand.E < best.E:
                    best = cand
    return best





def _secant_predict_seed(
    g_prev: float,
    lam_prev: float,
    C_prev: np.ndarray,
    g_prevprev: float,
    lam_prevprev: float,
    C_prevprev: np.ndarray,
    g_target: float,
) -> tuple[float, np.ndarray]:
    """Simple secant predictor for (lam, C) as a function of g.

    This helps stay on narrow metastable basins near spinodals.
    """
    denom = float(g_prev - g_prevprev)
    if abs(denom) < 1e-15:
        return float(lam_prev), C_prev.copy()
    r = float((g_target - g_prev) / denom)
    # keep predictor tame
    r = float(np.clip(r, -2.0, 2.0))
    lam_pred = float(lam_prev + r * (lam_prev - lam_prevprev))
    C_pred = C_prev + r * (C_prev - C_prevprev)
    return lam_pred, C_pred


def solve_ss0_with_g_bridge(
    *,
    g_target: float,
    NG: int,
    lam_hint: float,
    C_hint: Optional[np.ndarray],
    lam_prev: Optional[float],
    C_prev: Optional[np.ndarray],
    lam_prevprev: Optional[float],
    C_prevprev: Optional[np.ndarray],
    g_prev: Optional[float],
    g_prevprev: Optional[float],
    lam_span: float,
    lam_n: int,
    gp_max_iter0: int,
    gp_mix: float,
    gp_keep: int,
    gp_tol_C: float,
    gp_tol_E: float,
    seed_boost: float,
    pin_amp: float,
    pin_max_iter: int,
    ss_follow: bool,
    ss_thr: float,
    ss_floor: float,
    lam_min: float,
    lam_max: float,
    lam_mode: str,
    predictor: bool,
    bridge_halvings: int,
    bridge_min_step: float,
    verbose: bool = False,
) -> Optional[SSState]:
    """Compute SS at q=0 for g_target, using (i) secant prediction and (ii) g-bridging on failure.

    The bridge is a simple adaptive step-halving continuation in g:
      g_prev -> g_prev + step -> ... -> g_target

    If the SS branch exists but the basin is tiny, this often pushes through.
    If even very small steps fail, that's strong evidence you're at/near the lower spinodal.
    """
    # 1) Best initial guess for this g_target
    lam0 = float(lam_hint)
    C0 = (C_hint.copy() if (C_hint is not None) else None)

    if predictor and (lam_prev is not None) and (C_prev is not None) and (lam_prevprev is not None) and (C_prevprev is not None) and (g_prev is not None) and (g_prevprev is not None):
        lam0, C0 = _secant_predict_seed(
            g_prev=float(g_prev), lam_prev=float(lam_prev), C_prev=C_prev,
            g_prevprev=float(g_prevprev), lam_prevprev=float(lam_prevprev), C_prevprev=C_prevprev,
            g_target=float(g_target),
        )

    ss = solve_ss_at_q(
        g=float(g_target), q=0.0,
        lam_hint=float(lam0), C_hint=C0,
        NG=int(NG),
        lam_span=float(lam_span), lam_n=max(3, int(lam_n)),
        max_iter=int(gp_max_iter0),
        gp_mix=float(gp_mix), gp_keep=int(gp_keep),
        gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
        seed_boost=float(seed_boost),
        pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter),
        ss_follow=bool(ss_follow), ss_thr=float(ss_thr), ss_floor=float(ss_floor), lam_min=float(lam_min), lam_max=float(lam_max), lam_mode=str(lam_mode),
    )
    if ss is not None:
        return ss

    # 2) If no previous point, nothing to bridge from.
    if (g_prev is None) or (lam_prev is None) or (C_prev is None):
        return None

    # 3) Bridge with adaptive step-halving
    g_curr = float(g_prev)
    lam_curr = float(lam_prev)
    C_curr = C_prev.copy()

    # total remaining displacement
    rem = float(g_target - g_curr)
    # Protect against accidental infinite loops
    for _outer in range(5000):
        if abs(rem) < 1e-15:
            return solve_ss_at_q(
                g=float(g_target), q=0.0,
                lam_hint=float(lam_curr), C_hint=C_curr,
                NG=int(NG),
                lam_span=float(lam_span), lam_n=max(3, int(lam_n)),
                max_iter=int(gp_max_iter0),
                gp_mix=float(gp_mix), gp_keep=int(gp_keep),
                gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
                seed_boost=float(seed_boost),
                pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter),
                ss_follow=bool(ss_follow), ss_thr=float(ss_thr), ss_floor=float(ss_floor), lam_min=float(lam_min), lam_max=float(lam_max), lam_mode=str(lam_mode),
            )

        step = rem
        ok = False
        for h in range(int(bridge_halvings) + 1):
            if abs(step) < float(bridge_min_step):
                break
            g_try = float(g_curr + step)
            ss_try = solve_ss_at_q(
                g=float(g_try), q=0.0,
                lam_hint=float(lam_curr), C_hint=C_curr,
                NG=int(NG),
                lam_span=float(lam_span), lam_n=max(3, int(lam_n)),
                max_iter=int(gp_max_iter0),
                gp_mix=float(gp_mix), gp_keep=int(gp_keep),
                gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
                seed_boost=float(seed_boost),
                pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter),
                ss_follow=bool(ss_follow), ss_thr=float(ss_thr), ss_floor=float(ss_floor), lam_min=float(lam_min), lam_max=float(lam_max), lam_mode=str(lam_mode),
            )
            if ss_try is not None:
                g_curr = g_try
                lam_curr = float(ss_try.lam)
                C_curr = ss_try.C.copy()
                ok = True
                if verbose:
                    print(f"[bridge] g={g_curr:.6g} ok (step={step:.3g}, halvings={h})", flush=True)
                break
            step *= 0.5

        if not ok:
            if verbose:
                print(f"[bridge] failed to reach g={g_target:.6g}; min_step={bridge_min_step}", flush=True)
            return None

        rem = float(g_target - g_curr)
        if abs(rem) < 5e-13:
            # reached target within float tol
            return solve_ss_at_q(
                g=float(g_target), q=0.0,
                lam_hint=float(lam_curr), C_hint=C_curr,
                NG=int(NG),
                lam_span=float(lam_span), lam_n=max(3, int(lam_n)),
                max_iter=int(gp_max_iter0),
                gp_mix=float(gp_mix), gp_keep=int(gp_keep),
                gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
                seed_boost=float(seed_boost),
                pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter),
                ss_follow=bool(ss_follow), ss_thr=float(ss_thr), ss_floor=float(ss_floor), lam_min=float(lam_min), lam_max=float(lam_max), lam_mode=str(lam_mode),
            )

    return None

def find_qc_for_ss(
    g: float,
    qmax: float,
    dq: float,
    NG: int,
    lam0: float,
    lam_span: float,
    lam_n: int,
    k_n: int,
    k_low_n: int,
    kmin_factor: float,
    klo_factor: float,
    kmax_factor: float,
    im_abs: float,
    im_rel: float,
    w_zero_cut: float,
    re_tol: float,
    refine: int,
    skip_LI: bool = False,
    worker_progress: bool = False,
    q_print_every: int = 0,
    ss_follow: bool = True,
    C0_hint: Optional[NDArray[np.complex128]] = None,
    ss_thr: float = 1e-6,
    ss_floor: float = 1e-6,
    lam_min: float = 0.4,
    lam_max: float = 4.0,
    lam_mode: str = "local",
    include_polar: bool = False,
    gp_max_iter0: int = 520,
    gp_max_iter: int = 320,
    gp_mix: float = 0.25,
    gp_keep: int = 24,
    gp_tol_C: float = 1e-10,
    gp_tol_E: float = 1e-12,
    seed_boost: float = 0.0,
    pin_amp: float = 0.0,
    pin_max_iter: int = 300,
    ss0_override: Optional[SSState] = None,
) -> Tuple[float, float, float, Optional[NDArray[np.complex128]]]:
    """
    Returns (q_LI, q_DI, lam_q0).

    - Always computes DI (fast).
    - LI can be skipped (skip_LI=True) for faster debug runs.
    """
    pid = _os.getpid()
    if ss0_override is not None:
        ss0 = ss0_override
    else:
        ss0 = solve_ss_at_q(
            g=g, q=0.0, lam_hint=lam0, C_hint=C0_hint, NG=NG,
            lam_span=max(0.25, lam_span), lam_n=max(7, lam_n), max_iter=int(gp_max_iter0),
            gp_mix=float(gp_mix), gp_keep=int(gp_keep), gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
            seed_boost=float(seed_boost), pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter),
            ss_follow=ss_follow, ss_thr=ss_thr
        )
    if ss0 is None:
        if worker_progress:
            print(f"[worker {pid}] g={g:.3f} no SS at q=0 (metastable search failed)", flush=True)
        return (float("nan"), float("nan"), float("nan"), None)

    lam_q0 = ss0.lam
    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} SS@q=0 found  lam={lam_q0:.6g}  E={ss0.E:.6g}  b1mag={b1mag(ss0.C, ss0.basis):.3e}", flush=True)

    klist = k_list_tri(ss0.basis, nk=k_n, nk_low=k_low_n,
                       kmin_factor=kmin_factor, klo_factor=klo_factor, kmax_factor=kmax_factor,
                       include_polar=include_polar)

    lam_hint = ss0.lam
    C_hint = ss0.C.copy()
    qs = np.arange(0.0, qmax + 0.5 * dq, dq)

    def eval_di(q: float):
        nonlocal lam_hint, C_hint
        # q=0: use the already-converged SS0 solution directly (avoid unnecessary re-solve)
        if abs(q) < 1e-15:
            ss = ss0
            lam_hint = ss.lam
            C_hint = ss.C.copy()
            met = bdg_metrics(g=g, q=0.0, basis=ss.basis, C=ss.C, mu=ss.mu, k_list=klist,
                              im_abs=im_abs, im_rel=im_rel, w_zero_cut=w_zero_cut,
                              re_tol=re_tol, need_li=False)
            di = met.max_im > max(im_abs, im_rel * 1.0)
            return ss, met, di
        ss = solve_ss_at_q(g=g, q=q, lam_hint=lam_hint, C_hint=C_hint, NG=NG, ss_follow=ss_follow, ss_thr=ss_thr, ss_floor=ss_floor, lam_min=lam_min, lam_max=lam_max, lam_mode=lam_mode,
                           lam_span=lam_span, lam_n=lam_n, max_iter=int(gp_max_iter),
                           gp_mix=float(gp_mix), gp_keep=int(gp_keep), gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
                           seed_boost=float(seed_boost), pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter))
        if ss is None:
            return None, None, False
        lam_hint = ss.lam
        C_hint = ss.C.copy()
        met = bdg_metrics(g=g, q=q, basis=ss.basis, C=ss.C, mu=ss.mu, k_list=klist,
                          im_abs=im_abs, im_rel=im_rel, w_zero_cut=w_zero_cut,
                          re_tol=re_tol, need_li=False)
        di = met.max_im > max(im_abs, im_rel * 1.0)
        return ss, met, di

    def eval_li(q: float):
        nonlocal lam_hint, C_hint
        # q=0: use the already-converged SS0 solution directly (avoid unnecessary re-solve)
        if abs(q) < 1e-15:
            ss = ss0
            lam_hint = ss.lam
            C_hint = ss.C.copy()
            met = bdg_metrics(g=g, q=0.0, basis=ss.basis, C=ss.C, mu=ss.mu, k_list=klist,
                              im_abs=im_abs, im_rel=im_rel, w_zero_cut=w_zero_cut,
                              re_tol=re_tol, need_li=True)
            li = (np.isfinite(met.min_re_posnorm) and (met.min_re_posnorm < -re_tol))
            return ss, met, li
        ss = solve_ss_at_q(g=g, q=q, lam_hint=lam_hint, C_hint=C_hint, NG=NG, ss_follow=ss_follow, ss_thr=ss_thr, ss_floor=ss_floor, lam_min=lam_min, lam_max=lam_max, lam_mode=lam_mode,
                           lam_span=lam_span, lam_n=lam_n, max_iter=int(gp_max_iter),
                           gp_mix=float(gp_mix), gp_keep=int(gp_keep), gp_tol_C=float(gp_tol_C), gp_tol_E=float(gp_tol_E),
                           seed_boost=float(seed_boost), pin_amp=float(pin_amp), pin_max_iter=int(pin_max_iter))
        if ss is None:
            return None, None, False
        lam_hint = ss.lam
        C_hint = ss.C.copy()
        met = bdg_metrics(g=g, q=q, basis=ss.basis, C=ss.C, mu=ss.mu, k_list=klist,
                          im_abs=im_abs, im_rel=im_rel, w_zero_cut=w_zero_cut,
                          re_tol=re_tol, need_li=True)
        li = (np.isfinite(met.min_re_posnorm) and (met.min_re_posnorm < -re_tol))
        return ss, met, li

    # DI bracket
    q_di = float("nan")
    left = 0.0
    right = None

    ss, met, di0 = eval_di(0.0)
    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} DI@q=0 max_im={met.max_im if met else float('nan'):.2e}", flush=True)
    if di0:
        q_di = 0.0

    for iq, q in enumerate(qs[1:], start=1):
        ss, met, di = eval_di(float(q))
        if worker_progress and q_print_every and (iq % q_print_every == 0):
            print(f"[worker {pid}] g={g:.3f} DI scan q={q:.3f} max_im={met.max_im if met else float('nan'):.2e}", flush=True)
        if np.isnan(q_di) and di:
            right = float(q)
            break
        left = float(q)

    if (right is not None) and np.isnan(q_di):
        a, b = left, right
        lam_hint = ss0.lam
        C_hint = ss0.C.copy()
        for _ in range(refine):
            mid = 0.5 * (a + b)
            ss, met, di = eval_di(mid)
            if ss is None or met is None:
                b = mid
                continue
            if di:
                b = mid
            else:
                a = mid
        q_di = b

    # LI (optional)
    if skip_LI:
        q_li = float("nan")
    else:
        q_li = float("nan")
        left = 0.0
        right = None
        lam_hint = ss0.lam
        C_hint = ss0.C.copy()

        ss, met, li0 = eval_li(0.0)
        if li0:
            q_li = 0.0

        for q in qs[1:]:
            ss, met, li = eval_li(float(q))
            if np.isnan(q_li) and li:
                right = float(q)
                break
            left = float(q)

        if (right is not None) and np.isnan(q_li):
            a, b = left, right
            lam_hint = ss0.lam
            C_hint = ss0.C.copy()
            for _ in range(max(6, refine - 2)):
                mid = 0.5 * (a + b)
                ss, met, li = eval_li(mid)
                if ss is None or met is None:
                    b = mid
                    continue
                if li:
                    b = mid
                else:
                    a = mid
            q_li = b

    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} DONE q_DI={q_di} q_LI={q_li}", flush=True)
    return (q_li, q_di, lam_q0, ss0.C.copy())


def find_qc_for_frozen_bdg(
    g: float,
    qmax: float,
    dq: float,
    ss0: SSState,
    k_n: int,
    k_low_n: int,
    kmin_factor: float,
    klo_factor: float,
    kmax_factor: float,
    im_abs: float,
    im_rel: float,
    w_zero_cut: float,
    re_tol: float,
    refine: int,
    skip_LI: bool = False,
    worker_progress: bool = False,
    q_print_every: int = 0,
    include_polar: bool = False,
) -> Tuple[float, float]:
    """
    Like find_qc_for_ss, but NEVER solves GP.

    It evaluates BdG diagnostics on a *frozen* background state (lambda, basis, C fixed)
    and finds the first q where DI/LI appears. Useful past the lower spinodal / numerical
    failure of the metastable SS solve.

    Returns (q_LI, q_DI). If LI is skipped, q_LI=nan.
    """
    pid = _os.getpid()
    basis = ss0.basis
    C = ss0.C

    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} SS@q=0 frozen  lam={ss0.lam:.6g}  E={ss0.E:.6g}  b1mag={b1mag(C, basis):.3e}", flush=True)

    klist = k_list_tri(basis, nk=int(k_n), nk_low=int(k_low_n),
                       kmin_factor=float(kmin_factor), klo_factor=float(klo_factor), kmax_factor=float(kmax_factor),
                       include_polar=bool(include_polar))

    qs = np.arange(0.0, float(qmax) + 0.5 * float(dq), float(dq))

    denom = np.vdot(C, C)

    def mu_at(q: float) -> float:
        H = build_gp_hamiltonian(C, basis, float(g), float(q))
        return float((np.vdot(C, H @ C) / denom).real)

    def eval_di(q: float):
        mu_use = mu_at(q)
        met = bdg_metrics(
            g=float(g), q=float(q), basis=basis, C=C, mu=float(mu_use), k_list=klist,
            im_abs=float(im_abs), im_rel=float(im_rel), w_zero_cut=float(w_zero_cut),
            re_tol=float(re_tol), need_li=False
        )
        di = met.max_im > max(float(im_abs), float(im_rel))
        return met, di

    def eval_li(q: float):
        mu_use = mu_at(q)
        met = bdg_metrics(
            g=float(g), q=float(q), basis=basis, C=C, mu=float(mu_use), k_list=klist,
            im_abs=float(im_abs), im_rel=float(im_rel), w_zero_cut=float(w_zero_cut),
            re_tol=float(re_tol), need_li=True
        )
        li = (np.isfinite(met.min_re_posnorm) and (met.min_re_posnorm < -float(re_tol)))
        return met, li

    # DI bracket
    q_di = float("nan")
    left = 0.0
    right = None

    met0, di0 = eval_di(0.0)
    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} DI@q=0 max_im={met0.max_im:.2e}", flush=True)
    if di0:
        q_di = 0.0

    for iq, q in enumerate(qs[1:], start=1):
        met, di = eval_di(float(q))
        if worker_progress and q_print_every and (iq % int(q_print_every) == 0):
            print(f"[worker {pid}] g={g:.3f} DI scan q={q:.3f} max_im={met.max_im:.2e}", flush=True)
        if np.isnan(q_di) and di:
            right = float(q)
            break
        left = float(q)

    if (right is not None) and np.isnan(q_di):
        a, b = left, right
        for _ in range(int(refine)):
            mid = 0.5 * (a + b)
            met, di = eval_di(mid)
            if di:
                b = mid
            else:
                a = mid
        q_di = b

    # LI (optional)
    if bool(skip_LI):
        q_li = float("nan")
    else:
        q_li = float("nan")
        left = 0.0
        right = None

        met0, li0 = eval_li(0.0)
        if li0:
            q_li = 0.0

        for q in qs[1:]:
            met, li = eval_li(float(q))
            if np.isnan(q_li) and li:
                right = float(q)
                break
            left = float(q)

        if (right is not None) and np.isnan(q_li):
            a, b = left, right
            for _ in range(max(6, int(refine) - 2)):
                mid = 0.5 * (a + b)
                met, li = eval_li(mid)
                if li:
                    b = mid
                else:
                    a = mid
            q_li = b

    if worker_progress:
        print(f"[worker {pid}] g={g:.3f} DONE (FROZEN) q_DI={q_di} q_LI={q_li}", flush=True)

    return (float(q_li), float(q_di))


def _get_q_relax_list(cfg: Dict) -> List[float]:
    q_list = cfg.get("q_relax_list")
    if q_list:
        out = [float(q) for q in q_list if np.isfinite(q) and float(q) > 0.0]
        return out
    dq = float(cfg.get("dq", 0.0))
    qmax = float(cfg.get("qmax", 0.0))
    if dq <= 0.0 or qmax <= 0.0:
        return []
    qs = np.arange(dq, qmax + 0.5 * dq, dq)
    return [float(q) for q in qs if q > 0.0]


def _relax_ss_at_q_worker(args: Tuple[float, Dict]) -> Optional[Tuple[float, float, float]]:
    q, cfg = args
    ss = solve_ss_at_q(
        g=float(cfg["g"]), q=float(q),
        lam_hint=float(cfg["lam_hint"]), C_hint=None, NG=int(cfg["NG"]),
        lam_span=float(cfg["lam_span"]), lam_n=int(cfg["lam_n"]),
        max_iter=int(cfg.get("gp_max_iter", 320)),
        gp_mix=float(cfg.get("gp_mix", 0.25)), gp_keep=int(cfg.get("gp_keep", 24)),
        gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)), gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
        seed_boost=float(cfg.get("seed_boost", 0.0)),
        pin_amp=float(cfg.get("pin_amp", 0.0)), pin_max_iter=int(cfg.get("pin_max_iter", 300)),
        ss_follow=False, ss_thr=float(cfg.get("ss_thr", 1e-10)), ss_floor=float(cfg.get("ss_floor", 1e-6)),
        lam_min=float(cfg.get("lam_min", 0.4)), lam_max=float(cfg.get("lam_max", 4.0)), lam_mode=str(cfg.get("lam_mode", "local")),
    )
    if ss is None:
        return None
    return (float(q), float(ss.lam), float(ss.E))


def relax_ss_over_q_values(
    *,
    g: float,
    q_list: Sequence[float],
    lam_hint: float,
    cfg: Dict,
) -> Tuple[float, float, float, str]:
    qs = [float(q) for q in q_list if np.isfinite(q) and float(q) > 0.0]
    if not qs:
        return (float("nan"), float("nan"), float("nan"), "GS_EMPTY")

    worker_cfg = dict(
        g=float(g),
        lam_hint=float(lam_hint),
        NG=int(cfg["NG"]),
        lam_span=float(cfg["lam_span"]),
        lam_n=int(cfg["lam_n"]),
        gp_max_iter=int(cfg.get("gp_max_iter", 320)),
        gp_mix=float(cfg.get("gp_mix", 0.25)),
        gp_keep=int(cfg.get("gp_keep", 24)),
        gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)),
        gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
        seed_boost=float(cfg.get("seed_boost", 0.0)),
        pin_amp=float(cfg.get("pin_amp", 0.0)),
        pin_max_iter=int(cfg.get("pin_max_iter", 300)),
        ss_thr=float(cfg.get("ss_thr", 1e-10)),
        ss_floor=float(cfg.get("ss_floor", 1e-6)),
        lam_min=float(cfg.get("lam_min", 0.4)),
        lam_max=float(cfg.get("lam_max", 4.0)),
        lam_mode=str(cfg.get("lam_mode", "local")),
    )

    q_relax_workers = int(cfg.get("q_relax_workers", 0) or 0)
    if q_relax_workers > 1:
        with ProcessPoolExecutor(max_workers=q_relax_workers) as ex:
            results = list(ex.map(_relax_ss_at_q_worker, [(q, worker_cfg) for q in qs]))
    else:
        results = [_relax_ss_at_q_worker((q, worker_cfg)) for q in qs]

    results = [r for r in results if r is not None]
    if not results:
        return (float("nan"), float("nan"), float("nan"), "GS_FAIL")

    q_best, lam_best, E_best = min(results, key=lambda t: t[2])
    return (float(q_best), float(lam_best), float(E_best), "GS_Q")


def ground_state_ss_scan(
    *,
    g: float,
    lam_hint: float,
    cfg: Dict,
) -> Tuple[float, float, float, str]:
    if not cfg.get("ground_scan", False):
        return (float("nan"), float("nan"), float("nan"), "GS_SKIP")

    ss0 = solve_ss_at_q(
        g=float(g), q=0.0,
        lam_hint=float(lam_hint), C_hint=None, NG=int(cfg["NG"]),
        lam_span=float(cfg["lam_span"]), lam_n=int(cfg["lam_n"]),
        max_iter=int(cfg.get("gp_max_iter0", 520)),
        gp_mix=float(cfg.get("gp_mix", 0.25)), gp_keep=int(cfg.get("gp_keep", 24)),
        gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)), gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
        seed_boost=float(cfg.get("seed_boost", 0.0)),
        pin_amp=float(cfg.get("pin_amp", 0.0)), pin_max_iter=int(cfg.get("pin_max_iter", 300)),
        ss_follow=False, ss_thr=float(cfg.get("ss_thr", 1e-10)), ss_floor=float(cfg.get("ss_floor", 1e-6)),
        lam_min=float(cfg.get("lam_min", 0.4)), lam_max=float(cfg.get("lam_max", 4.0)), lam_mode=str(cfg.get("lam_mode", "local")),
    )
    if ss0 is not None:
        return (0.0, float(ss0.lam), float(ss0.E), "GS_Q0")

    q_list = _get_q_relax_list(cfg)
    return relax_ss_over_q_values(g=float(g), q_list=q_list, lam_hint=float(lam_hint), cfg=cfg)


def sf_landau_qc(g: float, kmax: float = 30.0, nk: int = 8000) -> float:
    if g <= 0:
        return 0.0
    ks = np.linspace(1e-6, kmax, nk)
    eps0 = 0.5 * ks * ks
    V = vbar_softcore_arr(ks, g)
    inside = eps0 * (eps0 + 2.0 * V)
    inside = np.maximum(inside, 0.0)
    E = np.sqrt(inside)
    return float(np.min(E / ks))


# ========================== Multiprocessing driver ==========================

def _chunkify(xs: NDArray[np.float64], chunk: int) -> List[List[float]]:
    out: List[List[float]] = []
    i = 0
    while i < len(xs):
        out.append([float(v) for v in xs[i:i+chunk]])
        i += chunk
    return out


def _worker_chunk(g_chunk: List[float], cfg: Dict) -> List[Tuple[float, float, float, float, float, str, float, float, float, str]]:
    """
    Returns rows: (g, q_sf, q_ss_li, q_ss_di, lam_ss0, ss_status, q_gs, lam_gs, E_gs, gs_status)
    Continuation in g via (lam0, C0) update within chunk to follow metastable SS.
    """
    rows = []
    lam0 = float(cfg["lam0"])
    C0 = None  # SS coefficients at q=0 used to follow metastable SS in g
    for g in g_chunk:
        q_sf = sf_landau_qc(g)
        q_li, q_di, lam_ss0, C_ss0 = find_qc_for_ss(
            g=g, qmax=cfg["qmax"], dq=cfg["dq"], NG=cfg["NG"],
            lam0=lam0, lam_span=cfg["lam_span"], lam_n=cfg["lam_n"],
            k_n=cfg["nk"], k_low_n=cfg["nk_low"],
            kmin_factor=cfg["kmin_factor"], klo_factor=cfg["klo_factor"], kmax_factor=cfg["kmax_factor"],
            im_abs=cfg["im_abs"], im_rel=cfg["im_rel"], w_zero_cut=cfg["w_zero_cut"],
            re_tol=cfg["re_tol"], refine=cfg["refine"],
            C0_hint=(C0 if cfg.get("g_continuation", True) else None), ss_thr=float(cfg.get("ss_thr", 1e-6)), ss_floor=float(cfg.get("ss_floor", 1e-6)), lam_min=float(cfg.get("lam_min", 0.4)), lam_max=float(cfg.get("lam_max", 4.0)), lam_mode=str(cfg.get("lam_mode", "local")),
            skip_LI=cfg["skip_LI"], worker_progress=cfg["worker_progress"], q_print_every=cfg["q_print_every"], ss_follow=cfg.get("ss_follow", True), include_polar=cfg.get("k_polar", False),
            gp_max_iter0=int(cfg.get("gp_max_iter0", 520)), gp_max_iter=int(cfg.get("gp_max_iter", 320)),
            gp_mix=float(cfg.get("gp_mix", 0.25)), gp_keep=int(cfg.get("gp_keep", 24)),
            gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)), gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
            seed_boost=float(cfg.get("seed_boost", 0.0)),
            pin_amp=float(cfg.get("pin_amp", 0.0)), pin_max_iter=int(cfg.get("pin_max_iter", 300)),
        )
        if np.isfinite(lam_ss0):
            lam0 = lam_ss0
            if (C_ss0 is not None) and cfg.get("g_continuation", True):
                C0 = C_ss0.copy()
        ss_status = 'SS' if np.isfinite(lam_ss0) else 'FAIL'
        lam_hint_gs = float(lam_ss0) if np.isfinite(lam_ss0) else float(cfg["lam0"])
        q_gs, lam_gs, E_gs, gs_status = ground_state_ss_scan(
            g=float(g),
            lam_hint=float(lam_hint_gs),
            cfg=cfg,
        )
        rows.append((float(g), float(q_sf), float(q_li), float(q_di), float(lam_ss0), ss_status, float(q_gs), float(lam_gs), float(E_gs), str(gs_status)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g_min", type=float, default=20.0)
    ap.add_argument("--g_max", type=float, default=60.0)
    ap.add_argument("--ng", type=int, default=41)

    # Optional explicit g grid (inclusive) with step dg; overrides (g_min,g_max,ng) if provided
    ap.add_argument("--g_start", type=float, default=None, help="Start g (e.g. 41.0). If set, uses an explicit arange grid with --g_stop and --dg.")
    ap.add_argument("--g_stop", type=float, default=None, help="Stop g (e.g. 36.5). Can be < g_start for downward continuation.")
    ap.add_argument("--dg", type=float, default=None, help="Step in g (e.g. 0.1). Sign is inferred from g_start->g_stop; provide a positive number.")


    ap.add_argument("--qmax", type=float, default=2.0)
    ap.add_argument("--dq", type=float, default=0.12)
    ap.add_argument("--refine", type=int, default=10)

    ap.add_argument("--NG", type=int, default=61)
    ap.add_argument("--lam0", type=float, default=1.5)
    ap.add_argument("--lam_span", type=float, default=0.10)
    ap.add_argument("--lam_n", type=int, default=5)
    ap.add_argument("--no_ss_follow", action="store_true", help="Disable overlap-following (ground-state seeking only).")
    ap.add_argument("--ss_thr", type=float, default=1e-10, help="Minimum b1mag to accept an SS solution (lower keeps weaker/metastable SS longer).")
    ap.add_argument("--ss_floor", type=float, default=1e-6, help="Absolute floor on SS b1mag: reject numerical-noise SS solutions even if --ss_thr is smaller.")
    ap.add_argument("--lam_min", type=float, default=0.4, help="Minimum allowed SS lattice parameter lambda (avoids division-by-zero / pathological small-lam hops).")
    ap.add_argument("--lam_max", type=float, default=4.0, help="Maximum allowed SS lattice parameter lambda.")
    ap.add_argument("--lam_mode", type=str, default="local", choices=["lock","local","scan"], help="Lambda handling during continuation: lock=never scan, local=small scan, scan=full scan (may hop branches).")

    ap.add_argument("--no_g_continuation", action="store_true", help="Disable continuation in g (do not seed each g from previous SS@q=0).")

    # g-continuation aids for metastable tracking
    ap.add_argument("--no_g_predictor", action="store_true", help="Disable secant predictor for (lam,C) in g.")
    ap.add_argument("--g_bridge_halvings", type=int, default=12, help="When SS@q=0 fails, halve the g-step up to this many times to bridge narrow basins.")
    ap.add_argument("--g_bridge_min_step", type=float, default=5e-4, help="Minimum |dg| allowed during g-bridging. If reached and still failing, treat as spinodal/numerical limit.")
    ap.add_argument("--bridge_verbose", action="store_true", help="Print intermediate bridge steps while solving SS@q=0.")
    ap.add_argument("--bdg_on_fail", action="store_true",
                    help="If SS@q=0 cannot be solved at some g, continue the g-sweep and run BdG diagnostics on a frozen SS background from the last successful SS (no further GP solves in frozen mode).")
    ap.add_argument("--no_freeze_after_fail", action="store_true",
                    help="With --bdg_on_fail: do NOT remain frozen after the first failure (will keep trying GP solves at later g; slower). Default: stay frozen for the rest of the sweep.")

    # GP / metastable tracking controls
    ap.add_argument("--gp_max_iter0", type=int, default=520, help="Max SCF iterations for SS at q=0 (continuation anchor).")
    ap.add_argument("--gp_max_iter", type=int, default=320, help="Max SCF iterations for SS at q>0.")
    ap.add_argument("--gp_mix", type=float, default=0.25, help="SCF mixing (smaller is more stable near spinodals).")
    ap.add_argument("--gp_keep", type=int, default=24, help="How many lowest eigenvectors to consider when overlap-following (larger helps track excited/metastable states).")
    ap.add_argument("--gp_tol_C", type=float, default=1e-10)
    ap.add_argument("--gp_tol_E", type=float, default=1e-12)
    ap.add_argument("--seed_boost", type=float, default=0.0, help="If >0, multiply nonzero Fourier modes of the seed by this factor (>1 helps stay in the SS basin).")
    ap.add_argument("--pin_amp", type=float, default=0.0, help="Tiny external periodic pinning amplitude (numerical aid; 0 disables).")
    ap.add_argument("--pin_max_iter", type=int, default=300, help="Max iterations for the pinned pre-solve.")

    ap.add_argument("--nk", type=int, default=45)
    ap.add_argument("--nk_low", type=int, default=18)
    ap.add_argument("--kmin_factor", type=float, default=1e-4)   # avoid ultra-tiny k
    ap.add_argument("--klo_factor", type=float, default=1e-2)
    ap.add_argument("--kmax_factor", type=float, default=0.5)
    ap.add_argument("--k_polar", action="store_true", help="Include additional polar k angles (slower but safer).")

    # Robust DI tolerances
    ap.add_argument("--im_abs", type=float, default=5e-5)
    ap.add_argument("--im_rel", type=float, default=1e-6)
    ap.add_argument("--w_zero_cut", type=float, default=1e-6)

    ap.add_argument("--re_tol", type=float, default=1e-8)

    ap.add_argument("--out", type=str, default="kk_fig23_like")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--skip_LI", action="store_true", help="Skip LI line (compute DI only; much faster).")
    ap.add_argument("--worker_progress", action="store_true", help="Print per-g SS progress from workers (flush).")
    ap.add_argument("--q_print_every", type=int, default=0, help="If >0, workers print DI scan progress every N q points.")

    ap.add_argument("--no_ground_scan", action="store_true",
                    help="Disable ground-state SS check and finite-q relaxation fallback.")
    ap.add_argument("--q_relax_list", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
                    help="Comma-separated finite q values for GS relaxation scan (default: dq grid up to qmax).")
    ap.add_argument("--q_relax_workers", type=int, default=0,
                    help="Workers for finite-q GS relaxation scan (0=serial).")

    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=4)

    args = ap.parse_args()

    def _arange_inclusive(g0: float, g1: float, dg: float) -> NDArray[np.float64]:
        if dg == 0.0:
            raise ValueError("dg must be nonzero")
        step = abs(float(dg))
        if g1 < g0:
            step = -step
        # Use a while-loop to avoid float accumulation surprises in np.arange
        out = [float(g0)]
        g = float(g0)
        # Safety cap: at most ~1e6 points
        for _ in range(1_000_000):
            nxt = g + step
            if (step > 0 and nxt > g1 + 1e-12) or (step < 0 and nxt < g1 - 1e-12):
                break
            out.append(float(nxt))
            g = nxt
        if abs(out[-1] - g1) > 1e-9:
            out.append(float(g1))
        return np.array(out, dtype=np.float64)

    def _parse_q_list(text: Optional[str]) -> Optional[List[float]]:
        if text is None:
            return None
        parts = [p.strip() for p in str(text).split(",")]
        out: List[float] = []
        for p in parts:
            if not p:
                continue
            try:
                val = float(p)
            except ValueError:
                continue
            if np.isfinite(val) and val > 0.0:
                out.append(float(val))
        return out or None

    if (args.g_start is not None) or (args.g_stop is not None) or (args.dg is not None):
        if args.dg is None:
            raise ValueError("When using --g_start/--g_stop you must also provide --dg")
        g0 = float(args.g_start if args.g_start is not None else args.g_min)
        g1 = float(args.g_stop if args.g_stop is not None else args.g_max)
        g_list = _arange_inclusive(g0, g1, float(args.dg))
    else:
        g_list = np.linspace(args.g_min, args.g_max, args.ng)

    q_relax_list = _parse_q_list(args.q_relax_list)

    cfg = dict(
        qmax=float(args.qmax), dq=float(args.dq), refine=int(args.refine),
        skip_LI=bool(args.skip_LI), worker_progress=bool(args.worker_progress), q_print_every=int(args.q_print_every),
        NG=int(args.NG), lam0=float(args.lam0), lam_span=float(args.lam_span), lam_n=int(args.lam_n),
        nk=int(args.nk), nk_low=int(args.nk_low),
        kmin_factor=float(args.kmin_factor), klo_factor=float(args.klo_factor), kmax_factor=float(args.kmax_factor), k_polar=bool(args.k_polar),
        im_abs=float(args.im_abs), im_rel=float(args.im_rel), w_zero_cut=float(args.w_zero_cut),
        ss_follow=(not bool(args.no_ss_follow)),
        re_tol=float(args.re_tol),
        ss_thr=float(args.ss_thr),
        ss_floor=float(args.ss_floor),
        lam_min=float(args.lam_min), lam_max=float(args.lam_max), lam_mode=str(args.lam_mode),
        g_continuation=(not bool(args.no_g_continuation)),
        g_predictor=(not bool(args.no_g_predictor)),
        g_bridge_halvings=int(args.g_bridge_halvings),
        g_bridge_min_step=float(args.g_bridge_min_step),
        bdg_on_fail=bool(args.bdg_on_fail),
        freeze_after_fail=(not bool(args.no_freeze_after_fail)),
        gp_max_iter0=int(args.gp_max_iter0),
        gp_max_iter=int(args.gp_max_iter),
        gp_mix=float(args.gp_mix),
        gp_keep=int(args.gp_keep),
        gp_tol_C=float(args.gp_tol_C),
        gp_tol_E=float(args.gp_tol_E),
        seed_boost=float(args.seed_boost),
        pin_amp=float(args.pin_amp),
        pin_max_iter=int(args.pin_max_iter),
        ground_scan=(not bool(args.no_ground_scan)),
        q_relax_list=q_relax_list,
        q_relax_workers=int(args.q_relax_workers),
    )

    workers = args.workers if args.workers and args.workers > 0 else (_os.cpu_count() or 1)
    # To track the metastable SS branch in g you need strict serial continuation.
    if cfg.get("g_continuation", True) and workers != 1:
        print("[warn] --g_continuation enabled: forcing --workers=1 to preserve continuation in g.", flush=True)
        workers = 1
    q_relax_workers = int(cfg.get("q_relax_workers", 0) or 0)
    if workers != 1 and q_relax_workers > 1:
        if args.verbose:
            print("[warn] --q_relax_workers disabled with multiprocessing over g; set --workers=1 to enable q-relax MP.", flush=True)
        q_relax_workers = 0
    cfg["q_relax_workers"] = q_relax_workers
    chunk_size = max(1, int(args.chunk_size))

    chunks = _chunkify(g_list, chunk_size)
    rows: List[Tuple[float, float, float, float, float, str, float, float, float, str]] = []
    frozen_active = False  # once True, we stop GP solves and run BdG on a frozen SS background
    ss_frozen: Optional[SSState] = None

    if workers == 1:
        if args.verbose:
            print(f"[run] serial  ng={len(g_list)}")
        lam0 = cfg["lam0"]
        C0 = None  # SS coefficients at q=0 carried down in g
        # Keep two previous q=0 seeds for secant prediction
        g_prev = None
        lam_prev = None
        C_prev = None
        g_prevprev = None
        lam_prevprev = None
        C_prevprev = None
        for i, g in enumerate(g_list):
            if args.verbose:
                print(f"\n=== g={float(g):.6g} ({i+1}/{len(g_list)}) ===")
            q_sf = sf_landau_qc(float(g))

            # Optional frozen-BdG mode: once SS@q=0 continuation fails, stop all further GP solves
            # (runtime) and keep evaluating BdG diagnostics on the last available SS background.
            if cfg.get("bdg_on_fail", False) and frozen_active and cfg.get("freeze_after_fail", True):
                if ss_frozen is None:
                    q_li, q_di, lam_ss0, C_ss0, ss_status = float('nan'), float('nan'), float('nan'), None, 'FAIL'
                else:
                    q_li, q_di = find_qc_for_frozen_bdg(
                        g=float(g), qmax=cfg["qmax"], dq=cfg["dq"], ss0=ss_frozen,
                        k_n=cfg["nk"], k_low_n=cfg["nk_low"],
                        kmin_factor=cfg["kmin_factor"], klo_factor=cfg["klo_factor"], kmax_factor=cfg["kmax_factor"],
                        im_abs=cfg["im_abs"], im_rel=cfg["im_rel"], w_zero_cut=cfg["w_zero_cut"],
                        re_tol=cfg["re_tol"], refine=cfg["refine"],
                        skip_LI=cfg["skip_LI"], worker_progress=cfg["worker_progress"], q_print_every=cfg["q_print_every"],
                        include_polar=cfg.get("k_polar", False),
                    )
                    lam_ss0 = float(ss_frozen.lam)
                    C_ss0 = ss_frozen.C.copy()
                    ss_status = 'FROZEN'
            else:
                ss0_override = None
                if cfg.get("g_continuation", True):
                    ss0_override = solve_ss0_with_g_bridge(
                        g_target=float(g),
                        NG=int(cfg["NG"]),
                        lam_hint=float(lam0),
                        C_hint=(C0 if C0 is not None else None),
                        lam_prev=lam_prev,
                        C_prev=C_prev,
                        lam_prevprev=lam_prevprev,
                        C_prevprev=C_prevprev,
                        g_prev=g_prev,
                        g_prevprev=g_prevprev,
                        lam_span=float(cfg["lam_span"]),
                        lam_n=int(cfg["lam_n"]),
                        gp_max_iter0=int(cfg.get("gp_max_iter0", 520)),
                        gp_mix=float(cfg.get("gp_mix", 0.25)),
                        gp_keep=int(cfg.get("gp_keep", 24)),
                        gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)),
                        gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
                        seed_boost=float(cfg.get("seed_boost", 0.0)),
                        pin_amp=float(cfg.get("pin_amp", 0.0)),
                        pin_max_iter=int(cfg.get("pin_max_iter", 300)),
                        ss_follow=bool(cfg.get("ss_follow", True)),
                        ss_thr=float(cfg.get("ss_thr", 1e-10)),
                                            ss_floor=float(cfg.get("ss_floor", 1e-6)),
                        lam_min=float(cfg.get("lam_min", 0.4)),
                        lam_max=float(cfg.get("lam_max", 4.0)),
                        lam_mode=str(cfg.get("lam_mode", "local")),
                        predictor=bool(cfg.get("g_predictor", False)),
                        bridge_halvings=int(cfg.get("g_bridge_halvings", 12)),
                        bridge_min_step=float(cfg.get("g_bridge_min_step", 5e-4)),
                        verbose=bool(args.bridge_verbose or args.verbose),
                    )
                    if ss0_override is not None:
                        # update continuation seed immediately
                        lam0 = float(ss0_override.lam)
                        C0 = ss0_override.C.copy()
                        ss_frozen = ss0_override

                # If SS@q=0 could not be obtained at this g, optionally switch to frozen-BdG mode.
                if (ss0_override is None) and cfg.get("bdg_on_fail", False) and (ss_frozen is not None):
                    frozen_active = bool(cfg.get("freeze_after_fail", True))
                    q_li, q_di = find_qc_for_frozen_bdg(
                        g=float(g), qmax=cfg["qmax"], dq=cfg["dq"], ss0=ss_frozen,
                        k_n=cfg["nk"], k_low_n=cfg["nk_low"],
                        kmin_factor=cfg["kmin_factor"], klo_factor=cfg["klo_factor"], kmax_factor=cfg["kmax_factor"],
                        im_abs=cfg["im_abs"], im_rel=cfg["im_rel"], w_zero_cut=cfg["w_zero_cut"],
                        re_tol=cfg["re_tol"], refine=cfg["refine"],
                        skip_LI=cfg["skip_LI"], worker_progress=cfg["worker_progress"], q_print_every=cfg["q_print_every"],
                        include_polar=cfg.get("k_polar", False),
                    )
                    lam_ss0 = float(ss_frozen.lam)
                    C_ss0 = ss_frozen.C.copy()
                    ss_status = 'FROZEN'
                else:
                    q_li, q_di, lam_ss0, C_ss0 = find_qc_for_ss(
                        g=float(g), qmax=cfg["qmax"], dq=cfg["dq"], NG=cfg["NG"],
                        lam0=lam0, lam_span=cfg["lam_span"], lam_n=cfg["lam_n"],
                        k_n=cfg["nk"], k_low_n=cfg["nk_low"],
                        kmin_factor=cfg["kmin_factor"], klo_factor=cfg["klo_factor"], kmax_factor=cfg["kmax_factor"],
                        im_abs=cfg["im_abs"], im_rel=cfg["im_rel"], w_zero_cut=cfg["w_zero_cut"],
                        re_tol=cfg["re_tol"], refine=cfg["refine"],
                        C0_hint=None, ss_thr=float(cfg.get("ss_thr", 1e-10)), ss_floor=float(cfg.get("ss_floor", 1e-6)),
                        lam_min=float(cfg.get("lam_min", 0.4)), lam_max=float(cfg.get("lam_max", 4.0)), lam_mode=str(cfg.get("lam_mode", "local")),
                        skip_LI=cfg["skip_LI"], worker_progress=cfg["worker_progress"], q_print_every=cfg["q_print_every"],
                        ss_follow=cfg.get("ss_follow", True), include_polar=cfg.get("k_polar", False),
                        gp_max_iter0=int(cfg.get("gp_max_iter0", 520)), gp_max_iter=int(cfg.get("gp_max_iter", 320)),
                        gp_mix=float(cfg.get("gp_mix", 0.25)), gp_keep=int(cfg.get("gp_keep", 24)),
                        gp_tol_C=float(cfg.get("gp_tol_C", 1e-10)), gp_tol_E=float(cfg.get("gp_tol_E", 1e-12)),
                        seed_boost=float(cfg.get("seed_boost", 0.0)),
                        pin_amp=float(cfg.get("pin_amp", 0.0)), pin_max_iter=int(cfg.get("pin_max_iter", 300)),
                        ss0_override=ss0_override,
                    )
                    ss_status = 'SS' if np.isfinite(lam_ss0) else 'FAIL'
            if np.isfinite(lam_ss0) and (ss_status == "SS"):
                lam0 = lam_ss0
                if (C_ss0 is not None) and cfg.get("g_continuation", True):
                    C0 = C_ss0.copy()
                    # shift predictor history
                    g_prevprev, lam_prevprev, C_prevprev = g_prev, lam_prev, (C_prev.copy() if C_prev is not None else None)
                    g_prev, lam_prev, C_prev = float(g), float(lam_ss0), C0.copy()
            lam_hint_gs = float(lam_ss0) if np.isfinite(lam_ss0) else float(cfg["lam0"])
            q_gs, lam_gs, E_gs, gs_status = ground_state_ss_scan(
                g=float(g),
                lam_hint=float(lam_hint_gs),
                cfg=cfg,
            )
            rows.append((float(g), float(q_sf), float(q_li), float(q_di), float(lam_ss0), str(ss_status), float(q_gs), float(lam_gs), float(E_gs), str(gs_status)))
            if args.verbose:
                print(f"[SS] status={ss_status}  lam0={lam0:.6g}  q_DI={q_di}  q_LI={q_li}")
    else:
        if args.verbose:
            print(f"[mp] workers={workers}  chunk_size={chunk_size}  nchunks={len(chunks)}")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_chunk, ch, cfg) for ch in chunks]
            for fut in as_completed(futs):
                r = fut.result()
                rows.extend(r)
                if args.verbose:
                    print(f"[mp] finished chunk g∈[{r[0][0]:.3f},{r[-1][0]:.3f}] (rows={len(r)})")

    rows.sort(key=lambda x: x[0])

    outbase = Path(args.out)
    csv_path = outbase.with_suffix(".csv")

    g_arr = np.array([r[0] for r in rows], dtype=np.float64)
    q_sf = np.array([r[1] for r in rows], dtype=np.float64)
    q_ss_li = np.array([r[2] for r in rows], dtype=np.float64)
    q_ss_di = np.array([r[3] for r in rows], dtype=np.float64)
    lam_ss0 = np.array([r[4] for r in rows], dtype=np.float64)
    ss_status = np.array([r[5] for r in rows], dtype=object)
    q_gs = np.array([r[6] for r in rows], dtype=np.float64)
    lam_gs = np.array([r[7] for r in rows], dtype=np.float64)
    E_gs = np.array([r[8] for r in rows], dtype=np.float64)
    gs_status = np.array([r[9] for r in rows], dtype=object)

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["g", "q_SF_Landau", "q_SS_LI", "q_SS_DI", "lambda_SS0", "ss_status", "q_SS_GS", "lambda_SS_GS", "E_SS_GS", "gs_status"])
        for i in range(len(rows)):
            w.writerow([
                float(g_arr[i]),
                float(q_sf[i]),
                float(q_ss_li[i]),
                float(q_ss_di[i]),
                float(lam_ss0[i]),
                str(ss_status[i]),
                float(q_gs[i]),
                float(lam_gs[i]),
                float(E_gs[i]),
                str(gs_status[i]),
            ])

    fig2 = outbase.with_name(outbase.name + "_fig2_like.png")
    plt.figure()
    plt.plot(q_sf, g_arr, linewidth=1.5, label="SF Landau (uniform)")
    plt.plot(q_ss_li, g_arr, linestyle="--", linewidth=1.5, label="SS Landau-instability line")
    plt.plot(q_ss_di, g_arr, linewidth=2.5, label="SS dynamical-instability line")
    plt.xlabel("q a (a=1)")
    plt.ylabel("g")
    plt.xlim(0.0, args.qmax)
    plt.ylim(float(np.min(g_arr)), float(np.max(g_arr)))
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(fig2, dpi=220)
    plt.close()

    fig3 = outbase.with_name(outbase.name + "_fig3_like.png")
    plt.figure()
    plt.plot(q_sf, g_arr, linewidth=1.5, label="SF Landau (uniform)")
    plt.plot(q_ss_li, g_arr, linestyle="--", linewidth=1.5, label="SS Landau-instability line")
    plt.plot(q_ss_di, g_arr, linewidth=2.5, label="SS dynamical-instability line")
    plt.xlabel("q a (a=1)")
    plt.ylabel("g")
    plt.xlim(0.5, min(1.4, args.qmax))
    plt.ylim(max(35.0, float(np.min(g_arr))), min(70.0, float(np.max(g_arr))))
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(fig3, dpi=220)
    plt.close()

    if args.verbose:
        print(f"\nWrote:\n  {csv_path}\n  {fig2}\n  {fig3}")


if __name__ == "__main__":
    main()
