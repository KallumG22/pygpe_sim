#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_aquila_triangular_G0_results_v3.py

Why v3?
-------
Your plot showed λ_eff ~ 2400–2600, which is ~64× too large. That happens when the
analysis mistakenly infers the *horizontal grid step* (≈ a/2 for a triangular lattice
with row offsets) instead of the true nearest-neighbour spacing a.

v3 fixes this by estimating a from nearest-neighbour distances in 2D.

It also adds two improvements that make the "order parameter" less fragile:
  (1) Reports BOTH mean±SEM and median + 16–84% interval (robust for heavy tails).
  (2) Computes a "best-k" Bragg proxy by scanning a small k-grid and taking the
      maximum nonzero |m(k)|^2 (so you don't miss order whose wavevector shifts).

Outputs (outdir/)
-----------------
  summary_v3.csv
  bragg6_vs_lambda.png              (six fixed first-shell peaks)
  bragg6_vs_lambda_robust.png       (median + 16–84%)
  bragg_maxk_vs_lambda.png          (max over scanned k-grid)
  bragg_histograms.png
  loss_fraction_vs_lambda.png

Run (no args)
-------------
    python analyze_aquila_triangular_G0_results_v3.py
"""

from __future__ import annotations

import ast
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# CONFIG (edit here)
# =============================================================================

CONFIG: Dict[str, object] = dict(
    # Globs: you may pass tuple/list OR a single string.
    input_globs=("results*.json",),

    # Directories to search. None -> [cwd, script_dir]
    search_paths=None,

    # Spacing-to-lambda proxy (used only as a convenient x-axis)
    # NOTE: with correct 'a' this should land back in ~38–41 for your scan.
    a_ref_m=6e-6,
    lambda_ref=40.0,

    outdir="triangular_G0_analysis_out_v3",

    # Density observable from Braket AHS bitstrings:
    #   preSequence = 1 if atom was present initially
    #   postSequence = 1 if atom is present at end (loss/rydberg both appear as 0)
    #
    # If True, interpret "excitation density" as n_i = pre*(1-post).
    # If False, use n_i = (1-post) regardless of pre (usually not recommended).
    use_rydberg_as_density=True,

    # Structure-factor normalization:
    #   "S_over_N" -> |Σ dn_i e^{ik·r_i}|^2 / Np    (O(1) scale)
    #   "meanfield" -> |(1/Np) Σ dn_i e^{ik·r_i}|^2 (O(1/N^2) scale; v2 used this)
    norm_mode="S_over_N",

    # k-grid scan (for the max-k proxy)
    # Range is set as ±k_max_mult * |b1| in each direction.
    k_scan_grid_n=41,          # 41x41 grid
    k_max_mult=1.2,            # cover slightly beyond first shell
    k_exclude_radius=1e-9,     # exclude |k| below this (k=0)

    verbose=True,
)


# =============================================================================
# Robust config parsing
# =============================================================================

def _normalize_sequence(x, default: Tuple[str, ...]) -> Tuple[str, ...]:
    if x is None:
        return tuple(default)
    if isinstance(x, str):
        s = x.strip()
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
            try:
                y = ast.literal_eval(s)
                return _normalize_sequence(y, default)
            except Exception:
                pass
        return (s,)
    if isinstance(x, (list, tuple, set)):
        out = []
        for item in x:
            if item is None:
                continue
            out.append(str(item))
        return tuple(out) if out else tuple(default)
    return (str(x),)


def _default_search_paths() -> Tuple[str, ...]:
    here = os.path.abspath(os.path.dirname(__file__))
    cwd = os.path.abspath(os.getcwd())
    paths = []
    for p in (cwd, here):
        if p not in paths:
            paths.append(p)
    return tuple(paths)


# =============================================================================
# Lattice + reciprocal vectors
# =============================================================================

def triangular_reciprocal_vectors(a: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Real-space primitives:
      a1=(a,0), a2=(a/2, sqrt3/2 a)
    Reciprocal:
      b1=(2π/a)(1, -1/√3)
      b2=(2π/a)(0,  2/√3)
    First-shell: ±b1, ±b2, ±(b1+b2)
    """
    fac = 2.0 * math.pi / a
    b1 = np.array([fac * 1.0, fac * (-1.0 / math.sqrt(3.0))], dtype=float)
    b2 = np.array([0.0, fac * (2.0 / math.sqrt(3.0))], dtype=float)
    b3 = b1 + b2
    G6 = np.stack([b1, -b1, b2, -b2, b3, -b3], axis=0)
    return b1, b2, G6


# =============================================================================
# Order parameter definitions
# =============================================================================

def bragg_power(
    n: np.ndarray,              # (N,) 0/1 density-like
    r: np.ndarray,              # (N,2) positions (meters)
    k: np.ndarray,              # (2,)
    present: Optional[np.ndarray],
    norm_mode: str,
) -> float:
    """
    Compute |m(k)|^2 with mean subtraction and different normalizations.

    dn_i = (n_i - nbar) * present_i
    A(k) = Σ dn_i e^{ik·r_i}

    norm_mode:
      - "S_over_N": |A|^2 / Np
      - "meanfield": |A/Np|^2
    """
    N = n.shape[0]
    if present is None:
        present = np.ones(N, dtype=float)
    present = present.astype(float)
    Np = float(np.sum(present))
    if Np <= 0:
        return float("nan")

    n_eff = n.astype(float) * present
    nbar = float(np.sum(n_eff) / Np)
    dn = (n_eff - nbar * present)

    phase = np.exp(1j * (r @ k))
    A = np.sum(dn * phase)

    if norm_mode == "S_over_N":
        return float((np.abs(A) ** 2).real / max(Np, 1.0))
    else:
        # meanfield-like
        A = A / max(Np, 1.0)
        return float((np.abs(A) ** 2).real)


def bragg6_per_shot(
    n: np.ndarray,
    r: np.ndarray,
    G6: np.ndarray,
    present: Optional[np.ndarray],
    norm_mode: str,
) -> Tuple[np.ndarray, float]:
    p = np.array([bragg_power(n, r, G6[j], present, norm_mode) for j in range(G6.shape[0])], dtype=float)
    return p, float(np.nansum(p))


def maxk_bragg_per_shot(
    n: np.ndarray,
    r: np.ndarray,
    b1: np.ndarray,
    norm_mode: str,
    present: Optional[np.ndarray],
    grid_n: int,
    k_max_mult: float,
    k_exclude_radius: float,
) -> Tuple[float, Tuple[float, float]]:
    """
    Scan a square k-grid and return:
      (max_power_excluding_k0, (kx,ky)_at_max)
    """
    k0 = float(np.linalg.norm(b1))
    kmax = k_max_mult * k0
    ks = np.linspace(-kmax, kmax, int(grid_n))
    best = -np.inf
    best_k = (float("nan"), float("nan"))
    for kx in ks:
        for ky in ks:
            if math.hypot(kx, ky) <= k_exclude_radius:
                continue
            val = bragg_power(n, r, np.array([kx, ky], float), present, norm_mode)
            if np.isfinite(val) and val > best:
                best = val
                best_k = (float(kx), float(ky))
    return float(best), best_k


# =============================================================================
# Statistics helpers
# =============================================================================

def mean_sem(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan")
    return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x)))


def median_q16_q84(x: np.ndarray) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    med = float(np.median(x))
    q16 = float(np.quantile(x, 0.16))
    q84 = float(np.quantile(x, 0.84))
    return med, q16, q84


# =============================================================================
# JSON parsing
# =============================================================================

def extract_sites(data: Dict) -> np.ndarray:
    return np.asarray(
        data["additionalMetadata"]["action"]["setup"]["ahs_register"]["sites"],
        dtype=float,
    )


def parse_measurements(data: Dict) -> Tuple[np.ndarray, np.ndarray]:
    pre = []
    post = []
    for m in data.get("measurements", []):
        sr = m.get("shotResult", {})
        pre.append(sr["preSequence"])
        post.append(sr["postSequence"])
    return np.asarray(pre, dtype=np.int8), np.asarray(post, dtype=np.int8)


def estimate_nn_spacing(sites: np.ndarray) -> float:
    """
    Nearest-neighbour spacing from pairwise distances.

    For N=64 this is cheap: O(N^2) ~ 4k.
    We take the median of the smallest ~3N distances to robustly estimate a.
    """
    r = np.asarray(sites, dtype=float)
    N = r.shape[0]
    # pairwise squared distances
    d2 = []
    for i in range(N):
        dr = r[i+1:] - r[i]
        if dr.size == 0:
            continue
        d2.append(np.sum(dr*dr, axis=1))
    d2 = np.concatenate(d2) if d2 else np.array([], dtype=float)
    d2 = d2[d2 > 0]
    if d2.size == 0:
        return float("nan")
    d = np.sqrt(np.sort(d2))
    take = min(int(3*N), d.size)
    return float(np.median(d[:take]))


def lambda_eff_from_spacing(a: float, a_ref_m: float, lambda_ref: float) -> float:
    if not np.isfinite(a) or a <= 0:
        return float("nan")
    return float(lambda_ref * (a_ref_m / a) ** 6)


# =============================================================================
# Point summary
# =============================================================================

@dataclass
class PointSummary:
    file: str
    path: str
    shots_declared: int
    shots_used: int
    n_sites: int
    a_m: float
    lambda_eff: float

    # bragg6
    bragg6_mean: float
    bragg6_sem: float
    bragg6_median: float
    bragg6_q16: float
    bragg6_q84: float

    # max-k
    maxk_mean: float
    maxk_sem: float
    maxk_median: float
    maxk_q16: float
    maxk_q84: float
    k_at_maxk_median: Tuple[float, float]

    # peaks
    peaks6_mean: np.ndarray

    # misc
    loss_mean: float
    loss_sem: float
    fill_mean: float
    fill_sem: float

    # raw per-shot
    per_shot_bragg6: np.ndarray
    per_shot_maxk: np.ndarray


def summarize_one_file(path: str, cfg: Dict[str, object]) -> PointSummary:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    sites = extract_sites(data)
    pre, post = parse_measurements(data)
    shots_declared = int(data.get("taskMetadata", {}).get("shots", pre.shape[0] if pre.ndim == 2 else 0))

    if pre.size == 0:
        raise ValueError("No measurements found in JSON")
    if pre.shape != post.shape:
        raise ValueError("preSequence and postSequence shapes differ")

    n_sites = int(pre.shape[1])

    a = estimate_nn_spacing(sites)
    lam_eff = lambda_eff_from_spacing(
        a,
        a_ref_m=float(cfg.get("a_ref_m", 6e-6)),
        lambda_ref=float(cfg.get("lambda_ref", 40.0)),
    )
    b1, b2, G6 = triangular_reciprocal_vectors(a)

    use_ryd = bool(cfg.get("use_rydberg_as_density", True))
    if use_ryd:
        nmat = (pre * (1 - post)).astype(np.int8)
        present_mat = pre.astype(np.int8)
    else:
        nmat = (1 - post).astype(np.int8)
        present_mat = pre.astype(np.int8)

    norm_mode = str(cfg.get("norm_mode", "S_over_N"))
    grid_n = int(cfg.get("k_scan_grid_n", 41))
    k_max_mult = float(cfg.get("k_max_mult", 1.2))
    k_excl = float(cfg.get("k_exclude_radius", 1e-9))

    # filling + loss
    fill_per_shot = np.mean(pre, axis=1).astype(float)
    fill_mean, fill_sem = mean_sem(fill_per_shot)

    loss_per_shot = []
    for s in range(pre.shape[0]):
        mask = pre[s].astype(bool)
        if np.sum(mask) == 0:
            continue
        loss_per_shot.append(float(np.mean((1 - post[s])[mask])))
    loss_per_shot = np.asarray(loss_per_shot, dtype=float)
    loss_mean, loss_sem = mean_sem(loss_per_shot)

    # per-shot Bragg6 and max-k
    per_shot_bragg6 = []
    per_shot_maxk = []
    peaks_all = []
    k_at_maxk = []

    for s in range(nmat.shape[0]):
        p6, s6 = bragg6_per_shot(nmat[s], sites, G6, present_mat[s], norm_mode=norm_mode)
        peaks_all.append(p6)
        per_shot_bragg6.append(s6)

        mk, kbest = maxk_bragg_per_shot(
            nmat[s], sites, b1=b1, norm_mode=norm_mode, present=present_mat[s],
            grid_n=grid_n, k_max_mult=k_max_mult, k_exclude_radius=k_excl
        )
        per_shot_maxk.append(mk)
        k_at_maxk.append(kbest)

    peaks_all = np.asarray(peaks_all, dtype=float)
    per_shot_bragg6 = np.asarray(per_shot_bragg6, dtype=float)
    per_shot_maxk = np.asarray(per_shot_maxk, dtype=float)

    br6_mean, br6_sem = mean_sem(per_shot_bragg6)
    br6_med, br6_q16, br6_q84 = median_q16_q84(per_shot_bragg6)

    mk_mean, mk_sem = mean_sem(per_shot_maxk)
    mk_med, mk_q16, mk_q84 = median_q16_q84(per_shot_maxk)

    peaks6_mean = np.nanmean(peaks_all, axis=0)

    # "median" k_at_maxk: take shot whose maxk is closest to median
    k_at_maxk = np.asarray(k_at_maxk, dtype=float)  # (shots,2)
    if np.any(np.isfinite(per_shot_maxk)):
        idx = int(np.nanargmin(np.abs(per_shot_maxk - mk_med)))
        k_med = (float(k_at_maxk[idx, 0]), float(k_at_maxk[idx, 1]))
    else:
        k_med = (float("nan"), float("nan"))

    return PointSummary(
        file=os.path.basename(path),
        path=os.path.abspath(path),
        shots_declared=shots_declared,
        shots_used=int(len(per_shot_bragg6)),
        n_sites=n_sites,
        a_m=float(a),
        lambda_eff=float(lam_eff),

        bragg6_mean=float(br6_mean),
        bragg6_sem=float(br6_sem),
        bragg6_median=float(br6_med),
        bragg6_q16=float(br6_q16),
        bragg6_q84=float(br6_q84),

        maxk_mean=float(mk_mean),
        maxk_sem=float(mk_sem),
        maxk_median=float(mk_med),
        maxk_q16=float(mk_q16),
        maxk_q84=float(mk_q84),
        k_at_maxk_median=k_med,

        peaks6_mean=peaks6_mean.astype(float),

        loss_mean=float(loss_mean),
        loss_sem=float(loss_sem),
        fill_mean=float(fill_mean),
        fill_sem=float(fill_sem),

        per_shot_bragg6=per_shot_bragg6,
        per_shot_maxk=per_shot_maxk,
    )


# =============================================================================
# Discovery + plotting
# =============================================================================

def discover_files(globs_: Sequence[str], search_paths: Sequence[str]) -> List[str]:
    out: List[str] = []
    for base in search_paths:
        for pat in globs_:
            out.extend(sorted(glob.glob(os.path.join(base, pat))))
    seen = set()
    uniq: List[str] = []
    for p in out:
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        uniq.append(ap)
    return [p for p in uniq if p.lower().endswith(".json")]


def _savefig(outdir: str, name: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, name), dpi=200)
    plt.close()


def plot_bragg6(points: List[PointSummary], outdir: str) -> None:
    pts = sorted(points, key=lambda p: p.lambda_eff)
    x = np.array([p.lambda_eff for p in pts], float)
    y = np.array([p.bragg6_mean for p in pts], float)
    e = np.array([p.bragg6_sem for p in pts], float)
    plt.figure(figsize=(7.5, 5.5))
    plt.errorbar(x, y, yerr=e, marker="o", capsize=3)
    plt.xlabel(r"$\lambda_{\mathrm{eff}}$ (spacing proxy)")
    plt.ylabel(r"$\mathcal{O}_{G_0}$ (six fixed peaks)")
    plt.title("Six-peak triangular $G_0$ Bragg proxy (mean±SEM)")
    plt.grid(True, alpha=0.3)
    _savefig(outdir, "bragg6_vs_lambda.png")


def plot_bragg6_robust(points: List[PointSummary], outdir: str) -> None:
    pts = sorted(points, key=lambda p: p.lambda_eff)
    x = np.array([p.lambda_eff for p in pts], float)
    med = np.array([p.bragg6_median for p in pts], float)
    lo = np.array([p.bragg6_q16 for p in pts], float)
    hi = np.array([p.bragg6_q84 for p in pts], float)
    yerr = np.vstack([med - lo, hi - med])
    plt.figure(figsize=(7.5, 5.5))
    plt.errorbar(x, med, yerr=yerr, marker="o", capsize=3)
    plt.xlabel(r"$\lambda_{\mathrm{eff}}$ (spacing proxy)")
    plt.ylabel(r"$\mathcal{O}_{G_0}$ (six fixed peaks)")
    plt.title("Six-peak triangular $G_0$ Bragg proxy (median, 16–84%)")
    plt.grid(True, alpha=0.3)
    _savefig(outdir, "bragg6_vs_lambda_robust.png")


def plot_maxk(points: List[PointSummary], outdir: str) -> None:
    pts = sorted(points, key=lambda p: p.lambda_eff)
    x = np.array([p.lambda_eff for p in pts], float)
    y = np.array([p.maxk_mean for p in pts], float)
    e = np.array([p.maxk_sem for p in pts], float)
    plt.figure(figsize=(7.5, 5.5))
    plt.errorbar(x, y, yerr=e, marker="o", capsize=3)
    plt.xlabel(r"$\lambda_{\mathrm{eff}}$ (spacing proxy)")
    plt.ylabel(r"$\max_k |m(k)|^2$ (grid scan)")
    plt.title("Max-k Bragg proxy (mean±SEM)")
    plt.grid(True, alpha=0.3)
    _savefig(outdir, "bragg_maxk_vs_lambda.png")


def plot_loss(points: List[PointSummary], outdir: str) -> None:
    pts = sorted(points, key=lambda p: p.lambda_eff)
    x = np.array([p.lambda_eff for p in pts], float)
    y = np.array([p.loss_mean for p in pts], float)
    e = np.array([p.loss_sem for p in pts], float)
    plt.figure(figsize=(7.5, 5.5))
    plt.errorbar(x, y, yerr=e, marker="o", capsize=3)
    plt.xlabel(r"$\lambda_{\mathrm{eff}}$")
    plt.ylabel("loss fraction among present sites")
    plt.title("Loss/Rydberg proxy")
    plt.grid(True, alpha=0.3)
    _savefig(outdir, "loss_fraction_vs_lambda.png")


def plot_hist(points: List[PointSummary], outdir: str) -> None:
    pts = sorted(points, key=lambda p: p.lambda_eff)
    plt.figure(figsize=(8.0, 5.5))
    for p in pts:
        x = p.per_shot_bragg6
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        plt.hist(x, bins=20, density=True, alpha=0.35, label=f"{p.lambda_eff:.3f} (n={len(x)})")
    plt.xlabel(r"$\mathcal{O}_{G_0}$ per shot (six fixed peaks)")
    plt.ylabel("density")
    plt.title("Per-shot distribution of six-peak Bragg proxy")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.2)
    _savefig(outdir, "bragg_histograms.png")


def write_csv(points: List[PointSummary], outdir: str) -> str:
    import csv
    os.makedirs(outdir, exist_ok=True)
    pth = os.path.join(outdir, "summary_v3.csv")
    with open(pth, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "file","shots_declared","shots_used","n_sites",
            "a_m","a_um","lambda_eff",
            "bragg6_mean","bragg6_sem","bragg6_median","bragg6_q16","bragg6_q84",
            "maxk_mean","maxk_sem","maxk_median","maxk_q16","maxk_q84",
            "k_at_maxk_med_kx","k_at_maxk_med_ky",
            "loss_mean","loss_sem","fill_mean","fill_sem",
            "peak1_mean","peak2_mean","peak3_mean","peak4_mean","peak5_mean","peak6_mean",
        ])
        for p in sorted(points, key=lambda p: p.lambda_eff):
            w.writerow([
                p.file,p.shots_declared,p.shots_used,p.n_sites,
                f"{p.a_m:.12e}", f"{p.a_m*1e6:.6f}", f"{p.lambda_eff:.12e}",
                f"{p.bragg6_mean:.12e}", f"{p.bragg6_sem:.12e}",
                f"{p.bragg6_median:.12e}", f"{p.bragg6_q16:.12e}", f"{p.bragg6_q84:.12e}",
                f"{p.maxk_mean:.12e}", f"{p.maxk_sem:.12e}",
                f"{p.maxk_median:.12e}", f"{p.maxk_q16:.12e}", f"{p.maxk_q84:.12e}",
                f"{p.k_at_maxk_median[0]:.12e}", f"{p.k_at_maxk_median[1]:.12e}",
                f"{p.loss_mean:.12e}", f"{p.loss_sem:.12e}",
                f"{p.fill_mean:.12e}", f"{p.fill_sem:.12e}",
                *[f"{v:.12e}" for v in p.peaks6_mean.tolist()],
            ])
    return pth


def main():
    verbose = bool(CONFIG.get("verbose", True))
    globs_ = _normalize_sequence(CONFIG.get("input_globs", ("results*.json",)), default=("results*.json",))
    search_raw = CONFIG.get("search_paths", None)
    if search_raw is None:
        search_paths = _default_search_paths()
    else:
        search_paths = _normalize_sequence(search_raw, default=_default_search_paths())

    outdir = str(CONFIG.get("outdir", "triangular_G0_analysis_out_v3"))

    files = discover_files(globs_, search_paths)
    if verbose:
        print(f"[config] cwd={os.path.abspath(os.getcwd())}")
        print(f"[config] searching in {search_paths} with patterns {globs_}")
        print(f"[config] found {len(files)} JSON files")

    if not files:
        raise RuntimeError("No JSON files found. Put results*.json next to this script or update CONFIG['search_paths']/['input_globs'].")

    points: List[PointSummary] = []
    for p in files:
        try:
            pt = summarize_one_file(p, CONFIG)
            points.append(pt)
            if verbose:
                print(f"  [ok] {os.path.basename(p):<16s} shots={pt.shots_used:4d} a_nn={pt.a_m*1e6:5.2f}µm "
                      f"λ_eff={pt.lambda_eff:7.3f}  bragg6_mean={pt.bragg6_mean:.3e}  maxk_mean={pt.maxk_mean:.3e}")
        except Exception as e:
            if verbose:
                print(f"  [skip] {os.path.basename(p)} ({type(e).__name__}: {e})")

    if not points:
        raise RuntimeError("Files were found but none were usable.")

    csv_path = write_csv(points, outdir)
    if verbose:
        print(f"[save] {csv_path}")

    plot_bragg6(points, outdir)
    plot_bragg6_robust(points, outdir)
    plot_maxk(points, outdir)
    plot_loss(points, outdir)
    plot_hist(points, outdir)

    if verbose:
        print("[done] wrote plots to:", outdir)


if __name__ == "__main__":
    main()
