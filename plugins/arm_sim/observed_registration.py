"""Rigid registration from measured RGB-D features. All distances are metres."""
import numpy as np


def register(reference, measured, tolerance=.003):
    a, b = np.asarray(reference, dtype=float), np.asarray(measured, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite([a,b]).all():
        raise ValueError("Missing or invalid registration observations")
    x, y = a-a.mean(0), b-b.mean(0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    if singular[1] < 1e-5:
        raise ValueError("Degenerate registration geometry")
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    translation = b.mean(0) - rotation @ a.mean(0)
    if np.max(np.linalg.norm(a @ rotation.T + translation - b, axis=1)) > tolerance:
        raise ValueError("Registration residual exceeds tolerance")
    return rotation, translation


def sphere_center(points, radius):
    # Subtract the mean sphere equation to eliminate the constant term.
    if len(points) < 12:
        raise ValueError("Too few tag pixels")
    mid = np.median(points, axis=0)
    local = points[np.linalg.norm(points-mid,axis=1) < 2*radius] - mid
    if len(local) < 12:
        raise ValueError("Too few coherent tag pixels")
    squared = (local**2).sum(axis=1)
    center, _, rank, _ = np.linalg.lstsq(2*(local-local.mean(0)), squared-squared.mean(), rcond=None)
    if rank != 3 or abs(np.median(np.linalg.norm(local-center, axis=1))-radius) > .0015:
        raise ValueError("Unresolved spherical tag")
    return center + mid
