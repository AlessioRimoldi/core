"""Analytic test images: uniformly coloured spheres on uniform cloth, pixels integrated by supersampling."""

import numpy as np

from .camera import CameraModel


def sphere_image(cam: CameraModel, centres_cam: np.ndarray, R: float, ball_rgb, cloth_rgb, box, ss: int = 8):
    """Linear RGB tile (h, w, 3) of the pixels box = (x0, y0, w, h); each sphere covers what its
    silhouette cone covers (camera-frame centres (N, 3)), with lens distortion."""
    x0, y0, w, h = box
    o = (np.arange(ss) + 0.5) / ss - 0.5
    v, u = np.mgrid[y0 : y0 + h, x0 : x0 + w].astype(float)
    us = np.broadcast_to(u[..., None, None] + o[None, None, None, :], (h, w, ss, ss)).ravel()
    vs = np.broadcast_to(v[..., None, None] + o[None, None, :, None], (h, w, ss, ss)).ravel()
    d = cam.rays(np.c_[us, vs])
    cover = np.zeros(len(d))
    for C in np.atleast_2d(centres_cam):
        a = C / np.linalg.norm(C)
        cover = np.maximum(cover, (d @ a > np.cos(np.arcsin(R / np.linalg.norm(C)))).astype(float))
    cover = cover.reshape(h, w, ss * ss).mean(-1)
    return cover[..., None] * np.asarray(ball_rgb) + (1 - cover[..., None]) * np.asarray(cloth_rgb)
