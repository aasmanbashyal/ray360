"""Experimental solid-angle overlap and suppression for spherical boxes."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .annotations import SphericalRegion, _clip
from .geometry import _rotate_rays, normalize, positive_int
from .projections import Equirectangular, Perspective


def _polygon_area(vertices: NDArray) -> float:
    """Sum solid angles of a fan of triangles in a convex hemisphere polygon."""
    if len(vertices) < 3:
        return 0.0
    a, b, c = vertices[0], vertices[1:-1], vertices[2:]
    # Subtract the shared vertex before taking the determinant for tiny boxes.
    determinant = np.cross(b - a, c - a) @ a
    denominator = 1 + (b + c) @ a + (b * c).sum(axis=1)
    return float(2 * np.arctan2(np.abs(determinant), denominator).sum())


def _perspective_intersection(vertices: NDArray, planes: NDArray) -> float:
    """Clip great-circle edges against the four inward planes of the other box."""
    # Tangency has zero area. Allow a few ulps when a corner is on a plane.
    if ((vertices @ planes.T) <= 16 * np.finfo(float).eps).all(axis=0).any():
        return 0.0
    for normal in planes:
        vertices = _clip(vertices, normal)
        if len(vertices) < 3:
            return 0.0
    return _polygon_area(normalize(vertices))


def _band(top: float, bottom: float) -> float:
    # cos(top) - cos(bottom), with colatitudes expressed in turns of pi.
    return float(2 * np.sin(np.pi * (top + bottom) / 2) * np.sin(np.pi * (bottom - top) / 2))


def _extent(region: SphericalRegion) -> tuple[float, float, float, float]:
    p, b = region.projection, region.box
    return b.x1 / p.width, (b.x2 - b.x1) / p.width, b.y1 / p.height, b.y2 / p.height


def _panorama_intersection(a: SphericalRegion, b: SphericalRegion) -> float:
    ax, aw, at, ab = _extent(a)
    bx, bw, bt, bb = _extent(b)
    top, bottom = max(at, bt), min(ab, bb)
    if top >= bottom:
        return 0.0
    # Put the seam at a's left edge. Both pieces of b may overlap a.
    offset = (bx - ax) % 1
    width = max(0.0, min(aw - offset, bw)) + max(0.0, min(aw, offset + bw - 1))
    return 2 * np.pi * width * _band(top, bottom)


class _Footprint:
    """Prepare each box once, even when NMS compares it to many others."""

    def __init__(self, region: SphericalRegion):
        self.region = region
        p = region.projection
        if isinstance(p, Perspective):
            self.vertices, _ = p.unproject(region.box.polygon().vertices)
            self.area = _polygon_area(self.vertices)
            x1, y1, x2, y2 = region.box.xyxy
            w, h, f = p.width / 2, p.height / 2, p.focal
            planes = np.array([[f, 0, w - x1], [-f, 0, x2 - w], [0, -f, h - y1], [0, f, y2 - h]])
            self.planes = _rotate_rays(normalize(planes), p.rotation.T)
        else:
            _, width, top, bottom = _extent(region)
            self.area = 2 * np.pi * width * _band(top, bottom)


def _fraction_inside(a: SphericalRegion, b: SphericalRegion, samples: int) -> float:
    """Integrate inside a's box so even a tiny region receives the full sample budget."""
    i = np.arange(samples, dtype=np.float64)
    u = (i + 0.5) / samples
    v = ((i + 0.5) * ((np.sqrt(5) - 1) / 2)) % 1
    x1, y1, x2, y2 = a.box.xyxy
    xy = np.column_stack((x1 + u * (x2 - x1), y1 + v * (y2 - y1)))
    p = a.projection
    rays, _ = p.unproject(xy)
    if isinstance(p, Perspective):
        # Solid angle per pixel is proportional to cos(off-axis angle)^3.
        weights = (_rotate_rays(rays, p.rotation)[:, 2]) ** 3
    else:
        weights = np.sin(np.pi * xy[:, 1] / p.height)
    return float(np.average(b.contains(rays), weights=weights))


def spherical_iou(a: SphericalRegion, b: SphericalRegion, *, samples: int = 65536) -> float:
    """Solid-angle IoU. Mixed or differently oriented panorama pairs use local quadrature."""
    positive_int(samples, "samples")
    return _iou(_Footprint(a), _Footprint(b), samples)


def _iou(first: _Footprint, second: _Footprint, samples: int) -> float:
    a, b = first.region, second.region
    pa, pb = a.projection, b.projection
    if pa == pb and np.array_equal(a.box.xyxy, b.box.xyxy):
        return 1.0
    aa, ab = first.area, second.area
    if isinstance(pa, Perspective) and isinstance(pb, Perspective):
        intersection = _perspective_intersection(first.vertices, second.planes)
    elif (
        isinstance(pa, Equirectangular)
        and isinstance(pb, Equirectangular)
        and np.array_equal(pa.rotation, pb.rotation)
    ):
        intersection = _panorama_intersection(a, b)
    elif aa < ab:
        intersection = aa * _fraction_inside(a, b, samples)
    elif ab < aa:
        intersection = ab * _fraction_inside(b, a, samples)
    else:
        intersection = aa * (_fraction_inside(a, b, samples) + _fraction_inside(b, a, samples)) / 2
    intersection = min(intersection, aa, ab)
    union = aa + ab - intersection
    return float(intersection / union) if union else 0.0


def spherical_nms(
    regions: list[SphericalRegion],
    threshold: float = 0.5,
    *,
    samples: int = 65536,
    class_agnostic: bool = False,
) -> list[SphericalRegion]:
    """Keep the highest-scoring boxes, suppressing overlap strictly above threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    positive_int(samples, "samples")
    ordered = sorted(
        regions, key=lambda r: r.box.score if r.box.score is not None else 1.0, reverse=True
    )
    kept: list[_Footprint] = []
    for region in ordered:
        current = _Footprint(region)
        if not any(
            (class_agnostic or region.box.label == other.region.box.label)
            and min(current.area, other.area) > threshold * max(current.area, other.area)
            and _iou(current, other, samples) > threshold
            for other in kept
        ):
            kept.append(current)
    return [item.region for item in kept]
