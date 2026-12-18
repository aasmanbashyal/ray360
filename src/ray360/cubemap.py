"""Six named 90-degree cube faces, with filtering across shared edges."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import remap
from .annotations import Box2D, Polygon2D, SphericalRegion, _mask_to_polygons
from .geometry import angular_distance, positive_int
from .panorama import Panorama
from .projections import Equirectangular, Perspective
from .remap import DEFAULT_CACHE, Interpolation, MapCache, ProjectionMap, sample, validate_image

_ORIENTATIONS = {
    "front": (0, 0),
    "right": (90, 0),
    "back": (180, 0),
    "left": (-90, 0),
    "up": (0, 90),
    "down": (0, -90),
}

_CROSS_TILES = {
    "front": (1, 1),
    "right": (1, 2),
    "back": (1, 3),
    "left": (1, 0),
    "up": (0, 1),
    "down": (2, 1),
}


def cube_projections(size: int) -> dict[str, Perspective]:
    """World-aligned square faces: front +Z, right +X, back -Z, left -X, up +Y, down -Y.

    All faces have zero roll. The top of the up face points toward -Z;
    the top of the down face points toward +Z. No atlas layout is assumed.
    """
    positive_int(size, "size")
    return {
        name: Perspective(size, size, yaw=yaw, pitch=pitch, hfov=90)
        for name, (yaw, pitch) in _ORIENTATIONS.items()
    }


def to_cubemap(
    panorama: Panorama,
    size: int = 512,
    *,
    interpolation: Interpolation = "bilinear",
    cache: MapCache | None = DEFAULT_CACHE,
) -> dict[str, NDArray]:
    """Convert a declared panorama into six named, world-aligned arrays.

    To retain prediction transforms, use panorama.view on cube_projections instead.
    """
    if not isinstance(panorama, Panorama):
        raise TypeError("to_cubemap requires a Panorama.")
    return {
        name: panorama.view(projection, interpolation=interpolation, cache=cache).image
        for name, projection in cube_projections(size).items()
    }


def to_cubemap_cross(
    panorama: Panorama,
    size: int = 512,
    *,
    interpolation: Interpolation = "bilinear",
    cache: MapCache | None = DEFAULT_CACHE,
) -> NDArray:
    """Render an unfolded cube into a single image of height 3*size and width 4*size.

    The middle row is left, front, right, back. Up and down touch the front
    face above and below. Face orientation matches cube_projections. The six
    empty tiles are zero, and the source dtype and channel dimensions are preserved.
    """
    if not isinstance(panorama, Panorama):
        raise TypeError("to_cubemap_cross requires a Panorama.")
    projections = cube_projections(size)
    image = panorama.image
    output = np.zeros((3 * size, 4 * size, *image.shape[2:]), dtype=image.dtype)
    # Keep temporary sampling arrays small as the face width increases.
    chunk_rows = min(128, max(1, 32_768 // size))
    for name, projection in projections.items():
        mapping = (
            ProjectionMap.build(panorama.projection, projection)
            if cache is None
            else cache.get(panorama.projection, projection)
        )
        row, col = _CROSS_TILES[name]
        tile = output[row * size : (row + 1) * size, col * size : (col + 1) * size]
        mapping._sample_into(image, tile, interpolation=interpolation, chunk_rows=chunk_rows)
    return output


def from_cubemap_cross(
    cross: NDArray,
    target: Equirectangular | None = None,
    *,
    boxes: Iterable[Box2D | ArrayLike] = (),
    draw_boxes: bool = False,
    interpolation: Interpolation = "bilinear",
    chunk_rows: int = 128,
) -> tuple[NDArray, list[list[Polygon2D]]]:
    """Reconstruct a horizontal cube cross and map its pixel-edge xyxy boxes.

    The default target is a 2:1 panorama, four face widths across. Each input
    box has one list of output polygons, including an empty list for padding.
    Multi-face boxes are joined at target-pixel resolution. Panorama seam pieces
    stay in the same group. With draw_boxes=True, the image extra draws the
    outlines on the returned RGB image and the polygon groups are still returned.
    """
    cross = validate_image(cross)
    height, width = cross.shape[:2]
    size = height // 3
    if (height, width) != (3 * size, 4 * size):
        raise ValueError("Expected a horizontal cubemap cross of size (3*n, 4*n).")
    if target is None:
        target = Equirectangular(width, 2 * size)
    if not isinstance(target, Equirectangular):
        raise TypeError("from_cubemap_cross requires an Equirectangular target.")

    faces = {
        name: cross[row * size : (row + 1) * size, col * size : (col + 1) * size]
        for name, (row, col) in _CROSS_TILES.items()
    }
    projections = cube_projections(size)
    mapped = [_cross_box_polygons(box, projections, target) for box in boxes]
    if cross.dtype == np.uint8 and cross.flags.c_contiguous and remap._native_sampler() is not None:
        # Pack each tile once so all chunks and cross-face taps can reuse it in Rust.
        faces = {name: np.ascontiguousarray(tile) for name, tile in faces.items()}
    pixels = from_cubemap(faces, target, interpolation=interpolation, chunk_rows=chunk_rows)
    if draw_boxes:
        from .image import overlay

        pixels = overlay(
            pixels, (polygon for group in mapped for polygon in group), projection=target
        )
    return pixels, mapped


def _cross_box_polygons(
    box: Box2D | ArrayLike, projections: Mapping[str, Perspective], target: Equirectangular
) -> list[Polygon2D]:
    if not isinstance(box, Box2D):
        values = np.asarray(box, dtype=np.float64)
        if values.shape != (4,):
            raise ValueError("A cubemap cross box requires four xyxy coordinates.")
        box = Box2D(*values)

    size = projections["front"].width
    pieces = []
    for name, (row, col) in _CROSS_TILES.items():
        x, y = col * size, row * size
        left, top = max(0, box.x1 - x), max(0, box.y1 - y)
        right, bottom = min(size, box.x2 - x), min(size, box.y2 - y)
        if left < right and top < bottom:
            clipped = replace(box, x1=left, y1=top, x2=right, y2=bottom)
            pieces.append(SphericalRegion(clipped, projections[name]))
    if not pieces:
        return []
    if len(pieces) == 1:
        return pieces[0].polygons(target)

    # Trace the union perimeter across shared cube edges.
    mask = np.zeros((target.height, target.width), dtype=bool)
    for piece in pieces:
        _paint_piece(mask, piece, target)
    return [replace(polygon, **box.metadata()) for polygon in _mask_to_polygons(mask)]


def _paint_piece(mask: NDArray, piece: SphericalRegion, target: Equirectangular) -> None:
    """Test pixel centers only within a conservative cap around this cube-face box."""
    box = piece.box
    center, _ = piece.projection.unproject([(box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2])
    # A cap smaller than a hemisphere contains the convex hull of its corners.
    # Allow for the pixel-edge tolerance used by SphericalRegion.contains.
    radius = np.deg2rad(float(np.max(angular_distance(center, piece.boundary(1))))) + 1e-7
    (cx, cy), _ = target.project(center)
    w, h = target.size
    latitude = np.pi * (0.5 - cy / h)
    if radius >= np.pi / 2:
        mask |= piece.rasterize(target)
        return
    dy = radius * h / np.pi
    top, bottom = max(0, int(np.floor(cy - dy))), min(h, int(np.ceil(cy + dy)))
    if abs(latitude) + radius >= np.pi / 2:
        columns = np.arange(w)
    else:
        half_angle = np.arcsin(min(1.0, np.sin(radius) / np.cos(latitude)))
        dx = half_angle * w / (2 * np.pi)
        left, right = int(np.floor(cx - dx)), int(np.ceil(cx + dx))
        columns = np.arange(left, min(left + w, right)) % w
    for start in range(top, bottom, 128):
        stop = min(start + 128, bottom)
        grid = np.meshgrid(columns + 0.5, np.arange(start, stop) + 0.5)
        rays, _ = target.unproject(np.stack(grid, axis=-1))
        mask[start:stop, columns] |= piece.contains(rays)


def _owners(rays: NDArray) -> NDArray:
    # Ties prefer X, then Y, then Z. Each ray belongs to exactly one face.
    axis = np.argmax(np.abs(rays), axis=-1)
    positive = np.take_along_axis(rays, axis[..., None], axis=-1)[..., 0] >= 0
    return np.where(positive, np.array([1, 4, 0])[axis], np.array([3, 5, 2])[axis])


def _nearest(
    faces: Mapping[str, NDArray], projections: Mapping[str, Perspective], rays: NDArray
) -> NDArray:
    first = faces["front"]
    output = np.empty((*rays.shape[:-1], *first.shape[2:]), dtype=first.dtype)
    owners = _owners(rays)
    for index, (name, projection) in enumerate(projections.items()):
        chosen = owners == index
        if chosen.any():
            xy, _ = projection.project(rays[chosen])
            output[chosen] = sample(faces[name], xy, interpolation="nearest")
    return output


def _face_sample(
    faces: Mapping[str, NDArray],
    projections: Mapping[str, Perspective],
    name: str,
    xy: NDArray,
    interpolation: Interpolation,
) -> NDArray:
    face = faces[name]
    output = sample(face, xy, interpolation=interpolation)
    if interpolation == "nearest":
        return output
    size = face.shape[0]
    border = ((xy < 0.5) | (xy > size - 0.5)).any(-1)
    if not border.any():
        return output
    # Only the edge samples need cross-face taps. Interior pixels use the common sampler.
    centers = xy[border] - 0.5
    lower = np.floor(centers)
    fraction = centers - lower
    dtype = np.result_type(face.dtype, np.float32)
    filtered = np.zeros((len(centers), *face.shape[2:]), dtype=dtype)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        taps = lower + [dx + 0.5, dy + 0.5]
        rays, _ = projections[name].unproject(taps)
        values = _nearest(faces, projections, rays).astype(dtype)
        weight = (fraction[:, 0] if dx else 1 - fraction[:, 0]) * (
            fraction[:, 1] if dy else 1 - fraction[:, 1]
        )
        if face.ndim == 3:
            weight = weight[:, None]
        filtered += values * weight.astype(dtype)
    if face.dtype.kind in "ui":
        limits = np.iinfo(face.dtype)
        filtered = np.clip(np.rint(filtered), limits.min, limits.max)
    output[border] = filtered.astype(face.dtype)
    return output


def from_cubemap(
    faces: Mapping[str, NDArray],
    target: Equirectangular,
    *,
    interpolation: Interpolation = "bilinear",
    chunk_rows: int = 128,
) -> NDArray:
    """Convert six matching square faces to a full equirectangular array.

    Bilinear taps crossing a face edge sample the adjacent face. Nearest sampling
    preserves class IDs. Face orientation follows cube_projections, including poles.
    """
    if not isinstance(target, Equirectangular):
        raise TypeError("from_cubemap requires an Equirectangular target.")
    positive_int(chunk_rows, "chunk_rows")
    if set(faces) != set(_ORIENTATIONS):
        raise ValueError("Expected exactly front, right, back, left, up, and down faces.")
    arrays = {name: validate_image(array) for name, array in faces.items()}
    first = arrays["front"]
    if first.shape[0] != first.shape[1]:
        raise ValueError("Cubemap faces must be square.")
    if any(array.shape != first.shape or array.dtype != first.dtype for array in arrays.values()):
        raise ValueError("Cubemap faces must have matching shapes and dtypes.")
    projections = cube_projections(first.shape[0])
    output = np.empty((target.height, target.width, *first.shape[2:]), dtype=first.dtype)
    for start in range(0, target.height, chunk_rows):
        stop = min(target.height, start + chunk_rows)
        rays, _ = target.unproject(target.pixel_grid(start, stop))
        owners = _owners(rays)
        for index, (name, projection) in enumerate(projections.items()):
            chosen = owners == index
            xy, _ = projection.project(rays[chosen])
            output[start:stop][chosen] = _face_sample(arrays, projections, name, xy, interpolation)
    return output
