# Changelog

## 0.3.3 · 2026-12-18

- Same-size views and whole-pixel padding with unchanged interpolation bypass resampling.
- Experimental spherical IoU and NMS use geometric intersection for perspective boxes
  and aligned panoramas. Other pairs use samples concentrated inside the regions.
- Raised the default map cache limit from 128 to 256 MiB. Added `MapCache.for_views()`
  and retained a reusable subset during sequential scans under smaller budgets.
- Restricted multi-face cubemap box rasterization to conservative bounds.
- Closed polar caps at the panorama seam and omitted artificial border strokes in overlays.
- Converted NumPy scalars in projection, timestamp and annotation records for JSON export.

## 0.3.2 · 2026-11-18

- On Windows, `write_image(..., overwrite=True)` can again update a file held open by a reader that shares write access. The update happens in place when the reader blocks replacement.
- On POSIX filesystems without hard links, a failed exclusive copy now removes its partial output so the caller can retry.

## 0.3.1 · 2026-11-18

- A failed image encode now preserves the previous file and leaves a new filename unused.
- Cubemap outlines on 16-bit RGB and RGBA images now render as 8-bit RGB previews.
- Reverse conversion of a contiguous `uint8` cubemap cross now uses the optional Rust sampler.
- Fixed incorrect batch ray rotations observed under Linux ARM64 emulation with OpenBLAS.

## 0.3.0 · 2026-11-17

- Added an optional Rust sampler for contiguous `uint8` images in the standard view, preprocessing, and cubemap APIs.
- The optional Rust extension is built from the repository. It also provides `PreparedView` for reusing a single sampling plan across frames.
- The PyPI package continues to work with NumPy alone and uses NumPy for inputs outside the Rust sampler's supported formats.
- The Python source distribution omits the README gallery images, which remain available on GitHub.

## 0.2.0 · 2026-11-16

- Added `from_cubemap_cross()` to reconstruct a panorama and map boxes across cube faces and the panorama seam.
- Added `to_cubemap_cross()` to render all six oriented faces in one image.
- Improved installation, examples, and navigation in the README.
- Added reproducible perspective, seam-mapping, and cubemap figures with source credits.
- Added contribution and security reporting guidance, issue forms, and a pull request template.

## 0.1.0 · 2026-11-15

First public release on [PyPI](https://pypi.org/project/ray360/0.1.0/).

- Perspective extraction and full-sphere view coverage for stitched equirectangular arrays.
- Crop, resize, and letterbox transforms with inverse point and box mapping.
- Spherical regions with seam-aware polygons, approximate boxes, and rasterized membership.
- Conversion between equirectangular panoramas and six named cube faces, including adjacent-face filtering.
- Bounded coordinate-map caching and JSON-compatible geometry persistence.
- Optional Pillow image loading, saving, and outline overlays.
- Application-owned model and video decoder examples with opt-in real-media validation.

Requires Python 3.11 or newer. NumPy is the only required runtime dependency;
Pillow is available through the `image` extra. Sampled spherical IoU and NMS live
in `ray360.experimental` and are outside the supported root API.
