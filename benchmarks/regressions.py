"""Reproduce the six geometry and throughput checks using a local panorama."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ray360 import (
    Box2D,
    Equirectangular,
    MapCache,
    Panorama,
    Perspective,
    ProjectionMap,
    SphericalRegion,
    ViewTransform,
    coverage_views,
    from_cubemap_cross,
    to_cubemap_cross,
)
from ray360.experimental import spherical_iou
from ray360.image import overlay, read_panorama


def preprocessing(panorama, repeats):
    cache = MapCache()
    targets = coverage_views()
    for target in targets:
        cache.get(panorama.projection, target)
    runs = []
    for _ in range(repeats):
        extraction = padding = 0.0
        for target in targets:
            start = perf_counter()
            view = panorama.view(target, cache=cache)
            middle = perf_counter()
            padded = view.letterbox(640, 640)
            end = perf_counter()
            extraction += (middle - start) * 1000
            padding += (end - middle) * 1000
            assert np.array_equal(view.image, padded.image)
            assert view.provenance() == padded.provenance()
        runs.append([extraction, padding, extraction + padding])
    return dict(
        zip(("extract_ms", "padding_ms", "total_ms"), np.median(runs, axis=0).tolist(), strict=True)
    )


def maps(source):
    cache = MapCache()
    targets = coverage_views(1024, 1024)
    passes = []
    with patch.object(ProjectionMap, "build", wraps=ProjectionMap.build) as builds:
        for _ in range(2):
            builds.reset_mock()
            start = perf_counter()
            for target in targets:
                cache.get(source, target)
            passes.append({"ms": (perf_counter() - start) * 1000, "builds": builds.call_count})
    return {"budget": cache.max_bytes, "bytes": cache.nbytes, "passes": passes}


def cubemap(panorama, repeats):
    cross = to_cubemap_cross(panorama, 256, cache=None)
    target = Equirectangular(1024, 512)
    boxes = [(250, 300, 260, 340), (504, 290, 540, 320), (740, 330, 784, 349)]
    results = {}
    for count in (0, 1, 3):
        times = []
        for _ in range(repeats + 1):
            start = perf_counter()
            pixels, groups = from_cubemap_cross(cross, target, boxes=boxes[:count])
            times.append((perf_counter() - start) * 1000)
        digest = hashlib.sha256(pixels.tobytes())
        for group in groups:
            for polygon in group:
                digest.update(polygon.vertices.tobytes())
        results[str(count)] = {"ms": median(times[1:]), "sha256": digest.hexdigest()}
    return results


def overlap():
    view = Perspective(640, 640)

    def area(x1, y1, x2, y2):
        # Analytic solid angle of an off-axis rectangle on the focal plane.
        def primitive(x, y):
            u, v = (x - 320) / 320, (y - 320) / 320
            return np.arctan2(u * v, np.sqrt(1 + u * u + v * v))

        return primitive(x1, y1) + primitive(x2, y2) - primitive(x1, y2) - primitive(x2, y1)

    results = {}
    for dx in (0, 2, 4):
        errors = []
        start = perf_counter()
        for x in range(16, 640, 32):
            for y in range(16, 640, 32):
                a = SphericalRegion(Box2D(x - 4, y - 4, x + 4, y + 4, score=0.9), view)
                b = SphericalRegion(Box2D(x - 4 + dx, y - 4, x + 4 + dx, y + 4, score=0.8), view)
                expected = area(x - 4 + dx, y - 4, x + 4, y + 4) / area(
                    x - 4, y - 4, x + 4 + dx, y + 4
                )
                value = spherical_iou(a, b)
                errors.append((abs(expected - value), (expected > 0.5) != (value > 0.5)))
        results[str(dx)] = {
            "wrong": int(sum(e[1] for e in errors)),
            "max_error": float(max(e[0] for e in errors)),
            "ms": (perf_counter() - start) * 1000,
        }
    return results


def polar():
    target = Equirectangular(360, 180)
    counts = []
    for pitch, y in [(90, 12), (-90, 168)]:
        region = SphericalRegion(Box2D(20, 20, 180, 180), Perspective(200, 200, pitch=pitch))
        assert region.rasterize(target)[y].all()
        image = overlay(np.zeros((180, 360, 3), np.uint8), [region], projection=target)
        counts.append(int(np.count_nonzero(image[y, :, 0])))
    return counts


def persistence():
    source = Equirectangular(40, 20)
    view = Perspective(20, 20)
    records = [
        ViewTransform(source, Perspective(20, 20, yaw=np.float32(10))).to_dict(),
        Panorama(np.zeros((20, 40)), timestamp=np.float32(1.5)).view(view).provenance(),
        Box2D(0, 0, 12, 11, label=np.int64(42)).to_dict(),
        SphericalRegion(Box2D(2, 3, 7, 9), Perspective(20, 20, hfov=np.float32(90))).to_dict(),
    ]
    failures = 0
    for record in records:
        try:
            json.dumps(record, allow_nan=False)
        except TypeError:
            failures += 1
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path(".test-data/panorama/examplepano.jpg"))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    panorama = read_panorama(args.image)
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source": panorama.projection.size,
        "iterations": args.iterations,
        "preprocess": preprocessing(panorama, args.iterations),
        "maps": maps(panorama.projection),
        "cubemap": cubemap(panorama, args.iterations),
        "overlap": overlap(),
        "polar_strokes": polar(),
        "json_failures": persistence(),
    }
    data = json.dumps(report, indent=2)
    print(data)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
