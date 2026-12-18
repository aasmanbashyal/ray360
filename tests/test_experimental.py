import numpy as np
import pytest

from ray360 import Box2D, Equirectangular, Perspective, SphericalRegion
from ray360.experimental import spherical_iou, spherical_nms
from ray360.geometry import lonlat_to_rays


def test_distinct_overlapping_views_merge_a_shared_seam_object():
    corners = lonlat_to_rays([[172, -10], [188, -10], [188, 10], [172, 10]])
    regions = []
    for yaw, score in [(165, 0.9), (195, 0.7)]:
        projection = Perspective(200, 160, yaw=yaw, hfov=90)
        xy, valid = projection.project(corners)
        assert valid.all()
        lo, hi = xy.min(0), xy.max(0)
        regions.append(SphericalRegion(Box2D(*lo, *hi, label="object", score=score), projection))
    assert regions[0].projection != regions[1].projection
    assert spherical_iou(*regions, samples=65536) > 0.75
    assert spherical_nms(regions, 0.5)[0] is regions[0]
    assert len(spherical_nms(regions, 0.5)) == 1
    other = SphericalRegion(
        Box2D(*regions[1].box.xyxy, label="other", score=0.8), regions[1].projection
    )
    assert len(spherical_nms([*regions, other], 0.5)) == 2


def test_overlap_against_analytic_solid_angle_and_tiny_objects():
    projection = Equirectangular(360, 180)
    a = SphericalRegion(Box2D(170, 70, 190, 110), projection)
    b = SphericalRegion(Box2D(180, 70, 200, 110), projection)
    assert spherical_iou(a, b, samples=131072) == pytest.approx(1 / 3, abs=0.01)
    tiny = SphericalRegion(Box2D(180, 90, 180.000001, 90.000001), projection)
    assert spherical_iou(tiny, tiny, samples=128) == 1
    assert len(spherical_nms([tiny, tiny], samples=128)) == 1
    with pytest.raises(ValueError):
        spherical_nms([], threshold=np.nan)


@pytest.mark.parametrize("dx,expected", [(0, 1.0), (2, 0.6), (4, 1 / 3), (8, 0)])
def test_small_detections_do_not_depend_on_sample_placement(dx, expected):
    view = Perspective(640, 640, yaw=180, pitch=83, roll=36)
    for y in (12, 204, 236):
        a = SphericalRegion(Box2D(12, y, 20, y + 8, score=0.9), view)
        b = SphericalRegion(Box2D(12 + dx, y, 20 + dx, y + 8, score=0.8), view)
        # Over these small boxes, spherical and planar ratios differ by <0.0001.
        assert spherical_iou(a, b, samples=1) == pytest.approx(expected, abs=0.0001)
        assert spherical_iou(a, b) == pytest.approx(spherical_iou(b, a), abs=1e-10)
        assert spherical_nms([b, a]) == ([a] if expected > 0.5 else [a, b])
        if dx == 8:
            assert spherical_iou(a, b) == spherical_iou(b, a) == 0
            assert spherical_nms([a, b], threshold=0) == [a, b]


def test_cube_face_areas_and_rotated_box_inclusion():
    a = SphericalRegion(Box2D(0, 0, 100, 100), Perspective(100, 100))
    b = SphericalRegion(Box2D(0, 0, 100, 100), Perspective(100, 100, yaw=180))
    c = SphericalRegion(Box2D(25, 25, 75, 75), Perspective(100, 100, roll=45))
    assert spherical_iou(a, b) == 0
    # Cube face solid angle is 2*pi/3, inner square has half-side 0.5 at unit depth.
    ratio = 4 * np.arctan(0.25 / np.sqrt(1.5)) / (2 * np.pi / 3)
    assert spherical_iou(a, c) == pytest.approx(ratio)
    assert spherical_iou(c, a) == pytest.approx(ratio)
    assert len(spherical_nms([a, a], threshold=1)) == 2
    with pytest.raises(ValueError):
        spherical_iou(a, a, samples=0)


def test_seam_overlap_and_local_quadrature():
    p = Equirectangular(360, 180)
    a = SphericalRegion(Box2D(350, 70, 370, 110), p)
    b = SphericalRegion(Box2D(0, 70, 20, 110), p)
    assert spherical_iou(a, b, samples=1) == pytest.approx(1 / 3)
    tiny = SphericalRegion(Box2D(319, 319, 321, 321), Perspective(640, 640, yaw=180))
    assert 0 < spherical_iou(a, tiny, samples=32) < 0.001
    assert spherical_iou(a, tiny) == pytest.approx(spherical_iou(tiny, a))
    rotated = SphericalRegion(Box2D(170, 70, 190, 110), Equirectangular(360, 180, yaw=180))
    assert spherical_iou(a, rotated, samples=256) == pytest.approx(1)
