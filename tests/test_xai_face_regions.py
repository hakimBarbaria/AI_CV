import numpy as np
import pytest
from PIL import Image

from fer_ce.xai.face_regions import (
    REGIONS,
    FaceRegionExtractor,
    canonical_landmarks,
    draw_regions,
    label_map,
    order_landmarks,
    plausible_landmarks,
    region_masks,
)


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()


def test_masks_are_disjoint_and_non_empty():
    masks = region_masks(canonical_landmarks(224, 224), (224, 224))
    assert set(masks) == set(REGIONS)
    total = sum(m.astype(int) for m in masks.values())
    assert total.max() == 1
    for region, mask in masks.items():
        assert mask.sum() > 50, region


def test_vertical_order_of_regions():
    masks = region_masks(canonical_landmarks(224, 224), (224, 224))
    y = {r: centroid(m)[1] for r, m in masks.items()}
    assert y["forehead"] < y["eyebrows"] < y["eyes"] < y["nose"] < y["mouth"] < y["chin"]


def test_regions_follow_landmarks():
    points = np.array([[60, 80], [110, 80], [85, 110], [65, 140], [105, 140]], dtype=float)
    masks = region_masks(points, (224, 224))
    eye_x, eye_y = centroid(masks["eyes"])
    mouth_x, mouth_y = centroid(masks["mouth"])
    assert abs(eye_x - 85) < 3 and abs(eye_y - 80) < 4
    assert abs(mouth_x - 85) < 3 and abs(mouth_y - 140) < 6


def test_rotated_face_rotates_regions():
    points = canonical_landmarks(224, 224)
    center = np.array([112.0, 112.0])
    angle = np.deg2rad(20)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = (points - center) @ rot.T + center
    masks = region_masks(rotated, (224, 224))
    eyes = masks["eyes"]
    # each eye landmark lies inside the eye mask
    for x, y in rotated[:2]:
        assert eyes[int(y), int(x)]


def test_order_landmarks_sorts_left_right():
    points = np.array([[110, 80], [60, 80], [85, 110], [105, 140], [65, 140]], dtype=float)
    ordered = order_landmarks(points)
    assert ordered[0, 0] < ordered[1, 0] and ordered[3, 0] < ordered[4, 0]


def test_plausibility_check():
    good = canonical_landmarks(224, 224)
    assert plausible_landmarks(good, 224, 224)
    upside_down = good.copy()
    upside_down[:, 1] = 224 - upside_down[:, 1]
    assert not plausible_landmarks(upside_down, 224, 224)


def test_label_map_and_drawing():
    masks = region_masks(canonical_landmarks(224, 224), (224, 224))
    lmap = label_map(masks)
    assert lmap.shape == (224, 224) and lmap.min() == -1
    image = Image.new("RGB", (224, 224), (128, 128, 128))
    drawn = draw_regions(image, masks)
    assert drawn.size == (224, 224)


def test_extractor_canonical_backend():
    image = Image.new("RGB", (200, 160), (90, 90, 90))
    result = FaceRegionExtractor(backend="canonical")(image)
    assert result.source == "canonical"
    assert result.masks["mouth"].shape == (160, 200)


def test_extractor_auto_falls_back_without_detectors(monkeypatch):
    extractor = FaceRegionExtractor(backend="auto")

    def missing(_image):
        raise ImportError

    monkeypatch.setattr(extractor, "_mediapipe_landmarks", missing)
    monkeypatch.setattr(extractor, "_mtcnn_landmarks", lambda image: None)
    result = extractor(Image.new("RGB", (224, 224)))
    assert result.source == "canonical"


def test_extractor_uses_detector_landmarks(monkeypatch):
    extractor = FaceRegionExtractor(backend="mtcnn")
    points = np.array([[60, 80], [110, 80], [85, 110], [65, 140], [105, 140]], dtype=float)
    monkeypatch.setattr(extractor, "_mtcnn_landmarks", lambda image: points)
    result = extractor(Image.new("RGB", (224, 224)))
    assert result.source == "mtcnn"
    np.testing.assert_allclose(result.landmarks, points)


def test_unknown_backend():
    with pytest.raises(ValueError):
        FaceRegionExtractor(backend="dlib")
