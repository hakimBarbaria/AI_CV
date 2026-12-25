"""Facial region masks: forehead, eyebrows, eyes, nose, cheeks, mouth, chin.

All regions are drawn in a face-aligned frame built from 5 landmarks
(left eye, right eye, nose tip, left mouth corner, right mouth corner, in image
coordinates, "left" meaning the left side of the image). The same geometry is
therefore used whatever gives the landmarks:

- MediaPipe FaceMesh (5 points taken from the 468-point mesh), if installed;
- MTCNN from facenet-pytorch (already used by fer_ce.data.face_detection);
- canonical landmarks of a 224x224 crop made by scripts/prepare_data.py, when
  no face is detected (the crops are already centred on the face).

Frame: origin at the middle of the eyes, u along the eye line in units of the
inter-ocular distance, v perpendicular (pointing down) in units of the
eyes-to-mouth distance. Masks are disjoint: when two shapes overlap the pixel
goes to the region that comes first in PRIORITY.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image

REGIONS = ("forehead", "eyebrows", "eyes", "nose", "cheeks", "mouth", "chin")
PRIORITY = ("eyes", "eyebrows", "mouth", "nose", "cheeks", "chin", "forehead")

# Assumption: average landmark positions (fractions of width, height) in the
# 224x224 crops of FaceCropper (square box, margin 0.2). Only used as fallback.
CANONICAL_LANDMARKS = np.array(
    [[0.36, 0.42], [0.64, 0.42], [0.50, 0.56], [0.39, 0.70], [0.61, 0.70]],
    dtype=np.float64,
)

REGION_COLORS = {
    "forehead": (255, 179, 71),
    "eyebrows": (230, 57, 70),
    "eyes": (69, 123, 157),
    "nose": (168, 218, 220),
    "cheeks": (244, 162, 197),
    "mouth": (42, 157, 143),
    "chin": (155, 93, 229),
}

# MediaPipe FaceMesh indices: eye corners, nose tip, mouth corners.
_MP_EYE_A = (33, 133)
_MP_EYE_B = (362, 263)
_MP_NOSE = 1
_MP_MOUTH = (61, 291)


@dataclass
class FaceRegions:
    masks: dict  # region -> bool array (H, W)
    landmarks: np.ndarray  # (5, 2) pixel coordinates
    source: str  # "mediapipe", "mtcnn", "canonical" or "given"


def canonical_landmarks(width, height):
    return CANONICAL_LANDMARKS * np.array([width, height], dtype=np.float64)


def order_landmarks(points):
    """Sort eyes and mouth corners from image-left to image-right."""
    points = np.asarray(points, dtype=np.float64).reshape(5, 2)
    eyes = points[:2][np.argsort(points[:2, 0])]
    mouth = points[3:][np.argsort(points[3:, 0])]
    return np.vstack([eyes, points[2:3], mouth])


def plausible_landmarks(points, width, height):
    """Reject degenerate detections (eyes below the mouth, tiny faces...)."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return False
    eye_dist = np.linalg.norm(points[1] - points[0])
    eyes_y = points[:2, 1].mean()
    mouth_y = points[3:, 1].mean()
    return eye_dist > 0.08 * width and mouth_y > eyes_y and eye_dist < 1.5 * width


def _face_frame(landmarks):
    left_eye, right_eye, _, mouth_left, mouth_right = landmarks
    eye_center = (left_eye + right_eye) / 2
    mouth_center = (mouth_left + mouth_right) / 2
    eye_vec = right_eye - left_eye
    eye_dist = max(float(np.linalg.norm(eye_vec)), 1e-6)
    ux = eye_vec / eye_dist
    uy = np.array([-ux[1], ux[0]])
    height = float(np.dot(mouth_center - eye_center, uy))
    height = max(height, 0.5 * eye_dist)
    mouth_half = abs(float(np.dot(mouth_right - mouth_left, ux))) / (2 * eye_dist)
    return eye_center, ux, uy, eye_dist, height, mouth_half


def _shapes(mouth_half):
    """Region shapes in the face frame: (kind, cu, cv, ru, rv)."""
    mouth_ru = min(max(mouth_half + 0.15, 0.35), 0.75)
    return {
        "eyes": [("ellipse", -0.5, 0.0, 0.27, 0.16), ("ellipse", 0.5, 0.0, 0.27, 0.16)],
        "eyebrows": [
            ("ellipse", -0.5, -0.30, 0.34, 0.12),
            ("ellipse", 0.5, -0.30, 0.34, 0.12),
        ],
        "forehead": [("box", 0.0, -0.70, 0.95, 0.27)],
        "nose": [("box", 0.0, 0.43, 0.20, 0.32)],
        "cheeks": [
            ("ellipse", -0.62, 0.55, 0.26, 0.28),
            ("ellipse", 0.62, 0.55, 0.26, 0.28),
        ],
        "mouth": [("ellipse", 0.0, 1.0, mouth_ru, 0.25)],
        "chin": [("ellipse", 0.0, 1.45, 0.42, 0.20)],
    }


def region_masks(landmarks, size):
    """Disjoint boolean masks {region: (H, W)} for an image of size (H, W)."""
    height, width = size
    landmarks = order_landmarks(landmarks)
    center, ux, uy, eye_dist, face_h, mouth_half = _face_frame(landmarks)

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64) + 0.5
    dx, dy = xs - center[0], ys - center[1]
    u = (dx * ux[0] + dy * ux[1]) / eye_dist
    v = (dx * uy[0] + dy * uy[1]) / face_h

    raw = {}
    for region, shapes in _shapes(mouth_half).items():
        mask = np.zeros((height, width), dtype=bool)
        for kind, cu, cv, ru, rv in shapes:
            if kind == "ellipse":
                mask |= ((u - cu) / ru) ** 2 + ((v - cv) / rv) ** 2 <= 1.0
            else:
                mask |= (np.abs(u - cu) <= ru) & (np.abs(v - cv) <= rv)
        raw[region] = mask

    taken = np.zeros((height, width), dtype=bool)
    masks = {}
    for region in PRIORITY:
        masks[region] = raw[region] & ~taken
        taken |= masks[region]
    return {region: masks[region] for region in REGIONS}


def label_map(masks):
    """Int map with the index of the region in REGIONS, -1 for background."""
    first = next(iter(masks.values()))
    out = np.full(first.shape, -1, dtype=np.int64)
    for idx, region in enumerate(REGIONS):
        if region in masks:
            out[masks[region]] = idx
    return out


def draw_regions(image, masks, alpha=0.45):
    """Colour each region on top of the image (PIL in, PIL out)."""
    base = np.asarray(image.convert("RGB"), dtype=np.float64)
    first = next(iter(masks.values()))
    if base.shape[:2] != first.shape:
        base = np.asarray(
            image.convert("RGB").resize((first.shape[1], first.shape[0])), dtype=np.float64
        )
    out = base.copy()
    for region, mask in masks.items():
        color = np.array(REGION_COLORS.get(region, (255, 255, 255)), dtype=np.float64)
        out[mask] = (1 - alpha) * base[mask] + alpha * color
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


class FaceRegionExtractor:
    """Landmarks + region masks for one face image.

    backend: "auto" (mediapipe, then mtcnn, then canonical), "mediapipe",
    "mtcnn" or "canonical". Detectors are loaded lazily, so the canonical
    backend needs neither mediapipe nor facenet-pytorch.
    """

    def __init__(self, backend="auto", min_confidence=0.9, device=None):
        if backend not in ("auto", "mediapipe", "mtcnn", "canonical"):
            raise ValueError(f"Unknown backend {backend!r}")
        self.backend = backend
        self.min_confidence = min_confidence
        self.device = device
        self._mediapipe = None
        self._mtcnn = None

    def _order(self):
        if self.backend == "auto":
            return ("mediapipe", "mtcnn")
        if self.backend == "canonical":
            return ()
        return (self.backend,)

    def _mediapipe_landmarks(self, image):
        if self._mediapipe is None:
            import mediapipe as mp

            self._mediapipe = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1
            )
        array = np.asarray(image.convert("RGB"))
        result = self._mediapipe.process(array)
        if not result.multi_face_landmarks:
            return None
        width, height = image.size
        pts = result.multi_face_landmarks[0].landmark

        def xy(i):
            return np.array([pts[i].x * width, pts[i].y * height])

        eye_a = (xy(_MP_EYE_A[0]) + xy(_MP_EYE_A[1])) / 2
        eye_b = (xy(_MP_EYE_B[0]) + xy(_MP_EYE_B[1])) / 2
        return np.vstack([eye_a, eye_b, xy(_MP_NOSE), xy(_MP_MOUTH[0]), xy(_MP_MOUTH[1])])

    def _mtcnn_landmarks(self, image):
        if self._mtcnn is None:
            import torch
            from facenet_pytorch import MTCNN

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._mtcnn = MTCNN(keep_all=True, device=device)
        boxes, probs, points = self._mtcnn.detect(image.convert("RGB"), landmarks=True)
        if boxes is None:
            return None
        scores = [(b[2] - b[0]) * (b[3] - b[1]) * float(p) for b, p in zip(boxes, probs)]
        best = int(np.argmax(scores))
        if float(probs[best]) < self.min_confidence:
            return None
        return np.asarray(points[best], dtype=np.float64)

    def landmarks(self, image):
        """Return ((5, 2) landmarks, source)."""
        width, height = image.size
        for name in self._order():
            try:
                found = getattr(self, f"_{name}_landmarks")(image)
            except ImportError:
                if self.backend != "auto":
                    raise
                continue
            if found is not None and plausible_landmarks(found, width, height):
                return order_landmarks(found), name
        return canonical_landmarks(width, height), "canonical"

    def __call__(self, image, landmarks=None):
        width, height = image.size
        if landmarks is not None:
            points, source = order_landmarks(landmarks), "given"
        else:
            points, source = self.landmarks(image)
        return FaceRegions(region_masks(points, (height, width)), points, source)
