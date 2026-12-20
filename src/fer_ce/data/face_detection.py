import torch
from facenet_pytorch import MTCNN
from PIL import Image


class FaceCropper:
    def __init__(self, image_size=224, margin=0.2, min_confidence=0.9, device=None):
        self.image_size = image_size
        self.margin = margin
        self.min_confidence = min_confidence
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = MTCNN(keep_all=True, device=self.device)

    def _resize(self, image):
        return image.resize((self.image_size, self.image_size), Image.BICUBIC)

    def _square_box(self, box, width, height):
        x1, y1, x2, y2 = box
        side = max(x2 - x1, y2 - y1) * (1 + self.margin)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        left = max(0, cx - side / 2)
        top = max(0, cy - side / 2)
        right = min(width, cx + side / 2)
        bottom = min(height, cy + side / 2)
        return int(left), int(top), int(right), int(bottom)

    def crop(self, image):
        image = image.convert("RGB")
        boxes, probs = self.detector.detect(image)
        if boxes is None:
            return self._resize(image), False
        scores = [
            (b[2] - b[0]) * (b[3] - b[1]) * float(p)
            for b, p in zip(boxes, probs)
        ]
        best = max(range(len(boxes)), key=lambda i: scores[i])
        if float(probs[best]) < self.min_confidence:
            return self._resize(image), False
        box = self._square_box(boxes[best], *image.size)
        return self._resize(image.crop(box)), True
