from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

NORMALIZATION = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "clip": (CLIP_MEAN, CLIP_STD),
}


def build_transforms(image_size, train, aug_cfg=None, normalize="imagenet"):
    mean, std = NORMALIZATION[normalize]
    resize = T.Resize((image_size, image_size))

    if not train:
        return T.Compose([resize, T.ToTensor(), T.Normalize(mean, std)])

    cfg = aug_cfg or {}
    ops = [resize]

    flip = cfg.get("horizontal_flip", 0)
    if flip > 0:
        ops.append(T.RandomHorizontalFlip(p=flip))

    rotation = cfg.get("rotation", 0)
    if rotation > 0:
        ops.append(T.RandomRotation(rotation))

    brightness = cfg.get("brightness", 0)
    contrast = cfg.get("contrast", 0)
    saturation = cfg.get("saturation", 0)
    if brightness or contrast or saturation:
        ops.append(
            T.ColorJitter(
                brightness=brightness, contrast=contrast, saturation=saturation
            )
        )

    ops += [T.ToTensor(), T.Normalize(mean, std)]

    erasing_prob = cfg.get("erasing_prob", 0)
    if erasing_prob > 0:
        scale = tuple(cfg.get("erasing_scale", [0.02, 0.1]))
        ops.append(T.RandomErasing(p=erasing_prob, scale=scale, value=0))

    return T.Compose(ops)
