import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from fer_ce.xai.gradcam import (
    CLIPClassScorer,
    GradCAM,
    overlay_heatmap,
    resize_cam,
    swin_reshape,
    vit_reshape,
)


class QuadrantModel(nn.Module):
    """Class 0 looks at the top-left quadrant, class 1 at the bottom-right one."""

    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        nn.init.constant_(self.features.weight, 1.0 / 27)
        nn.init.zeros_(self.features.bias)
        self.act = nn.ReLU()

    def forward(self, x):
        f = self.act(self.features(x))
        h, w = f.shape[-2:]
        top_left = f[:, :, : h // 2, : w // 2].mean(dim=(1, 2, 3))
        bottom_right = f[:, :, h // 2 :, w // 2 :].mean(dim=(1, 2, 3))
        return torch.stack([top_left, bottom_right], dim=1)


def bright_patch(corner):
    x = torch.zeros(1, 3, 32, 32)
    if corner == "top_left":
        x[..., 2:14, 2:14] = 1.0
    else:
        x[..., 18:30, 18:30] = 1.0
    return x


@pytest.mark.parametrize("method", ["gradcam", "gradcam++"])
def test_cam_localises_the_evidence(method):
    model = QuadrantModel()
    with GradCAM(model, model.act, method=method) as cam:
        result = cam(bright_patch("top_left"), targets=0)
    heat = result.cams[0]
    assert heat.shape == (32, 32)
    assert 0.0 <= heat.min() and heat.max() <= 1.0 + 1e-6
    assert heat[:16, :16].mean() > heat[16:, 16:].mean()
    assert result.targets == [0]


def test_default_target_is_argmax():
    model = QuadrantModel()
    with GradCAM(model, model.act) as cam:
        result = cam(bright_patch("bottom_right"))
    assert result.targets == [1]
    assert 0.0 <= result.probs[0] <= 1.0


def test_batch_with_one_target_per_image():
    model = QuadrantModel()
    batch = torch.cat([bright_patch("top_left"), bright_patch("bottom_right")])
    with GradCAM(model, model.act) as cam:
        result = cam(batch, targets=[0, 1])
    assert result.cams.shape == (2, 32, 32)
    assert result.cams[1][16:, 16:].mean() > result.cams[1][:16, :16].mean()


def test_hooks_are_removed():
    model = QuadrantModel()
    cam = GradCAM(model, model.act)
    cam.close()
    assert len(model.act._forward_hooks) == 0


def test_vit_and_swin_reshape():
    tokens = torch.randn(2, 1 + 49, 8)
    assert vit_reshape(1)(tokens).shape == (2, 8, 7, 7)
    assert swin_reshape(torch.randn(2, 7, 7, 8)).shape == (2, 8, 7, 7)
    assert swin_reshape(torch.randn(2, 49, 8)).shape == (2, 8, 7, 7)
    with pytest.raises(ValueError):
        vit_reshape(0)(torch.randn(1, 50, 8))


def test_overlay_and_resize():
    image = Image.new("RGB", (64, 48), (100, 100, 100))
    cam = np.random.rand(32, 32).astype(np.float32)
    assert resize_cam(cam, (64, 48)).shape == (48, 64)
    assert overlay_heatmap(image, cam).size == (64, 48)


def test_clip_scorer_with_tiny_random_model():
    transformers = pytest.importorskip("transformers")
    config = transformers.CLIPConfig(
        text_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "vocab_size": 100},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                       "num_attention_heads": 2, "image_size": 32, "patch_size": 8},
        projection_dim=8,
    )
    clip = transformers.CLIPModel(config).eval()
    scorer = CLIPClassScorer(clip, torch.randn(14, 8))
    with GradCAM(scorer, scorer.target_layer, vit_reshape(1)) as cam:
        result = cam(torch.randn(2, 3, 32, 32), targets=[3, 5])
    assert result.cams.shape == (2, 32, 32)
    assert result.targets == [3, 5]


@pytest.mark.parametrize(
    "timm_name, size",
    [("resnet18", 64), ("vit_tiny_patch16_224", 64), ("swin_tiny_patch4_window7_224", 224)],
)
def test_baseline_cam_on_timm_models(timm_name, size):
    timm = pytest.importorskip("timm")
    from fer_ce.xai.gradcam import baseline_cam

    kwargs = {} if timm_name.startswith("swin") else {"img_size": size} if "vit" in timm_name else {}
    model = timm.create_model(timm_name, pretrained=False, num_classes=14, **kwargs).eval()
    if timm_name.startswith("resnet"):
        timm_name = "resnet18"
    with baseline_cam(model, timm_name) as cam:
        result = cam(torch.randn(1, 3, size, size), targets=2)
    assert result.cams.shape == (1, size, size)
    assert np.isfinite(result.cams).all()
