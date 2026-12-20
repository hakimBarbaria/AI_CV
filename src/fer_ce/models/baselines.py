import timm


def build_baseline(timm_name, num_classes, pretrained=True, dropout=0.0):
    return timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_gradcam_target_layer(model, timm_name):
    if timm_name.startswith("resnet"):
        return model.layer4[-1]
    if timm_name.startswith("vit"):
        return model.blocks[-1].norm1
    if timm_name.startswith("swin"):
        return model.layers[-1].blocks[-1].norm1
    raise ValueError(timm_name)
