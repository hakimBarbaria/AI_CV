import torch
from transformers import CLIPModel, CLIPProcessor


class CLIPZeroShot:
    """Zero-shot CLIP reference: image vs. one text prompt per class."""

    def __init__(self, model_name, class_names, template="a photo of a person with a {} facial expression", device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.class_names = list(class_names)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        prompts = [template.format(c.lower()) for c in self.class_names]
        with torch.no_grad():
            tokens = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            text = self.model.get_text_features(**tokens)
            if not torch.is_tensor(text):
                text = text.pooler_output
        self.text = text / text.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def predict(self, images):
        pixels = self.processor(images=list(images), return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**pixels)
        if not torch.is_tensor(feats):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
        idx = (feats @ self.text.T).argmax(dim=1).tolist()
        return [self.class_names[i] for i in idx]
