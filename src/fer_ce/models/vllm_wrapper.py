import torch

from fer_ce.models.label_parser import parse_response

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _dtype_kwarg():
    import transformers
    from packaging.version import Version

    return "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"


def _load_model_class(kind):
    import transformers

    if kind == "blip2":
        return transformers.Blip2ForConditionalGeneration
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        if hasattr(transformers, name):
            return getattr(transformers, name)
    raise ImportError("transformers is too old: no image-text-to-text auto class")


class VisionLLM:
    """Common interface over BLIP-2, LLaVA and Qwen-VL.

    `predict(images, prompt)` returns one dict per image with the parsed
    `label`, the `explanation` and the `raw` generated text.
    """

    def __init__(
        self,
        model_name,
        kind="auto",
        load_in_4bit=False,
        dtype="float16",
        device=None,
        max_new_tokens=96,
        processor_kwargs=None,
    ):
        from transformers import AutoProcessor

        self.model_name = model_name
        self.kind = kind
        self.max_new_tokens = max_new_tokens
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch_dtype = DTYPES[dtype] if self.device.type == "cuda" else torch.float32

        kwargs = {_dtype_kwarg(): torch_dtype}
        if load_in_4bit:
            if self.device.type != "cuda":
                raise RuntimeError("4-bit loading needs a CUDA GPU")
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            kwargs["device_map"] = {"": 0}

        self.processor = AutoProcessor.from_pretrained(
            model_name, **(processor_kwargs or {})
        )
        self.model = _load_model_class(kind).from_pretrained(model_name, **kwargs)
        if not load_in_4bit:
            self.model.to(self.device)
        self.model.eval()
        self.is_chat = bool(getattr(self.processor, "chat_template", None))

    @property
    def tokenizer(self):
        return getattr(self.processor, "tokenizer", self.processor)

    def format_prompt(self, prompt, answer=None):
        """Text fed to the processor; `answer` is appended for training."""
        if self.is_chat:
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": prompt}],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
        else:
            text = f"Question: {prompt} Answer:"
        if answer is not None:
            eos = self.tokenizer.eos_token or ""
            text = f"{text} {answer}{eos}" if not self.is_chat else f"{text}{answer}{eos}"
        return text

    def _inputs(self, images, texts):
        inputs = self.processor(
            images=images, text=texts, return_tensors="pt", padding=True
        )
        for key in ("batch_num_images",):  # emitted by some processors, rejected by generate()
            inputs.pop(key, None)
        inputs = inputs.to(self.device)
        dtype = next(self.model.parameters()).dtype
        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        return inputs

    @torch.no_grad()
    def generate(self, images, prompt, max_new_tokens=None):
        self.tokenizer.padding_side = "left"
        self.model.eval()
        text = self.format_prompt(prompt)
        inputs = self._inputs(list(images), [text] * len(images))
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False,
        )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(new_tokens, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def predict(self, images, prompt, class_names=None):
        results = []
        for raw in self.generate(images, prompt):
            label, explanation = parse_response(raw, class_names)
            results.append({"label": label, "explanation": explanation, "raw": raw})
        return results

    def training_batch(self, images, prompt, answers):
        """Tokenised batch with the loss restricted to the answer tokens."""
        self.tokenizer.padding_side = "right"
        prompt_text = self.format_prompt(prompt)
        prompt_len = self._inputs([images[0]], [prompt_text])["input_ids"].shape[1]
        texts = [self.format_prompt(prompt, a) for a in answers]
        inputs = self._inputs(list(images), texts)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        labels[:, :prompt_len] = -100
        inputs["labels"] = labels
        return inputs
