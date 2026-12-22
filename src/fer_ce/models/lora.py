from pathlib import Path


def build_lora_config(lora_cfg):
    from peft import LoraConfig

    return LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )


def apply_lora(llm, lora_cfg, gradient_checkpointing=False):
    """Wrap `llm.model` with a trainable LoRA adapter (QLoRA if loaded in 4-bit)."""
    from peft import get_peft_model, prepare_model_for_kbit_training

    model = llm.model
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing
        )
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    llm.model = get_peft_model(model, build_lora_config(lora_cfg))
    return llm


def load_adapter(llm, adapter_path):
    from peft import PeftModel

    llm.model = PeftModel.from_pretrained(llm.model, str(Path(adapter_path)))
    llm.model.eval()
    return llm


def save_adapter(llm, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    llm.model.save_pretrained(str(path))


def restore_adapter(llm, path):
    """Load saved adapter weights into the live PEFT model (same adapter name)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(str(Path(path) / "adapter_model.safetensors"))
    set_peft_model_state_dict(llm.model, state)
    llm.model.eval()
    return llm
