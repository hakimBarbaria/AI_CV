# FER-CE: Vision-LLM for Compound Facial Expression Recognition

Team: Hakim, Idriss, Azer

## Overview
Compound emotion classification (RAF-CE, 14 classes) with vision-only
baselines and Vision-LLMs, plus XAI and textual explanations.

## Setup
pip install -r requirements.txt

## Data
See data/README.md (download RAF-CE, then run data/prepare_data.py)

## Run
- Baselines:    python baselines/train_resnet.py
- Vision-LLM:   python vision_llm/blip2_lora.py
- XAI:          python xai/gradcam.py
- Demo:         streamlit run app/streamlit_app.py

## Results
| Model | Type | Accuracy | F1 macro |
|-------|------|----------|----------|
| ResNet | Vision-only | | |
| ViT | Vision-only | | |
| Swin | Vision-only | | |
| BLIP-2 (LoRA) | Vision-LLM | | |
| LLaVA / Qwen-VL | Vision-LLM | | |

## Team contributions
- Hakim: data + baselines
- Idriss: Vision-LLM
- Azer: XAI + evaluation + demo