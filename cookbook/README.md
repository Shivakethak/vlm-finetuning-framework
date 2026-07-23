# Multimodal VLM & Small Language Model Fine-Tuning & Edge Framework

A comprehensive framework for Supervised Fine-Tuning (SFT), Reinforcement Learning (GRPO), and Edge Deployment of Vision-Language Models (VLMs) and Small Language Models (SLMs).

## 📌 Overview

This project provides an end-to-end implementation for fine-tuning small, efficient vision and language models (e.g., VLM 1.6B/450M models) on specialized tasks such as handwritten formula OCR, satellite image visual Q&A, and structured document extraction. It includes memory-optimized training pipelines using Parameter-Efficient Fine-Tuning (LoRA/QLoRA), step-by-step reasoning alignment via Group Relative Policy Optimization (GRPO), and multi-platform quantization for edge inference on WebGPU, Apple Silicon, and mobile devices.

---

## 🚀 Key Features

* **Supervised Fine-Tuning (SFT)**: Parameter-efficient fine-tuning (LoRA/QLoRA) using Unsloth and Hugging Face TRL for 2x faster training and reduced GPU VRAM consumption.
* **Reinforcement Learning for Reasoning (GRPO)**: Group Relative Policy Optimization with rule-based reward functions to train models in chain-of-thought mathematical and logical reasoning.
* **Continued Pre-Training (CPT)**: Domain adaptation for specialized technical domain text completion and multi-language translation.
* **Edge & On-Device Deployment**: Model quantization (GGUF, ONNX) for low-latency local execution on WebGPU, Apple Silicon (MLX), and mobile SDKs.
* **Practical Application Suite**: Includes functional examples for Satellite Image VQA/Grounding, PDF Invoice Parsing, and Browser WebGPU AI.

---

## 🛠️ Tech Stack & Dependencies

* **Core ML & Deep Learning**: PyTorch, Hugging Face (`transformers`, `trl`, `peft`, `datasets`), Unsloth.
* **Optimization & Kernels**: LoRA / QLoRA, BitsAndBytes, FlashAttention, Triton.
* **Quantization & Export**: GGUF, ONNX, WebGPU, MLX.
* **Execution Environments**: Python 3.10+, Jupyter Notebooks, Modal (Serverless GPU cloud).

---

## 📁 Repository Structure

```
├── finetuning/
│   ├── notebooks/
│   │   ├── sft_for_vision_language_model.ipynb    # SFT pipeline for Vision-Language Models (LaTeX OCR)
│   │   ├── sft_with_unsloth.ipynb                 # Memory-efficient text SFT with LoRA
│   │   ├── sft_with_trl.ipynb                     # SFT using Hugging Face TRL library
│   │   ├── grpo_with_unsloth.ipynb                # GRPO reinforcement learning for reasoning
│   │   ├── grpo_for_verifiable_tasks.ipynb        # Rule-reward GRPO on verifiable tasks
│   │   ├── cpt_translation_with_unsloth.ipynb     # Continued Pre-Training for translation
│   │   └── cpt_text_completion_with_unsloth.ipynb # CPT for domain text completion
│   └── scripts/
│       └── unsloth-sft-lfm2.5.py                  # Standalone SFT execution script
├── examples/
│   ├── satellite-vlm/                             # Satellite image VQA, grounding & captioning
│   ├── invoice-parser/                            # PDF invoice payment field extractor
│   ├── vl-webgpu-demo/                            # Real-time WebGPU browser vision model demo
│   └── ...                                        # Additional edge and application examples
└── README.md
```

---

## 💡 Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone <your-repository-url>
cd cookbook
pip install -r requirements.txt
```

### 2. Fine-Tuning a Vision-Language Model
Launch Jupyter Notebook to run SFT on custom image-text datasets:
```bash
jupyter notebook finetuning/notebooks/sft_for_vision_language_model.ipynb
```

---

## 📊 Results & Benchmarks

* **Memory Efficiency**: Reduced VRAM overhead by over 50% using 4-bit QLoRA and Unsloth memory patching.
* **Training Acceleration**: Achieved 2x faster epoch throughput compared to standard FP16 full fine-tuning.
