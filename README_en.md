<div align="center">

# SmallVLM: A Small Vision Language Model Based on the LLaVA Paradigm

[中文](./README.md) | English

</div>

A small Vision Language Model (VLM) built on the [LLaVA](https://llava-vl.github.io/) paradigm that achieves image understanding and conversational capabilities on a **single consumer-grade GPU**. By connecting a frozen vision encoder to a frozen LLM via a trainable MLP projector, it uses a two-stage training pipeline: **Pretraining** → **Supervised Fine-Tuning (SFT)**.

## Architecture

```
Image → SigLIP-2 Vision Encoder → MLP Projector → Qwen3-0.6B LLM → Text Output
```

- **Vision Encoder**: SigLIP-2 Base (`siglip2-base-patch16-224`) — frozen during training
- **LLM**: Qwen3-0.6B (`Qwen3-0.6B`) — frozen during pretraining, LoRA-tuned during SFT
- **Projector**: 2-layer MLP with SiLU activation
  - Input: `vision_hidden_size × 4` (patches are merged 4→1)
  - Output: `llm_hidden_size`
  - Produces **49 visual tokens** per image (196 patches → grouped into 49)

## Dataset

Uses the [minimind-v_dataset](https://huggingface.co/datasets/jingyaogong/minimind-v_dataset).

### Original Sources

- **Chinese-LLaVA-Vision**: ~570K pretraining images from CC-3M and COCO 2014
- **llava-en-zh-300k**: 300K instruction-tuning samples + 150K images
- **LLaVA-SFT-665K**: 665K instruction-tuning samples

The dataset contains both Chinese and English data, with translations for better Chinese language support. Images are resized (pretrain at 128×128, SFT at 160×160) and reorganized.

**(pretrain_i2t.parquet) Pretraining dataset format:**

> Columns: `conversations` (json string), `image_bytes` (binary), `image_names` (string)
>
> `conversations` example:
> ```json
> [
>   {"role": "user", "content": "Provide a brief description of the given image.\n<image>"},
>   {"role": "assistant", "content": "Olive oil is a healthy ingredient to use freely."}
> ]
> ```
> `image_bytes`: `<image binary data>`

**(sft_i2t.parquet) Single-image instruction-tuning dataset format:**

> Columns: `conversations` (json string), `image_bytes` (binary), `image_names` (string)
>
> `conversations` example:
> ```json
> [
>   {"role": "user", "content": "What impact does the alarm clock's position have on sleep quality?<image>"},
>   {"role": "assistant", "content": "Place the digital alarm clock on the nightstand..."}
> ]
> ```
> `image_bytes`: `<image binary data>`

Note: The `sft_i2t.parquet` contains ~580K entries total, of which ~236K are image-to-text (i2t) conversations and ~346K are text-only (t2t) conversations, the latter used to preserve the model's base language capabilities.

Download: ([ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind-v_dataset) | [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind-v_dataset))

## Training Pipeline

### Stage 1: Pretrain (`pretrain.py`)

Aligns visual and textual modalities by training the MLP projector on image-text pairs.

- **Trainable**: Projector only (vision encoder & LLM frozen)
- **Data**: Image + single-turn QA pairs (Parquet format)
- **Loss**: Cross-entropy on answer tokens

### Stage 2: SFT (`sft.py`)

Fine-tunes on instruction-following data.

- **Trainable**: Projector + LLM with LoRA fine-tuning (attention & MLP layers)
- **LoRA config**: `r=8`, `alpha=16`, targets `q/k/v/o/gate/up/down` projections
- **Data**: Image + single-turn dialogues / text-only single-turn dialogues

## Quick Start

### 1. Prepare Data

Dataset should be in **Parquet** format with columns:
- `image_bytes`: raw image bytes (stored as list of bytes)
- `conversations`: JSON list of conversation turns, e.g.:
  ```json
  [
    {"role": "user", "content": "<image>\nWhat is in this image?"},
    {"role": "assistant", "content": "A cat sitting on a sofa."}
  ]
  ```

### 2. Configure Paths

Edit the paths in `pretrain.py` / `sft.py`:

```python
train_data_path = 'path/to/minimind-v_dataset/pretrain_train_i2t.parquet'
test_data_path  = 'path/to/minimind-v_dataset/pretrain_test_i2t.parquet'
llm_path        = 'path/to/Qwen3-0.6B'
vision_encoder_path = 'path/to/siglip2-base-patch16-224'
output_dir      = 'path/to/save/pretrain'
```

### 3. Run Pretrain

```bash
python pretrain.py
```

### 4. Run SFT

Update the projector checkpoint path in `sft.py`:

```python
project_layer_ckpt = "path/to/save/pretrain/ckpt/project_layer.pt"
```

Update the output directory:

```python
output_dir = 'path/to/save/sft'
```

Then run:

```bash
python sft.py
```

## Key Design Decisions

| Component | Detail |
|-----------|--------|
| Image token | `<image_pad>` × 49 (special placeholder in text) |
| Patch merging | 4 adjacent patches concatenated → hidden size × 4 |
| Vision encoder | Always frozen, `torch.no_grad()` |
| LLM (pretrain) | Fully frozen |
| LLM (SFT) | Frozen base + LoRA adapters |
| Precision | BF16 |
| Logging | SwanLab |

## Output Structure

```
path/to/save/
├── pretrain/
│   └── ckpt/
│       └── project_layer.pt     # Trained projector weights
└── sft/
    └── ckpt/
        ├── project_layer.pt     # Fine-tuned projector
        └── llm_lora/            # LoRA adapter weights
```

## Dependencies

- `transformers`
- `torch`
- `peft` (for LoRA in SFT)
- `pyarrow`
- `Pillow`
- `swanlab`
- `gradio` (visualization & interaction)

## Visualization & Interaction

A Gradio-based interactive interface is provided for testing both pretrain and SFT models online.

### Features

- **Dual Model Switching**: Freely switch between pretrain and SFT models
- **Multi-turn Dialogue**: Support multi-turn conversations on the same image
- **Configurable Generation**: Adjustable max length, temperature, top_k, etc.
- **Real-time Preview**: Upload an image and get model responses in real-time

### Usage

1. Ensure training is complete and weights are saved
2. Configure paths in `gradio_vlm_chat.py`:

```python
--llm_path "path/to/Qwen3-0.6B"
--vision_encoder_path "path/to/siglip2-base-patch16-224"
--pretrain_project_layer_path "path/to/save/pretrain/ckpt/project_layer.pt"
--sft_lora_path "path/to/save/sft/ckpt/llm_lora"
--sft_project_layer_path "path/to/save/sft/ckpt/project_layer.pt"
```

3. Launch the interface:

```bash
python gradio_vlm_chat.py
```

Default URL: `http://localhost:7891`

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--llm_path` | `path/to/Qwen3-0.6B` | LLM model path |
| `--vision_encoder_path` | `path/to/siglip2-base-patch16-224` | Vision encoder path |
| `--pretrain_model_path` | `""` | Full pretrain model directory (optional) |
| `--pretrain_project_layer_path` | `path/to/save/pretrain/ckpt/project_layer.pt` | Pretrain projector weights |
| `--sft_lora_path` | `path/to/save/sft/ckpt/llm_lora` | SFT LoRA weights path |
| `--sft_project_layer_path` | `path/to/save/sft/ckpt/project_layer.pt` | SFT projector weights |
| `--max_new_tokens` | `512` | Max generated tokens |
| `--temperature` | `0.0` | Sampling temperature (0.0 = greedy) |
| `--top_k` | `None` | top_k sampling |
| `--server_name` | `0.0.0.0` | Server bind address |
| `--server_port` | `7891` | Server port |

## 📌 Evaluation

| Image | Pretrain Model | SFT Model |
|-------|----------------|-----------|
| ![image1](eval_images/dog-and-woman-sft.png) | ![image1](eval_images/dog-and-woman-pretrain.png) | ![image1](eval_images/dog-and-woman-sft.png) |
| ![image2](eval_images/old-man-sft.png) | ![image2](eval_images/old-man-pretrain.png) | ![image2](eval_images/old-man-sft.png) |
| ![image3](eval_images/panda-sft.png) | ![image3](eval_images/panda-pretrain.png) | ![image3](eval_images/panda-sft.png) |
| ![image4](eval_images/rainbow-sft.png) | ![image4](eval_images/rainbow-pretrain.png) | ![image4](eval_images/rainbow-sft.png) |

Both models can identify the main subjects in images, but the pretrain model performs noticeably worse than the SFT model. The pretrain model can only describe images with minimal text, while the SFT model not only vividly and detailedly describes image content, but also benefits from SigLIP-2's powerful visual feature extraction capabilities, gaining grounding ability (distinguishing the relative positions of two objects).

## License

This project is for educational and research purposes.

## Acknowledgements

This project references code from the [minimind-v](https://github.com/jingyaogong/minimind-v?tab=readme-ov-file) project and the [llm-related](https://github.com/wyf3/llm_related) project.
