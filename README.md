<div align="center">

# SmallVLM: 基于 LLaVA 范式的小型视觉语言模型


中文 | [English](./README_en.md)

</div>

基于 [LLaVA](https://llava-vl.github.io/) 范式构建的小型视觉语言模型（VLM），在**单张消费级GPU**即可实现图像理解与对话能力。通过可训练的 MLP 投影层连接冻结的视觉编码器与冻结的大语言模型，采用两阶段训练流程：**预训练** → **有监督微调（SFT）**。

## 模型架构

```
图像 → SigLIP-2 视觉编码器 → MLP 投影层 → Qwen3-0.6B 大语言模型 → 文本输出
```

- **视觉编码器**: SigLIP-2 Base (`siglip2-base-patch16-224`) — 训练期间冻结
- **大语言模型**: Qwen3-0.6B (`Qwen3-0.6B`) — 预训练阶段冻结，SFT 阶段使用 LoRA 微调
- **投影层**: 2 层 MLP + SiLU 激活函数
  - 输入维度: `vision_hidden_size × 4`（相邻 4 个 patch 合并）
  - 输出维度: `llm_hidden_size`
  - 每张图像产生 **49 个视觉 token**（196 个 patch → 合并为 49 个）
## 数据集
使用 [minimind-v_dataset](https://huggingface.co/datasets/jingyaogong/minimind-v_dataset) 数据集

### 原始来源

- Chinese-LLaVA-Vision：包含约57万张预训练图像，来自CC-3M和COCO 2014
- llava-en-zh-300k：包含300k条指令微调数据和15万张图像
- LLaVA-SFT-665K：包含665k条指令微调数据

其中部分为中文数据，部分为英文数据。问答内容经过翻译，对中文支持更友好，进一步经过整理并resize（pretrain分辨率128×128，sft分辨率160×160）。

(pretrain_i2t.parquet) 预训练数据集格式：

> 列名: conversations (json string), image_bytes (binary), image_names (string)
> conversations 示例:
>
>[
>  {"role": "user", "content": "提供给定图像的简要描述。\n<image>"},
> 
>   {"role": "assistant", "content": "橄榄油是自由使用的健康成分。"}
> ]
> 
> image_bytes: <图像二进制数据>

(sft_i2t.parquet) 单图指令微调数据集格式：

> 列名: conversations (json string), image_bytes (binary), image_names (string)
> 
> conversations 示例:
>
> [
>   {"role": "user", "content": "闹钟的位置对睡眠质量有什么影响？<image>"},
>
>   {"role": "assistant", "content": "把数字闹钟放在床头柜..."}
> ]
>
> image_bytes: <图像二进制数据>

注：sft_i2t.parquet 共约 58 万条数据，其中约 23.6 万条为含图对话（i2t），约 34.6 万条为纯文本对话（t2t），后者用于保持模型的基础语言能力。

数据集下载地址：([ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind-v_dataset) | [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind-v_dataset))

## 训练流程

### 第一阶段：预训练（`pretrain.py`）

通过在图文对上训练 MLP 投影层，实现视觉与文本模态的对齐。

- **可训练参数**: 仅投影层（视觉编码器 & 大语言模型冻结）
- **数据格式**: 图像 + 单轮问答对
- **损失函数**: 回答 token 的交叉熵损失

### 第二阶段：有监督微调（`sft.py`）

在指令跟随数据上进行微调。

- **可训练参数**: 投影层 + 大语言模型LoRA微调（注意力 & MLP 层）
- **LoRA 配置**: `r=8`, `alpha=16`, 作用于 `q/k/v/o/gate/up/down` 投影矩阵
- **数据格式**: 图像+单轮对话 / 纯文本单轮对话


## 快速开始

### 1. 准备数据

数据集需为 **Parquet** 格式，包含以下列：
- `image_bytes`: 原始图像字节（以 bytes 列表形式存储）
- `conversations`: JSON 格式的对话轮次列表，例如：
  ```json
  [
    {"role": "user", "content": "<image>\n这张图片里有什么？"},
    {"role": "assistant", "content": "一只猫坐在沙发上。"}
  ]
  ```

### 2. 配置路径

在 `pretrain.py` / `sft.py` 中修改路径：

```python
train_data_path = 'path/to/minimind-v_dataset/pretrain_train_i2t.parquet'
test_data_path  = 'path/to/minimind-v_dataset/pretrain_test_i2t.parquet'
llm_path        = 'path/to/Qwen3-0.6B'
vision_encoder_path = 'path/to/siglip2-base-patch16-224'
output_dir      = 'path/to/save/pretrain'
```

### 3. 运行预训练

```bash
python pretrain.py
```

### 4. 运行微调

在 `sft.py` 中更新投影层权重路径：

```python
project_layer_ckpt = "path/to/save/pretrain/ckpt/project_layer.pt"
```
修改保存路径：

```python
output_dir     = 'path/to/save/sft'
```

然后运行：

```bash
python sft.py
```

## 关键设计

| 组件 | 说明 |
|------|------|
| 图像占位符 | `<image_pad>` × 49 |
| Patch 合并 | 相邻 4 个 patch 拼接 → 隐藏维度 × 4 |
| 视觉编码器 | 始终冻结，使用 `torch.no_grad()` |
| 大语言模型（预训练） | 完全冻结 |
| 大语言模型（SFT） | 冻结基础权重 + LoRA 适配器 |
| 精度 | BF16 |
| 日志追踪 | SwanLab |

## 输出目录结构

```
path/to/save/
├── pretrain/
│   └── ckpt/
│       └── project_layer.pt     # 训练好的投影层权重
└── sft/
    └── ckpt/
        ├── project_layer.pt     # 微调后的投影层权重
        └── llm_lora/            # LoRA 适配器权重
```

## 依赖项

- `transformers`
- `torch`
- `peft`（SFT 阶段的 LoRA）
- `pyarrow`
- `Pillow`
- `swanlab`
- `gradio`（可视化交互）

## 可视化交互

项目提供了基于 Gradio 的可视化交互界面，支持预训练模型和微调模型的在线对话测试。

### 功能特性

- **双模型切换**: 支持在预训练（pretrain）和微调（SFT）模型之间自由切换
- **多轮对话**: 支持基于同一张图片进行多轮对话
- **生成参数配置**: 可调节最大生成长度、温度、top_k 等参数
- **实时预览**: 上传图片即可实时获取模型回复

### 使用方式

1. 确保已完成训练并保存好权重文件
2. 在 `gradio_vlm_chat.py` 中配置路径参数：

```python
--llm_path "path/to/Qwen3-0.6B"
--vision_encoder_path "path/to/siglip2-base-patch16-224"
--pretrain_project_layer_path "path/to/save/pretrain/ckpt/project_layer.pt"
--sft_lora_path "path/to/save/sft/ckpt/llm_lora"
--sft_project_layer_path "path/to/save/sft/ckpt/project_layer.pt"
```

3. 启动交互界面：

```bash
python gradio_vlm_chat.py
```

默认访问地址：`http://localhost:7891`

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--llm_path` | `path/to/Qwen3-0.6B` | 大语言模型路径 |
| `--vision_encoder_path` | `path/to/siglip2-base-patch16-224` | 视觉编码器路径 |
| `--pretrain_model_path` | `""` | 预训练完整模型目录（可选） |
| `--pretrain_project_layer_path` | `path/to/save/pretrain/ckpt/project_layer.pt` | 预训练投影层权重 |
| `--sft_lora_path` | `path/to/save/sft/ckpt/llm_lora` | SFT LoRA 权重路径 |
| `--sft_project_layer_path` | `path/to/save/sft/ckpt/project_layer.pt` | SFT 投影层权重 |
| `--max_new_tokens` | `512` | 最大生成 token 数 |
| `--temperature` | `0.0` | 采样温度（0.0 表示贪心） |
| `--top_k` | `None` | top_k 采样 |
| `--server_name` | `0.0.0.0` | 服务监听地址 |
| `--server_port` | `7891` | 服务端口 |

## 📌 评估
| 图像 | 预训练模型 | 微调模型 |
|------|------------|----------|
| ![image1](eval_images/小狗美女海边-Dog-Woman-Sea.jpg) | ![image1](eval_images/dog-and-woman-pretrain.png) | ![image1](eval_images/dog-and-woman-sft.png) |
| ![image1](eval_images/椅子老人看书-Chair-Elderly-Reading.jpg) | ![image1](eval_images/old-man-pretrain.png) | ![image1](eval_images/old-man-sft.png) |
| ![image1](eval_images/熊猫草地-Panda-Grassland.jpg) | ![image1](eval_images/panda-pretrain.png) | ![image1](eval_images/panda-sft.png) |
| ![image1](eval_images/彩虹瀑布-Rainbow-Falls.jpg) | ![image1](eval_images/rainbow-pretrain.png) | ![image1](eval_images/rainbow-sft.png) |


两个模型均能识别图像主体，但预训练模型的效果明显差于监督微调模型，预训练模型仅可用少量文字描述图片内容，监督微调模型不仅可以生动详细地描述图片内容，而且受益于SigLIP2强大的视觉特征提取能力，还具有了grouding能力（可以分清两个物体的相对位置关系）。
## 许可证

本项目仅供教育和研究用途。

## 致谢
本项目参考 [minimind-v](https://github.com/jingyaogong/minimind-v?tab=readme-ov-file)项目与 [llm-related](https://github.com/wyf3/llm_related)项目中的代码实现。