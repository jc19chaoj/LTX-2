# LTX-2 在 Linux aarch64 上的安装和运行指南

## 问题与解决

在 Linux aarch64（如 NVIDIA Jetson、部分 ARM 服务器）上，`torchcodec` 没有预编译 wheel，导致 `uv sync --frozen` 失败。

**已做的修改**：已将 `torchcodec` 设为 aarch64 平台上的可选依赖（该包在代码中未被实际使用，视频 I/O 使用 PyAV）。

## 安装环境

### 方式一：使用 uv（推荐）

```bash
cd /home/robin/agents/LTX-2
uv sync
source .venv/bin/activate
```

> 注意：首次运行 `uv sync` 可能需要较长时间（下载 PyTorch、构建部分包等），请耐心等待。

### 方式二：使用 Conda

如果你更习惯用 conda，可以创建环境后手动安装：

```bash
conda create -n ltx2 python=3.11 -y
conda activate ltx2
pip install torch torchvision torchaudio  # 需根据你的 CUDA 版本选择
cd /home/robin/agents/LTX-2
pip install -e packages/ltx-core
pip install -e packages/ltx-pipelines
# 如需训练功能，再安装：pip install -e packages/ltx-trainer
```

## 所需模型

你的 `~/models/LTX-2.3/` 中已有 `ltx-2.3-22b-distilled.safetensors`。

运行 **DistilledPipeline**（最快推理）还需下载：

1. **Spatial Upscaler**（必需）：
   - [ltx-2.3-spatial-upscaler-x2-1.0.safetensors](https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.0.safetensors)

2. **Gemma Text Encoder**（必需）：
   - 从 [google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) 下载完整模型到 `~/models/gemma-3-12b/` 或任意目录

## 运行推理

### DistilledPipeline（推荐，速度最快）

```bash
cd /home/robin/agents/LTX-2
source .venv/bin/activate

python -m ltx_pipelines.distilled \
    --distilled-checkpoint-path ~/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \
    --spatial-upsampler-path ~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ~/models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A beautiful sunset over the ocean, waves gently rolling" \
    --output-path output.mp4
```

### 两阶段文本/图生视频（更高质量）

需要额外下载 distilled LoRA：
- [ltx-2.3-22b-distilled-lora-384.safetensors](https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384.safetensors)

```bash
python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ~/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \
    --distilled-lora ~/models/LTX-2.3/ltx-2.3-22b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ~/models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A cat playing with a ball of yarn" \
    --output-path output.mp4
```

## 内存优化

22B 模型对显存要求较高。若 OOM，可尝试：

- `--quantization fp8-cast`：FP8 量化降低显存
- `--height 384 --width 384`：降低分辨率
- `--num-frames 49`：减少帧数
