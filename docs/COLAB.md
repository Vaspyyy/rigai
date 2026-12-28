# Running Heavy RigAI Training Runs on Google Colab (AI Ultra)

Your Google AI Ultra subscription includes **2,000 Colab GPU compute units/month** (with 90-day rollover) and 24-hour background execution via [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli).

Because `rigc` is a **~418 KB static zero-libc x86-64 ELF**, you can upload `rigc` straight to any Colab Linux A100/H100/L4 VM and run **0.2 ms RLVR verification** directly on the Colab CPU alongside GPU training.

For paired SFT and RLVR speed measurements on a single Colab GPU, see [RigTrain](RIGTRAIN.md).

## One-Time Setup

```bash
uv tool install google-colab-cli
colab new -s rigai-train --gpu a100 --high-mem
colab drivemount -s rigai-train
```

## Run SFT or PocketRL / GRPO-RLVR on Colab A100/H100

```bash
# Upload repo scripts, verified corpus, and static rigc binary
colab upload -s rigai-train ~/Projekte/rigc/build/rigc /content/rigc
colab upload -s rigai-train ~/Projekte/rigc/std /content/std
colab upload -s rigai-train data/rig_sft_v1.jsonl /content/rig_sft_v1.jsonl
colab upload -s rigai-train scripts/train_sft.py /content/train_sft.py
colab upload -s rigai-train scripts/train_rlvr.py /content/train_rlvr.py
colab upload -s rigai-train src /content/src

# Make rigc executable & install training deps on the Colab VM
colab ssh -s rigai-train -- "chmod +x /content/rigc && uv pip install --system torch transformers peft bitsandbytes accelerate safetensors sentencepiece"

# Run full-weight Muon SFT or 3B/7B distillation on A100 80GB
colab ssh -s rigai-train -- "RIGC_BIN=/content/rigc PYTHONPATH=/content/src python3 /content/train_sft.py \
  --base-model Qwen/Qwen2.5-Coder-3B-Instruct \
  --dataset /content/rig_sft_v1.jsonl \
  --out-dir /content/drive/MyDrive/rigai/rai_nano_3b_sft \
  --slug rai-nano-3b-sft \
  --mode full-muon --epochs 3 --lr 1e-4 --skip-export"

# Download merged checkpoint back to workstation for COMPACT vocab pruning, GGUF quantization, and RTX 3070 eval
colab download -s rigai-train /content/drive/MyDrive/rigai/rai_nano_3b_sft/merged_hf checkpoints/rai_nano_3b_sft_colab/merged_hf
colab stop -s rigai-train
```
