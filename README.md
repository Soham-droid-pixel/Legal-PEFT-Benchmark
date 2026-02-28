# Legal LoRA Benchmarking

Fine-tuning benchmark comparing **QLoRA** (4-bit NF4) and **full-precision LoRA** (bfloat16) on a legal text dataset, running entirely on a consumer laptop GPU.

---

## Overview

| | Base Model | QLoRA (4-bit NF4) | LoRA (bf16) |
|---|---|---|---|
| **Peak VRAM** | 2.102 GB | 2.158 GB | 2.537 GB |
| **Train Time** | — | ~84.6 min | ~33.0 min |
| **Trainable Params** | — | 6.3M / 1.1B (0.57%) | 6.3M / 1.1B (0.57%) |
| **Final Loss** | — | 1.138 | 1.124 |

---

## Environment

| Property | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| Total VRAM | 6.0 GB |
| CUDA | 12.4 |
| PyTorch | 2.6.0+cu124 |
| Compute dtype | `torch.bfloat16` |
| OS | Windows 11 |

---

## Model & Dataset

| Property | Value |
|---|---|
| **Base model** | [`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| **Parameters** | 1.1 B |
| **Dataset** | [`coastalcph/lex_glue`](https://huggingface.co/datasets/coastalcph/lex_glue) — `scotus` config |
| **Train samples** | 4 000 (streamed — nothing written to disk) |
| **Max sequence length** | 512 tokens |
| **Benchmark prompt** | *"Summarize the key legal issue in a property dispute case."* |

---

## Training Configuration

```
Epochs                    : 1
Per-device batch size     : 1
Gradient accumulation     : 16  ?  effective batch = 16
Optimizer                 : paged_adamw_32bit
Learning rate             : 2e-4
LR scheduler              : cosine
Warmup steps              : 8
Max grad norm             : 0.3
Mixed precision           : bfloat16
Gradient checkpointing    : enabled
```

### LoRA Adapter Config (shared)

```
Rank (r)          : 8
LoRA alpha        : 16
Dropout           : 0.05
Bias              : none
Target modules    : q_proj, k_proj, v_proj, o_proj,
                    gate_proj, up_proj, down_proj
```

### QLoRA Extra Config

```
Quantization      : 4-bit NF4
Double quant      : True
```

---

## Results

### Training Loss

| Step | QLoRA Loss | LoRA Loss |
|------|-----------|-----------|
| 50   | 1.3132    | 1.2915    |
| 100  | 1.1600    | 1.1452    |
| 150  | 1.1489    | 1.1344    |
| 200  | 1.1365    | 1.1228    |
| 250  | 1.1382    | 1.1236    |

Both methods converge to roughly the same loss (~1.12–1.14), with LoRA finishing slightly lower. The sharp drop between step 50 and 100 is consistent across both runs.

### VRAM Usage

```
Base inference   :  2.102 GB
QLoRA training   :  2.158 GB  (+0.056 GB vs base)
LoRA  training   :  2.537 GB  (+0.435 GB vs base)
```

QLoRA uses **~380 MB less VRAM** than full-precision LoRA — a direct result of 4-bit weight quantization.

### Training Speed

```
QLoRA  : 5 073.72 s  (~84.6 min)
LoRA   : 1 977.26 s  (~33.0 min)
```

LoRA trains **~2.56× faster** than QLoRA. The overhead comes from the dequantization step required at every forward/backward pass in QLoRA.

---

## Inference Samples

**Prompt:** *"Summarize the key legal issue in a property dispute case."*

---

**Base Model** (no fine-tuning)

> The key legal issue in a property dispute case is whether the defendant has acquired ownership rights over the disputed property through fraud or deception by the plaintiff. The plaintiff must prove that the defendant intentionally misled them into believing that they had purchased the property from another party when in fact they were not the true owner...

---

**QLoRA** (after fine-tuning on SCOTUS opinions)

> Analyze and Summarize the Key Legal Issue in the following court opinion excerpt:
> 340 U.S. 297 — UNITED STATES v. BROWN et al. No. 13. Argued Dec. 10, 1950. Decided Feb. 24, 1951...

---

**LoRA** (after fine-tuning on SCOTUS opinions)

> Analyze and summarize the key legal issue in the following court opinion excerpt:
> 340 U.S. 169 — UNITED STATES v. BROWN et al. No. 10. Argued Oct. 15, 1950. Decided Dec. 10, 1950...

Both fine-tuned models learned the SCOTUS opinion format from the training data. The base model, with no exposure to legal documents, produced a generic explanation pattern instead.

---

## Key Takeaways

- **QLoRA** is the clear winner for VRAM-constrained scenarios: near-identical loss to LoRA at **380 MB less VRAM**, comfortably within a 6 GB budget.
- **LoRA** is preferable when training time matters: **2.56× faster** with only a modest VRAM increase.
- Both adapters are tiny (~8 MB saved weights) relative to the 1.1 B parameter base model.
- Streaming the dataset (`streaming=True`) kept **zero bytes** written to the local drive during training.

---

## Project Structure

```
Legal-LoRA-Benchmarking/
+-- legal_benchmark.py       # main benchmark script
+-- benchmark_report.json    # full results (auto-generated)
+-- requirements.txt         # Python dependencies
+-- outputs/
¦   +-- qlora/               # QLoRA adapter weights
¦   +-- lora/                # LoRA adapter weights
+-- README.md
```

---

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full benchmark
python legal_benchmark.py
```

Results are saved to `benchmark_report.json` automatically.

---

## Requirements

See [`requirements.txt`](requirements.txt) for the full list. Key packages:

- `torch` >= 2.6 with CUDA 12.4
- `transformers`
- `peft`
- `trl`
- `bitsandbytes`
- `datasets`
- `matplotlib`
