"""
legal_benchmark.py
==================
Senior AI/ML Engineer benchmark: Base Model vs. LoRA vs. QLoRA
Zero local storage -- dataset streamed directly from HuggingFace Hub.

Hardware target : NVIDIA RTX 4050 (6 GB VRAM), CUDA 12.4
Base model      : TinyLlama/TinyLlama-1.1B-Chat-v1.0
Dataset         : coastalcph/lex_glue  *  config: scotus  *  streaming=True
"""

# -----------------------------------------------------------------------------
# 0.  Imports
# -----------------------------------------------------------------------------
import gc
import json
import textwrap
import time
from pathlib import Path


import matplotlib
matplotlib.use("Agg")          # headless backend -- no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from datasets import Dataset, load_dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer


# -----------------------------------------------------------------------------
# 1.  Global configuration -- edit here to tune the run
# -----------------------------------------------------------------------------
MODEL_ID        = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"   # v1.1 was removed from HF Hub
OUTPUT_DIR_BASE = Path("outputs")          # adapter weights go here (small)
LOG_FILE        = Path("benchmark_report.json")

# Dataset (fully streamed -- zero bytes written to C: drive)
HF_DATASET      = "coastalcph/lex_glue"
HF_CONFIG       = "scotus"
TRAIN_SAMPLES   = 4_000                   # rows pulled from the stream

MAX_SEQ_LEN     = 512                     # token budget per sample

# RTX 4050 Ada Lovelace supports bfloat16 natively
COMPUTE_DTYPE   = torch.bfloat16

# Shared SFTTrainer / TrainingArguments kwargs
COMMON_TRAIN_KWARGS: dict = dict(
    num_train_epochs            = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 16,      # effective batch = 16
    gradient_checkpointing      = True,
    optim                       = "paged_adamw_32bit",
    save_steps                  = 9999,    # skip mid-run checkpoints to save disk
    logging_steps               = 50,
    learning_rate               = 2e-4,
    bf16                        = True,    # Ada Lovelace -> bfloat16
    fp16                        = False,
    max_grad_norm               = 0.3,
    warmup_steps                = 8,       # ~3% of 250 total steps (4000 samples / eff-batch 16)
    lr_scheduler_type           = "cosine",
    report_to                   = "none",
    dataloader_num_workers      = 0,       # Windows: must be 0
)

# LoRA hyper-parameters shared between both phases
LORA_CONFIG_KWARGS: dict = dict(
    task_type    = TaskType.CAUSAL_LM,
    r            = 8,
    lora_alpha   = 16,
    lora_dropout = 0.05,
    bias         = "none",
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

# Legal prompt used for three-way inference comparison
LEGAL_PROMPT = "Summarize the key legal issue in a property dispute case."


# -----------------------------------------------------------------------------
# 2.  Pretty-print helpers
# -----------------------------------------------------------------------------

def section(title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n  {title}\n{bar}")


def vram_gb() -> float:
    """Current peak reserved VRAM in GB."""
    return round(torch.cuda.max_memory_reserved() / 1024 ** 3, 3)


# -----------------------------------------------------------------------------
# 3.  Loss tracking callback
# -----------------------------------------------------------------------------

class LossCallback(TrainerCallback):
    """
    Captures (global_step, loss) pairs at every logging event.
    Attach one instance per trainer; read .steps / .losses after training.
    """
    def __init__(self) -> None:
        self.steps:  list[int]   = []
        self.losses: list[float] = []

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict | None = None,
        **kwargs,
    ) -> None:
        if logs and "loss" in logs:
            self.steps.append(state.global_step)
            self.losses.append(float(logs["loss"]))


# -----------------------------------------------------------------------------
# 4.  VRAM management
# -----------------------------------------------------------------------------

def clear_vram(label: str = "") -> None:
    """
    Aggressively free GPU memory between training phases.
    Call after deleting the model + trainer references.
    """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free_gb = round(
        torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        - torch.cuda.memory_reserved() / 1024 ** 3,
        3,
    )
    tag = f"  [{label}] " if label else "  "
    print(f"{tag}VRAM cleared -- {free_gb} GB free on device")


# -----------------------------------------------------------------------------
# 5.  Tokenizer (loaded once, shared across all phases)
# -----------------------------------------------------------------------------

def load_tokenizer() -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok.pad_token    = tok.eos_token
    tok.padding_side = "right"   # required by gradient-checkpointing
    return tok


# -----------------------------------------------------------------------------
# 6.  Dataset streaming -- zero disk I/O on the training drive
# -----------------------------------------------------------------------------

def build_chat_text(example: dict) -> dict:
    """
    Map a lex_glue / scotus row -> TinyLlama chat template.

    The 'scotus' config exposes a 'text' column (SCOTUS opinion excerpt)
    and a 'label' column (issue-area).  We treat the text as the document
    to analyse and ask the model to summarise it.
    """
    body = (example.get("text") or "").strip()[:2_000]  # guard against OOM
    formatted = (
        "<|system|>\n"
        "You are a legal assistant specializing in U.S. Supreme Court and "
        "Indian High Court jurisprudence. Provide accurate, concise summaries.\n"
        "</s>\n"
        "<|user|>\n"
        f"Analyze and summarize the key legal issue in the following court opinion "
        f"excerpt:\n\n{body}\n"
        "</s>\n"
        "<|assistant|>\n"
        "Based on the provided opinion, the central legal issue is:\n"
        "</s>"
    )
    return {"text": formatted}


def load_streaming_dataset() -> Dataset:
    """
    Stream TRAIN_SAMPLES rows from HuggingFace Hub -- no CSV ever touches disk.
    Returns a fully materialised in-memory Dataset for SFTTrainer.
    """
    section("Loading Dataset  (streaming -- no local storage)")
    print(f"  Source  : {HF_DATASET}  [{HF_CONFIG}]  split=train")
    print(f"  Samples : {TRAIN_SAMPLES}  (streamed, never written to disk)")

    stream = load_dataset(
        HF_DATASET,
        HF_CONFIG,
        split     = "train",
        streaming = True,
    )

    # Pull exactly TRAIN_SAMPLES rows then apply the chat template
    mapped = stream.take(TRAIN_SAMPLES)
    mapped = mapped.map(build_chat_text, remove_columns=stream.column_names)

    # Materialise into memory (lex_glue rows are small text -- fits in RAM)
    dataset = Dataset.from_list(list(mapped))
    print(f"  Ready   : {len(dataset)} rows  |  columns: {dataset.column_names}")
    return dataset


# -----------------------------------------------------------------------------
# 7.  Inference helper  (used by all three phases)
# -----------------------------------------------------------------------------

def run_inference(model: AutoModelForCausalLM,
                  tokenizer: AutoTokenizer,
                  query: str,
                  label: str) -> str:
    """
    Generate a response with greedy decoding (deterministic / reproducible).
    Returns the newly generated text (prompt stripped).
    """
    prompt = (
        "<|system|>\n"
        "You are a legal assistant specializing in U.S. Supreme Court and "
        "Indian High Court jurisprudence. Provide accurate, concise summaries.\n"
        "</s>\n"
        f"<|user|>\n{query}\n</s>\n"
        "<|assistant|>\n"
    )

    inputs = tokenizer(
        prompt,
        return_tensors = "pt",
        truncation     = True,
        max_length     = MAX_SEQ_LEN,
    ).to(model.device)

    model.eval()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens     = 200,
            do_sample          = False,
            repetition_penalty = 1.15,
            pad_token_id       = tokenizer.eos_token_id,
        )

    new_ids  = out[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    print(f"\n  [{label}] -> {response[:120]}{'...' if len(response) > 120 else ''}")
    return response


# -----------------------------------------------------------------------------
# 8.  Phase 0 -- Base model inference  (no fine-tuning, just raw model)
# -----------------------------------------------------------------------------

def phase_base(tokenizer: AutoTokenizer) -> dict:
    section("Phase 0 -- Base Model Inference  (no fine-tuning)")
    clear_vram("before-base")

    # Load in bfloat16 for consistency; tiny model fits easily in 6 GB
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype              = COMPUTE_DTYPE,
        device_map         = "auto",
        trust_remote_code  = True,
    )
    model.config.use_cache = True   # inference mode -- caching ON

    response = run_inference(model, tokenizer, LEGAL_PROMPT, label="Base")
    peak     = vram_gb()
    print(f"  Peak VRAM (base inference) : {peak} GB")

    result = {
        "phase"       : "Base Model",
        "max_vram_gb" : peak,
        "train_time_s": 0.0,
        "inference"   : response,
    }

    del model
    clear_vram("after-base")
    return result


# -----------------------------------------------------------------------------
# 9.  Phase 1 -- QLoRA  (4-bit NF4 + double quant)
# -----------------------------------------------------------------------------

def phase_qlora(dataset: Dataset, tokenizer: AutoTokenizer) -> dict:
    section("Phase 1 -- QLoRA  (4-bit NF4 + double_quant=True)")
    clear_vram("before-qlora")
    out_dir = OUTPUT_DIR_BASE / "qlora"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- 4-bit quantisation ------------------------------------------------
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_use_double_quant = True,
        bnb_4bit_compute_dtype    = COMPUTE_DTYPE,   # bfloat16 on Ada
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config = bnb_cfg,
        device_map          = "auto",
        trust_remote_code   = True,
    )
    model.config.use_cache = False   # must be off for grad-checkpointing

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing = True,
    )

    lora_cfg = LoraConfig(**LORA_CONFIG_KWARGS)
    model    = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args          = SFTConfig(
        output_dir         = str(out_dir),
        dataset_text_field = "text",
        max_length         = MAX_SEQ_LEN,
        packing            = False,
        **COMMON_TRAIN_KWARGS,
    )
    loss_cb       = LossCallback()   # <- capture training loss per log step

    trainer = SFTTrainer(
        model            = model,
        train_dataset    = dataset,
        args             = args,
        processing_class = tokenizer,
        callbacks        = [loss_cb],
    )

    print("  Training QLoRA ...")
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)

    peak = vram_gb()
    print(f"  QLoRA -- train time : {elapsed}s  |  peak VRAM : {peak} GB")

    # Save only the small adapter weights (~8 MB), not the quantised base
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Switch to inference mode before generating
    model.config.use_cache = True
    response = run_inference(model, tokenizer, LEGAL_PROMPT, label="QLoRA")

    result = {
        "phase"          : "QLoRA (4-bit NF4)",
        "max_vram_gb"    : peak,
        "train_time_s"   : elapsed,
        "adapter_path"   : str(out_dir),
        "inference"      : response,
        "loss_steps"     : loss_cb.steps,
        "loss_values"    : loss_cb.losses,
    }

    del model, trainer
    clear_vram("after-qlora")
    return result


# -----------------------------------------------------------------------------
# 10. Phase 2 -- LoRA  (16-bit bfloat16, r=8)
# -----------------------------------------------------------------------------

def phase_lora(dataset: Dataset, tokenizer: AutoTokenizer) -> dict:
    section("Phase 2 -- LoRA  (16-bit bfloat16, r=8)")
    clear_vram("before-lora")
    out_dir = OUTPUT_DIR_BASE / "lora"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype             = COMPUTE_DTYPE,   # bfloat16, no quantisation
        device_map        = "auto",
        trust_remote_code = True,
    )
    model.config.use_cache = False

    # Manually enable gradient checkpointing for non-kbit model
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(**LORA_CONFIG_KWARGS)
    model    = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args    = SFTConfig(
        output_dir         = str(out_dir),
        dataset_text_field = "text",
        max_length         = MAX_SEQ_LEN,
        packing            = False,
        **COMMON_TRAIN_KWARGS,
    )
    loss_cb = LossCallback()   # <- capture training loss per log step

    trainer = SFTTrainer(
        model            = model,
        train_dataset    = dataset,
        args             = args,
        processing_class = tokenizer,
        callbacks        = [loss_cb],
    )

    print("  Training LoRA ...")
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)

    peak = vram_gb()
    print(f"  LoRA -- train time : {elapsed}s  |  peak VRAM : {peak} GB")

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    model.config.use_cache = True
    response = run_inference(model, tokenizer, LEGAL_PROMPT, label="LoRA")

    result = {
        "phase"          : "LoRA (bf16, r=8)",
        "max_vram_gb"    : peak,
        "train_time_s"   : elapsed,
        "adapter_path"   : str(out_dir),
        "inference"      : response,
        "loss_steps"     : loss_cb.steps,
        "loss_values"    : loss_cb.losses,
    }

    del model, trainer
    clear_vram("after-lora")
    return result


# -----------------------------------------------------------------------------
# 11. Training loss curve plot
# -----------------------------------------------------------------------------

LOSS_CURVE_FILE = Path("loss_curves.png")


def plot_loss_curves(qlora: dict, lora: dict) -> None:
    """
    Save a publication-quality side-by-side + overlay loss-curve figure.
    Outputs: loss_curves.png
    """
    has_qlora = bool(qlora.get("loss_steps"))
    has_lora  = bool(lora.get("loss_steps"))

    if not has_qlora and not has_lora:
        print("  [plot] No loss data captured -- skipping curve plot.")
        return

    # -- colour palette --------------------------------------------------
    C_QLORA = "#E74C3C"   # red
    C_LORA  = "#2980B9"   # blue

    fig = plt.figure(figsize=(16, 5), facecolor="#1a1a2e")
    fig.suptitle(
        "Training Loss Curves -- LoRA vs. QLoRA\n"
        f"Model: {MODEL_ID}   |   Dataset: {HF_DATASET}/{HF_CONFIG}   |   "
        f"Samples: {TRAIN_SAMPLES}",
        color="white", fontsize=13, fontweight="bold", y=1.01,
    )

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
    ax_q  = fig.add_subplot(gs[0, 0])   # QLoRA only
    ax_l  = fig.add_subplot(gs[0, 1])   # LoRA only
    ax_ov = fig.add_subplot(gs[0, 2])   # overlay

    def _style(ax, title):
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Training Step", color="#aaaaaa", fontsize=9)
        ax.set_ylabel("Cross-Entropy Loss", color="#aaaaaa", fontsize=9)
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        ax.grid(True, color="#2a2a4a", linewidth=0.6, linestyle="--")

    _style(ax_q,  "QLoRA (4-bit NF4)")
    _style(ax_l,  "LoRA (bf16, r=8)")
    _style(ax_ov, "Overlay Comparison")

    if has_qlora:
        ax_q.plot(qlora["loss_steps"], qlora["loss_values"],
                  color=C_QLORA, linewidth=1.8, label="QLoRA", alpha=0.9)
        ax_q.legend(facecolor="#16213e", labelcolor="white", fontsize=9)
        ax_ov.plot(qlora["loss_steps"], qlora["loss_values"],
                   color=C_QLORA, linewidth=1.8, label="QLoRA", alpha=0.9)

    if has_lora:
        ax_l.plot(lora["loss_steps"], lora["loss_values"],
                  color=C_LORA, linewidth=1.8, label="LoRA", alpha=0.9)
        ax_l.legend(facecolor="#16213e", labelcolor="white", fontsize=9)
        ax_ov.plot(lora["loss_steps"], lora["loss_values"],
                   color=C_LORA, linewidth=1.8, label="LoRA", alpha=0.9)

    ax_ov.legend(facecolor="#16213e", labelcolor="white", fontsize=9)

    plt.savefig(LOSS_CURVE_FILE, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Loss curve plot saved -> {LOSS_CURVE_FILE.resolve()}")


# -----------------------------------------------------------------------------
# 12. Side-by-side comparison report
# -----------------------------------------------------------------------------

def print_report(base: dict, qlora: dict, lora: dict) -> None:
    section("Side-by-Side Benchmark Report")

    W = 34   # column width

    def hline():
        seg = "-" * (W + 2)
        print(f"+{seg}+{seg}+{seg}+{seg}+")

    def row(label, v0, v1, v2):
        print(f"| {label:<{W}} | {str(v0):<{W}} | {str(v1):<{W}} | {str(v2):<{W}} |")

    hline()
    row("Metric", "Base Model", "QLoRA (4-bit NF4)", "LoRA (bf16, r=8)")
    hline()
    row("Quantisation",      "bf16 / none",        "4-bit NF4 + dq",   "bf16 / none")
    row("LoRA rank (r)",     "-",                  "8",                "8")
    row("Train samples",     "0 (inference only)", TRAIN_SAMPLES,      TRAIN_SAMPLES)
    row("Eff. batch size",   "-",                  "1x16=16",          "1x16=16")
    row("Max VRAM (GB)",     base["max_vram_gb"],  qlora["max_vram_gb"],  lora["max_vram_gb"])
    row("Train time (s)",    base["train_time_s"], qlora["train_time_s"], lora["train_time_s"])
    vram_delta = round(lora["max_vram_gb"] - qlora["max_vram_gb"], 3)
    row("VRAM delta vs QLoRA", "-", "baseline", f"{vram_delta:+.3f} GB")
    hline()

    # Inference comparison
    print(f"\n  Legal prompt: \"{LEGAL_PROMPT}\"\n")

    for label, res in [("Base Model", base), ("QLoRA", qlora), ("LoRA", lora)]:
        print(f"  -- {label} " + "-" * 52)
        print(textwrap.fill(
            res["inference"] or "(no response)",
            width=76, initial_indent="  ", subsequent_indent="  ",
        ))
        print()

    # -- Persist JSON ------------------------------------------------------
    report = {
        "model"        : MODEL_ID,
        "dataset"      : f"{HF_DATASET}/{HF_CONFIG}",
        "train_samples": TRAIN_SAMPLES,
        "legal_prompt" : LEGAL_PROMPT,
        "base"         : base,
        "qlora"        : qlora,
        "lora"         : lora,
    }
    LOG_FILE.write_text(json.dumps(report, indent=2))
    print(f"  Full JSON report -> {LOG_FILE.resolve()}")

    # Loss curves -------------------------------------------------------
    plot_loss_curves(qlora, lora)


# -----------------------------------------------------------------------------
# 13. Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    # -- Sanity-check GPU --------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. This script requires an NVIDIA GPU with CUDA 12.x."
        )

    section("Environment")
    gpu        = torch.cuda.get_device_name(0)
    total_vram = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
    print(f"  GPU          : {gpu}")
    print(f"  Total VRAM   : {total_vram} GB")
    print(f"  CUDA version : {torch.version.cuda}")
    print(f"  PyTorch      : {torch.__version__}")
    print(f"  Compute dtype: {COMPUTE_DTYPE}")
    print(f"  Dataset      : {HF_DATASET} / {HF_CONFIG}  (streaming=True, no disk write)")

    # -- Shared tokenizer --------------------------------------------------
    tokenizer = load_tokenizer()

    # -- Stream & materialise dataset once ---------------------------------
    dataset = load_streaming_dataset()

    # -- Run phases --------------------------------------------------------
    base_result  = phase_base(tokenizer)
    qlora_result = phase_qlora(dataset, tokenizer)
    lora_result  = phase_lora(dataset, tokenizer)

    # -- Print final report ------------------------------------------------
    print_report(base_result, qlora_result, lora_result)


if __name__ == "__main__":
    main()
