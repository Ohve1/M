# Meeting Transcript to SFT Dataset Converter

Convert meeting transcripts from Word documents into Hugging Face SFT (Supervised Fine-Tuning) training datasets. Designed for ongoing, incremental fine-tuning of Qwen/Qwen3.5-397B-A17B to improve conversational quality for the SertieAgent mentor persona.

## Overview

```
Raw Transcript (.docx)
    ↓
Parse & Extract Speakers
    ↓
Clean Text (remove timestamps, optional filler removal)
    ↓
Build Student→Mentor Dialogue Pairs (with system prompt)
    ↓
Write HF Messages Format JSONL
    ↓
train.jsonl  →  LoRA fine-tuning
```

Supports **incremental updates**: run with `--append` each time a new transcript arrives to grow the training dataset without reprocessing old files.

## Quick Start

### 1. Install Dependencies

```bash
pip install python-docx
```

### 2. Basic Usage

```bash
cd scripts
python main.py \
  --input_file meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng"
```

### 3. Add New Transcript (append mode)

```bash
python main.py \
  --input_file new_meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng" \
  --append
```

### 4. Use in LoRA Fine-tuning

```python
from datasets import load_dataset
from trl import SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import torch

# QLoRA: 4-bit quantization for Qwen3.5-397B-A17B
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-397B-A17B",
    device_map="auto",              # multi-GPU distribution
    quantization_config=bnb_config,
)
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-397B-A17B")

# LoRA config
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)

# Load dataset
dataset = load_dataset("json", data_files="train.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    max_seq_length=2048,
    peft_config=lora_config,
    output_dir="./results",
    num_train_epochs=3,
)
trainer.train()
```

## Features

- **Generalised speaker detection** — no hardcoded names; pass any student/mentor names at runtime
- **Light, meaning-preserving cleaning** — removes timestamps and optional filler words; never lemmatizes or strips stopwords
- **System prompt injection** — each training example includes the agent's mentor persona
- **HF messages format** — output is directly compatible with `SFTTrainer`
- **Append mode** — grow the dataset incrementally as new transcripts arrive
- **Multi-mentor support** — comma-separate multiple mentor names
- **Context window** — optionally include previous turn-pairs for multi-turn training

## Output Format

Each line of `train.jsonl` is a complete JSON object:

```jsonl
{"messages": [{"role": "system", "content": "You are a professional mentor..."}, {"role": "user", "content": "I wanted to ask about structuring my answer..."}, {"role": "assistant", "content": "Good question. Start by stating the situation..."}]}
```

Compatible with:
- `SFTTrainer` from `trl`
- `Trainer` from `transformers`
- Axolotl (messages format)
- OpenAI fine-tuning API

## Command Line Options

### Required

| Argument | Description |
|---|---|
| `--input_file` / `-i` | Path to Word document (.docx) |
| `--student_name` / `-s` | Student/user speaker name (exact, case-sensitive) |
| `--mentor_names` / `-m` | Comma-separated mentor/assistant speaker name(s) |

### Optional

| Argument | Default | Description |
|---|---|---|
| `--output_file` / `-o` | `train.jsonl` | Output JSONL path |
| `--append` | `false` | Append to existing file (incremental update) |
| `--system_prompt` | built-in | Custom system prompt string |
| `--remove_fillers` | `true` | Remove filler words (um, uh, like, …) |
| `--context_window` | `0` | Previous turn-pairs to include as context |
| `--min_length` | `5` | Minimum chars per turn after cleaning |
| `--verbose` / `-v` | `false` | Print detailed processing info |
| `--show_samples` | `false` | Print first 3 generated examples |

## Incremental Workflow

```bash
# First transcript — creates train.jsonl
python scripts/main.py -i meeting_jan.docx -s "Yanwen Wang" -m "Irene Veng"

# New transcript arrives — appends to existing dataset
python scripts/main.py -i meeting_feb.docx -s "Yanwen Wang" -m "Irene Veng" --append

# Batch: process all .docx files in a folder
for f in transcripts/*.docx; do
  python scripts/main.py -i "$f" -s "Yanwen Wang" -m "Irene Veng" -o train.jsonl --append
done
```

## File Structure

```
LoRA_Qwen/
├── README.md
├── QUICK_START.md
├── SKILL.md
└── scripts/
    ├── __init__.py
    ├── main.py              # CLI entry point
    ├── parse_docx.py        # Generalised .docx parser
    ├── text_cleaner.py      # Light meaning-preserving cleaner
    ├── dialogue_builder.py  # Builds HF-messages examples
    └── sft_formatter.py     # JSONL writer + validator
```

## LoRA Notes for Qwen3.5-397B-A17B

This model is a **hybrid MoE architecture** (397B total, 17B active per token) with two attention mechanisms per block:

- **Gated Attention** (1 in 4 layers): standard QKV attention → `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Gated DeltaNet** (3 in 4 layers): linear attention → different projection names

The LoRA config above targets the Gated Attention layers. To extend coverage to DeltaNet layers, inspect the model:

```python
for name, module in model.named_modules():
    print(name, type(module).__name__)
```

Then add the DeltaNet projection names to `target_modules`.

**Hardware requirement:** ~800 GB VRAM minimum. Requires 8× A100/H100 with tensor parallelism or QLoRA (4-bit) for tractable training.
