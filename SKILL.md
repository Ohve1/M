---
name: meeting-transcript-to-sft
description: >
  Convert meeting transcripts from Word documents into Hugging Face SFT JSONL
  for LoRA fine-tuning of Qwen/Qwen3.5-397B-A17B to improve SertieAgent
  conversational quality. Specify student (user) and mentor (assistant) speaker
  names. Automatically parses speakers, removes timestamps, optionally removes
  filler words, injects a system prompt with the mentor persona, and outputs
  train.jsonl in HF messages format compatible with SFTTrainer. Supports
  --append for incremental dataset growth as new transcripts arrive.
compatibility: Requires python-docx
---

# Meeting Transcript to SFT Dataset Converter

Transform raw meeting transcripts (.docx) into production-ready LoRA fine-tuning
data for Qwen/Qwen3.5-397B-A17B. Designed for ongoing, incremental use: each new
transcript is appended to the growing dataset.

## Input / Output

**Input:** Word document (.docx) with meeting transcript
**Output:** `train.jsonl` — HF messages format, one example per line

## Quick Start

### 1. Prepare transcript

Format per speaker turn:
```
[Speaker Name]  [timestamp]
Speech content (may span multiple lines)
```

### 2. Run

```bash
python scripts/main.py \
  --input_file meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng"
```

### 3. Add more transcripts

```bash
python scripts/main.py \
  --input_file new_meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng" \
  --append
```

### 4. Fine-tune

```python
from datasets import load_dataset
from trl import SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import torch

# QLoRA setup (required for 397B model)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-397B-A17B",
    device_map="auto",
    quantization_config=bnb_config,
)
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-397B-A17B")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)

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

---

## Configuration Options

### Required

| Argument | Type | Description |
|---|---|---|
| `--input_file` / `-i` | str | Path to .docx transcript |
| `--student_name` / `-s` | str | Student/user speaker name (exact, case-sensitive) |
| `--mentor_names` / `-m` | str | Comma-separated mentor/assistant speaker name(s) |

### Optional

| Argument | Default | Description |
|---|---|---|
| `--output_file` / `-o` | `train.jsonl` | Output JSONL path |
| `--append` | `false` | Append to existing file |
| `--system_prompt` | built-in | Override system prompt |
| `--remove_fillers` | `true` | Remove um/uh/like/… |
| `--context_window` | `0` | Previous pairs to include as context |
| `--min_length` | `5` | Min chars per turn after cleaning |
| `--verbose` / `-v` | `false` | Detailed processing output |
| `--show_samples` | `false` | Print first 3 generated examples |

---

## Output Format

```jsonl
{"messages": [
  {"role": "system", "content": "You are a professional mentor helping students practise professional conversations. Guide with structure, listen actively, and give specific actionable feedback."},
  {"role": "user", "content": "I wanted to ask about how to structure my answer..."},
  {"role": "assistant", "content": "Good question. Start by stating the situation clearly..."}
]}
```

With `--context_window 2`:
```jsonl
{"messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "Earlier question"},
  {"role": "assistant", "content": "Earlier answer"},
  {"role": "user", "content": "Follow-up question"},
  {"role": "assistant", "content": "Follow-up answer"}
]}
```

---

## Processing Pipeline

1. **parse_docx.py** — detect speaker headers, group content lines per turn, assign `user`/`assistant` roles
2. **text_cleaner.py** — strip timestamps, optionally remove fillers, normalise whitespace (no lemmatization)
3. **dialogue_builder.py** — pair user→assistant turns, inject system prompt, apply context window
4. **sft_formatter.py** — write HF messages JSONL, validate structure, support append mode

---

## Cleaning Rules

### Removed
- Timestamps: `0:03`, `[00:05:30]`, `(1:23)`
- Filler words (optional): `um`, `uh`, `ah`, `hmm`, `you know`, `basically`, `like` (standalone), `I mean`, `I guess`, `kind of`, `sort of`

### Preserved
- Contractions: `can't`, `you're`, `it's`
- Emphasis: `very`, `really`, `absolutely`
- Proper nouns, domain vocabulary, technical terms
- Sentence structure and natural conversational flow

**Not applied:** lemmatization, stopword removal, punctuation stripping (these destroy meaning the model needs to learn)

---

## LoRA Config Details — Qwen3.5-397B-A17B

### Model architecture
- 397B total parameters, **17B active per token** (sparse MoE)
- Hybrid attention: `15 × (3 × Gated DeltaNet → 1 × Gated Attention)` blocks
- The config above targets Gated Attention layers (q/k/v/o projections)
- DeltaNet layers use different projection names — inspect with `model.named_modules()` to extend coverage

### Why these values
| Parameter | Value | Reason |
|---|---|---|
| `task_type` | `CAUSAL_LM` | Qwen is a decoder-only autoregressive LM |
| `target_modules` | `q/k/v/o_proj` | Full standard attention coverage; k_proj added vs original docs |
| `r` | `16` | Higher than default 8; better capacity for style/behaviour adaptation |
| `lora_alpha` | `16` | `alpha = r` → scaling factor = 1 (numerically stable) |
| `lora_dropout` | `0.05` | Regularisation for small datasets |
| `bias` | `none` | Standard; avoids modifying bias terms |
| `device_map` | `auto` | Required for 397B; single-GPU (`"cuda"`) will OOM |
| `dtype` | `bfloat16` | Preferred over float16 for MoE numerical stability |

---

## Troubleshooting

**No examples generated**
- Check speaker names match the document exactly (case-sensitive)
- Run `--verbose` to see parsing details

**Short/empty output**
- Transcript may have non-standard speaker header format
- Try `--min_length 1` to see all turns including very short ones

**OOM during fine-tuning**
- Confirm `device_map="auto"` (not `"cuda"`)
- Enable 4-bit QLoRA with `BitsAndBytesConfig`
- 397B model requires 8× A100 80GB or equivalent

**JSON validation**
```python
import json
with open("train.jsonl") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        roles = {m["role"] for m in obj["messages"]}
        assert {"user", "assistant"} <= roles, f"Line {i+1} missing roles"
print(f"✓ {i+1} valid examples")
```
