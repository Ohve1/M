# Quick Start — Transcript to SFT Converter

## 5-Minute Setup

### Step 1: Install dependency

```bash
pip install python-docx
```

### Step 2: Prepare your Word document

The transcript must follow this format — speaker name + timestamp on one line, content below:

```
Yanwen Wang  0:03
Google.

Irene Veng  0:04
Oh, very good, very good.

Yanwen Wang  0:05
But one reason is it can't divide rows, so...

Irene Veng  0:06
Uh-huh. You show notion, Ma.
```

**Key points:**
- Each turn starts with `<Speaker Name>  <timestamp>`
- Content can span multiple lines
- Speaker names must match exactly (case-sensitive) what you pass on the command line

### Step 3: Run the converter

```bash
cd scripts
python main.py \
  --input_file your_meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng"
```

### Step 4: Check the output

```bash
# Preview first few lines
head -3 train.jsonl

# Validate JSON structure
python -c "
import json
with open('train.jsonl') as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        roles = [m['role'] for m in obj['messages']]
        assert 'user' in roles and 'assistant' in roles
print(f'✓ {i+1} valid examples')
"
```

### Step 5: Add more transcripts (incremental)

Each new transcript is appended — never overwrites your existing data:

```bash
python main.py \
  --input_file next_meeting.docx \
  --student_name "Yanwen Wang" \
  --mentor_names "Irene Veng" \
  --append
```

---

## Common Commands

### Basic
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng"
```

### Multiple mentors
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng,Michael Chen"
```

### Custom output file
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng" -o my_data.jsonl
```

### Keep filler words
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng" --remove_fillers false
```

### Verbose + show samples
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng" --verbose --show_samples
```

### Multi-turn context (include 2 previous exchanges)
```bash
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng" --context_window 2
```

---

## Output Format

Each line of `train.jsonl` is one training example in HF messages format:

```jsonl
{"messages": [{"role": "system", "content": "You are a professional mentor..."}, {"role": "user", "content": "Google."}, {"role": "assistant", "content": "Oh, very good, very good."}]}
{"messages": [{"role": "system", "content": "You are a professional mentor..."}, {"role": "user", "content": "But one reason is it can't divide rows so..."}, {"role": "assistant", "content": "You show notion Ma."}]}
```

---

## LoRA Fine-tuning (Qwen3.5-397B-A17B)

```python
from datasets import load_dataset
from trl import SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import torch

# Step 1 — Load dataset
dataset = load_dataset("json", data_files="train.jsonl", split="train")

# Step 2 — Load model with QLoRA (required for 397B model)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-397B-A17B",
    device_map="auto",          # distributes across all available GPUs
    quantization_config=bnb_config,
)
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-397B-A17B")

# Step 3 — LoRA config
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    r=16,
    lora_alpha=16,      # scale = alpha/r = 1 (stable)
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)

# Step 4 — Train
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

# Step 5 — Save adapter
trainer.model.save_pretrained("./sertie-mentor-adapter")
```

---

## Checklist

- [ ] Python 3.10+ installed
- [ ] `pip install python-docx` done
- [ ] Word document ready with correct speaker name format
- [ ] Speaker names match exactly (case-sensitive)
- [ ] Ran with `--show_samples` to verify output
- [ ] Enough transcripts (target: 500+ examples before fine-tuning)
- [ ] 8× A100/H100 available for 397B model training
