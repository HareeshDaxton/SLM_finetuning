# 🧠 SLM Fine-Tuning with Unsloth + QLoRA

Fine-tune Small Language Models (SLMs) like **Phi-3**, **TinyLlama**, and **LLaMA-2** on custom datasets using [Unsloth](https://github.com/unslothai/unsloth) and QLoRA — optimized for **Google Colab T4 GPU** (free tier).

---

## ✨ Features

- **One-class pipeline** — `UnslothFineTuner` handles loading, formatting, training, and saving end-to-end
- **Multi-format dataset support** — Auto-detects and formats Alpaca, Dolly, ShareGPT, OpenAssistant, plain text, and custom pharma/biomedical datasets
- **QLoRA / 4-bit quantization** — Trains billion-parameter models on a single 16 GB GPU
- **Configurable via dataclass** — No hardcoded values; everything lives in `FineTuneConfig`
- **LoRA adapter saving** — Save lightweight adapters or optionally merge into a full fp16 model

---

## 🗂️ Project Structure

```
slm_finetuning_unsloth.ipynb   ← Main notebook (all code lives here)
phi3_pharma_lora/              ← Saved LoRA adapter weights (auto-created after training)
phi3_outputs/                  ← Training checkpoints and logs (auto-created)
```

---

## ⚙️ Requirements

| Library | Version |
|---|---|
| `torch` | Latest (cu128) |
| `unsloth` | Latest |
| `transformers` | 4.56.2 |
| `datasets` | 4.3.0 |
| `trl` | 0.22.2 |
| `peft` | (installed with unsloth) |

Install everything with:

```bash
pip install -U torch torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu128
pip install -U unsloth
pip install -U transformers==4.56.2 datasets==4.3.0
pip install -U --no-deps trl==0.22.2
```

> **Note:** A CUDA-enabled GPU is required. In Google Colab: `Runtime → Change runtime type → T4 GPU`

---

## 🚀 Quick Start

Open `slm_finetuning_unsloth.ipynb` in Google Colab and run all cells. The default config fine-tunes **Phi-3-mini-4k** on a pharma instruction dataset:

```python
cfg = FineTuneConfig(
    model_name="unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    dataset_name="sunny199/pharma-instruction-data",
    split="train",
    lora_save_path="phi3_pharma_lora",
    output_dir="phi3_outputs",
    epochs=1,
    per_device_bs=2,
    grad_acc_steps=4,
    lr=2e-5,
    max_seq_length=4096,
    save_merged=False,
)

trainer = UnslothFineTuner(cfg)
trainer.run()
```

---

## 🔧 Configuration Reference

All hyperparameters are controlled through `FineTuneConfig`:

| Parameter | Default | Description |
|---|---|---|
| `model_name` | *(required)* | HuggingFace model ID or Unsloth 4-bit model |
| `dataset_name` | `tatsu-lab/alpaca` | HF dataset name or local path |
| `split` | `train` | Dataset split to use |
| `epochs` | `1` | Number of training epochs |
| `lr` | `2e-5` | Learning rate |
| `lora_r` | `32` | LoRA rank |
| `lora_alpha` | `32` | LoRA alpha scaling |
| `lora_dropout` | `0.0` | LoRA dropout |
| `max_seq_length` | `4096` | Max token sequence length |
| `load_in_4bit` | `True` | Enable 4-bit quantization |
| `per_device_bs` | `2` | Batch size per GPU |
| `grad_acc_steps` | `4` | Gradient accumulation steps |
| `packing` | `True` | Pack short sequences for efficiency |
| `save_merged` | `False` | Merge LoRA into base model and save |
| `lora_save_path` | `lora_adapters` | Output path for LoRA weights |

---

## 📦 Supported Dataset Formats

The pipeline **auto-detects** your dataset format — no manual formatting needed.

| Format | Detection Method | Columns Expected |
|---|---|---|
| **Alpaca** | Dataset name match | `instruction`, `input`, `output` |
| **Dolly** | Dataset name match | `instruction`, `context`, `response` |
| **ShareGPT** | Column detection | `conversations` or `messages` |
| **OpenAssistant** | Dataset name match | `text` or chat-style |
| **Pharma/Custom** | Dataset name match | `instruction/output`, `question/answer`, `prompt/completion`, or `input/output` |
| **Plain text** | Fallback | `text` |

To add support for your own dataset, add a formatter method (`_format_yourdata`) and register it in `format_dataset()`.

---

## 💡 Tested Models

| Model | HF / Unsloth ID |
|---|---|
| Phi-3 Mini 4k | `unsloth/Phi-3-mini-4k-instruct-bnb-4bit` |
| TinyLlama 1.1B | `unsloth/tinyllama-bnb-4bit` |
| LLaMA-2 7B Chat | `unsloth/llama-2-7b-chat-bnb-4bit` |

Any model supported by Unsloth's `FastLanguageModel` should work.

---

## 📤 Outputs

After training, you'll find:

- **`<lora_save_path>/`** — LoRA adapter weights + tokenizer (upload to HuggingFace Hub directly)
- **`<merged_save_path>/`** — Full merged fp16 model (only if `save_merged=True`)
- **`<output_dir>/`** — Intermediate checkpoints from the trainer

---

## 📌 Notes

- Gradient checkpointing (`use_gc=True`) can save VRAM at the cost of slightly slower training
- `packing=True` is recommended for short instruction datasets — it fills the context window more efficiently
- For Colab free tier, keep `max_seq_length ≤ 2048` and `per_device_bs=2` to avoid OOM errors

---

## 🤝 Acknowledgements

- [Unsloth](https://github.com/unslothai/unsloth) — 2x faster fine-tuning with 70% less memory
- [HuggingFace TRL](https://github.com/huggingface/trl) — SFTTrainer
- [PEFT](https://github.com/huggingface/peft) — LoRA implementation

---

## 📄 License

MIT
