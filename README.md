# Sindhi ASR — Whisper Medium (Perso-Arabic) 🎙️

[![Sample Demo](https://img.shields.io/badge/Sample%20Demo-sindhi--asr--studio.vercel.app-0071e3?style=flat)](https://sindhi-asr-studio.vercel.app)
[![Hugging Face PyTorch](https://img.shields.io/badge/🤗%20Hugging%20Face-whisper--medium--sindhi-blue)](https://huggingface.co/sahillatif0/whisper-medium-sindhi)
[![Hugging Face CT2 FP16](https://img.shields.io/badge/🤗%20faster--whisper-FP16-green)](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi)
[![Hugging Face CT2 INT8](https://img.shields.io/badge/🤗%20faster--whisper-INT8%20(738MB)-brightgreen)](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8)
[![Hugging Face Small](https://img.shields.io/badge/🤗%20whisper--small--sindhi-FP16-blue)](https://huggingface.co/sahillatif0/whisper-small-sindhi)
[![Hugging Face Small INT8](https://img.shields.io/badge/🤗%20faster--whisper--small-INT8%20(249.6MB)-brightgreen)](https://huggingface.co/sahillatif0/faster-whisper-small-sindhi-int8)
[![Hugging Face Tiny](https://img.shields.io/badge/🤗%20whisper--tiny--sindhi-FP16%20(79.5MB)-blue)](https://huggingface.co/sahillatif0/whisper-tiny-sindhi)
[![Hugging Face Tiny INT8](https://img.shields.io/badge/🤗%20faster--whisper--tiny-INT8%20(43.9MB)-brightgreen)](https://huggingface.co/sahillatif0/faster-whisper-tiny-sindhi-int8)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Interactive Sample Demo:** [**sindhi-asr-studio.vercel.app**](https://sindhi-asr-studio.vercel.app) — Listen to four included Sindhi clips, compare saved Run B outputs with base Whisper Medium, and explore published model exports. The public demo is static and does not accept audio uploads, tokens, or backend URLs. Use the local quickstart below for new transcription.
>
> **Open-source Sindhi Automatic Speech Recognition (ASR / Speech-to-Text — سنڌي آواز کان لکڻي)** fine-tuned from `openai/whisper-medium` to transcribe spoken Sindhi into **Perso-Arabic Sindhi script (`سنڌي`)**.
> Achieves **19.97% WER / 8.60% CER** on `google/fleurs` (`sd_in` test), **16.17% WER** on pure Sindhi, **8.22% WER** on held-out `ai4bharat/Rasa`, and **17.50% WER** on unseen `SaUrSiSynth` voices (vs. `>100%` WER for base `openai/whisper-medium`).

---

## Pretrained Models on Hugging Face

| Repository | Format | Size | All-time downloads | Best For |
| :--- | :--- | ---: | ---: | :--- |
| [**`sahillatif0/whisper-medium-sindhi`**](https://huggingface.co/sahillatif0/whisper-medium-sindhi) | PyTorch `safetensors` (FP16) | 1.46 GB | [![All-time downloads for sahillatif0/whisper-medium-sindhi](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Fwhisper-medium-sindhi%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/whisper-medium-sindhi) | Hugging Face `transformers`, GPU inference, further fine-tuning |
| [**`sahillatif0/faster-whisper-medium-sindhi`**](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi) | CTranslate2 (`float16`) | 1.46 GB | [![All-time downloads for sahillatif0/faster-whisper-medium-sindhi](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Ffaster-whisper-medium-sindhi%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi) | `faster-whisper` on GPU (`float16`/`int8_float16`) or CPU (`int8`) |
| [**`sahillatif0/faster-whisper-medium-sindhi-int8`**](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8) | CTranslate2 (`int8`) | **738 MB** | [![All-time downloads for sahillatif0/faster-whisper-medium-sindhi-int8](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Ffaster-whisper-medium-sindhi-int8%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8) | Fast CPU / low-RAM deployments (~1.5–2 GB RAM) |
| [**`sahillatif0/whisper-small-sindhi`**](https://huggingface.co/sahillatif0/whisper-small-sindhi) | PyTorch `safetensors` (FP16) | 487.5 MB | [![All-time downloads for sahillatif0/whisper-small-sindhi](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Fwhisper-small-sindhi%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/whisper-small-sindhi) | Lightweight GPU / full fine-tune (244M params, `19.44%` pure Sindhi WER) |
| [**`sahillatif0/faster-whisper-small-sindhi-int8`**](https://huggingface.co/sahillatif0/faster-whisper-small-sindhi-int8) | CTranslate2 (`int8`) | **249.6 MB** | [![All-time downloads for sahillatif0/faster-whisper-small-sindhi-int8](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Ffaster-whisper-small-sindhi-int8%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/faster-whisper-small-sindhi-int8) | Ultra-light CPU, mobile, and edge / LLM-pipeline deployments |
| [**`sahillatif0/whisper-tiny-sindhi`**](https://huggingface.co/sahillatif0/whisper-tiny-sindhi) | PyTorch `safetensors` (FP16) | 79.5 MB | [![All-time downloads for sahillatif0/whisper-tiny-sindhi](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Fwhisper-tiny-sindhi%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/whisper-tiny-sindhi) | Ultra-tiny GPU / mobile fine-tune (39M params, `28.93%` pure Sindhi WER) |
| [**`sahillatif0/faster-whisper-tiny-sindhi-int8`**](https://huggingface.co/sahillatif0/faster-whisper-tiny-sindhi-int8) | CTranslate2 (`int8`) | **43.9 MB** | [![All-time downloads for sahillatif0/faster-whisper-tiny-sindhi-int8](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Ffaster-whisper-tiny-sindhi-int8%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/faster-whisper-tiny-sindhi-int8) | Tiny edge, browser/WASM, and instant CPU voice-to-LLM pipelines |

---

## Quickstart

### Option 1: Fast CPU / GPU with `faster-whisper` (Recommended)

```bash
pip install faster-whisper
```

```python
from faster_whisper import WhisperModel

model = WhisperModel(
    "sahillatif0/faster-whisper-medium-sindhi-int8",
    device="cpu",
    compute_type="int8",
)

segments, info = model.transcribe(
    "sample_sindhi.wav",
    language="sd",
    beam_size=5,
    without_timestamps=True,
    vad_filter=True,
    condition_on_previous_text=False,
    no_repeat_ngram_size=6,
    repetition_penalty=1.05,
)
print(" ".join(s.text.strip() for s in segments))
```

### Option 2: Hugging Face `transformers`

```bash
pip install transformers torch librosa soundfile
```

```python
import torch
from transformers import pipeline

use_cuda = torch.cuda.is_available()
pipe = pipeline(
    "automatic-speech-recognition",
    model="sahillatif0/whisper-medium-sindhi",
    dtype=torch.float16 if use_cuda else torch.float32,
    device=0 if use_cuda else -1,
)

result = pipe(
    "sample_sindhi.wav",
    generate_kwargs={
        "language": "sindhi",
        "task": "transcribe",
        "num_beams": 5,
        "no_repeat_ngram_size": 6,
        "max_new_tokens": 320,
    },
)
print(result["text"])
```

### Option 3: Local Gradio Web UI (CPU)

```bash
pip install gradio faster-whisper soundfile numpy
python hf_space/app.py
```

---

## Evaluation Benchmarks (5-Beam Decoding)

All metrics use normalized Perso-Arabic Sindhi text (preserving distinct Sindhi characters such as `ک` U+06A9 vs. `ڪ` U+06AA):

| Evaluation Split | Clips | Base `openai/whisper-medium` (WER / CER) | **Run B Model (WER / CER)** |
| :--- | ---: | :---: | :---: |
| **`google/fleurs` (`sd_in` test — all)** | 980 | ~100%+ | **19.97% / 8.60%** |
| **`google/fleurs` (`sd_in` test — pure Sindhi, no Latin/digits)** | 737 | — | **16.17% / 5.56%** |
| **`ai4bharat/Rasa` (held-out validation)** | 500 | — | **8.22% / 2.35%** |
| **Unseen `SaUrSiSynth` Test (zero-shot voices)** | 269 | 101.25% / 90.45% | **17.50% / 8.79%** |
| **`FLEURS` 100-Clip Noise Sweep (Clean / 15 dB / 10 dB / 5 dB SNR)** | 100 | 100.53% (Clean) | **26.03% / 29.19% / 33.35% / 40.50%** |

### Whisper Tiny (`v1.0` — 39M Full Fine-Tune, 43.9 MB INT8)

| Evaluation Split | Clips | **Tiny `v1.0` (WER / CER)** |
| :--- | ---: | :---: |
| **`google/fleurs` (`sd_in` test — all, 5-beam)** | 980 | **32.86% / 14.53%** |
| **`google/fleurs` (`sd_in` test — pure Sindhi, no Latin/digits)** | 737 | **28.93% / 11.38%** |
| Model size (FP16 / CT2 INT8) | — | **79.5 MB / 43.9 MB** |

### Whisper Small (`v1.0` — 244M Full Fine-Tune, 249.6 MB INT8)

| Evaluation Split | Clips | **Small `v1.0` (WER / CER)** |
| :--- | ---: | :---: |
| **`google/fleurs` (`sd_in` test — all, 5-beam batched)** | 980 | **22.48% / 9.12%** (`21.27%` quick 5-beam) |
| **`google/fleurs` (`sd_in` test — pure Sindhi, no Latin/digits)** | 737 | **19.44% / 6.88%** |
| Stability (loops / truncations) | 980 | **1 / 1** |

See [`publish_v1_parity_report.json`](publish_v1_parity_report.json) for full PyTorch FP16 vs. CTranslate2 FP16 vs. CTranslate2 INT8 parity metrics (`5.42%` CER between HF FP16 and CT2 INT8, `100%` Perso-Arabic script).

---

## Repository Structure

```text
sindhi-asr/
├── scripts/
│   ├── train_prep.py           # Dataset caching, Perso-Arabic normalization & feature extraction
│   ├── train_lora.py           # Auto-GPU (A100/L4/T4) LoRA fine-tuning + resumable 5-beam eval
│   ├── merge_and_quantize.py   # LoRA merge -> FP16 safetensors + CTranslate2 FP16/INT8 + parity gate
│   ├── publish_hf.py           # Model card generation & Hugging Face Hub upload
│   └── verify_hub.py           # Fresh round-trip download & CPU INT8 verification
├── hf_space/
│   ├── app.py                  # Local / Space Gradio web demo (RTL Sindhi UI, CPU INT8)
│   ├── requirements.txt
│   └── packages.txt
└── publish_v1_parity_report.json
```

---

## Citation & License

Released under **CC-BY-4.0** (matching `google/fleurs` and `ai4bharat/Rasa`).

```bibtex
@misc{sahil2026whispermediumsindhi,
  author       = {Sahil Latif},
  title        = {Whisper Medium Sindhi: Open-Source Perso-Arabic Sindhi Automatic Speech Recognition},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/sahillatif0/whisper-medium-sindhi}}
}
```
