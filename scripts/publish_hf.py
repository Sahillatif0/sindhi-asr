import os
from huggingface_hub import HfApi

HF_USERNAME = os.environ["HF_USERNAME"].strip()
HF_TOKEN    = os.environ["HF_TOKEN"].strip()
PRIVATE     = os.environ.get("PUBLISH_PUBLIC", "false").lower() != "true"

EXPORT_ROOT  = "/content/hf_export"
MERGED_DIR   = os.path.join(EXPORT_ROOT, "whisper-medium-sindhi")
CT2_FP16_DIR = os.path.join(EXPORT_ROOT, "faster-whisper-medium-sindhi")
CT2_INT8_DIR = os.path.join(EXPORT_ROOT, "faster-whisper-medium-sindhi-int8")

REPO_HF   = f"{HF_USERNAME}/whisper-medium-sindhi"
REPO_FP16 = f"{HF_USERNAME}/faster-whisper-medium-sindhi"
REPO_INT8 = f"{HF_USERNAME}/faster-whisper-medium-sindhi-int8"

BENCHMARK_TABLE = """## Evaluation Benchmarks (5-Beam Decoding)

| Evaluation Split | Clips | Base `whisper-medium` (WER / CER) | **This Model (WER / CER)** |
| :--- | ---: | :---: | :---: |
| **`google/fleurs` (`sd_in` test — all)** | 980 | ~100%+ | **19.97% / 8.60%** |
| **`google/fleurs` (`sd_in` test — pure Sindhi, no Latin/digits)** | 737 | — | **16.17% / 5.56%** |
| **`ai4bharat/Rasa` (held-out validation)** | 500 | — | **8.22% / 2.35%** |
| **Unseen `SaUrSiSynth` Test** | 269 | 101.25% / 90.45% | **17.50% / 8.79%** |
| **`FLEURS` 100-Clip Noise Sweep (Clean / 15 dB / 10 dB / 5 dB SNR)** | 100 | 100.53% (Clean) | **26.03% / 29.19% / 33.35% / 40.50%** |

## Training Details
- **Base Model:** `openai/whisper-medium` (769M parameters)
- **Method:** LoRA (`r=32`, `lora_alpha=64`, merged into standalone weights)
- **Datasets:** `google/fleurs` (`sd_in`, 3,443 train clips) + `ai4bharat/Rasa` (4,500 Sindhi clips transliterated to Perso-Arabic script)

## Known Limitations
- Trained primarily on clean read and studio audio; accuracy degrades under heavy background noise (5 dB SNR) and very fast code-switched English-Sindhi speech.
- Embedded Latin acronyms can trigger repetition without decoding guards; keep `no_repeat_ngram_size=6` enabled.
- Because `language="sindhi"` is forced, non-Sindhi audio (e.g., Hindi/Urdu) will be phonetically transcribed in Perso-Arabic script.

## License & Citations
Released under **CC-BY-4.0** (matching `google/fleurs` and `ai4bharat/Rasa`).
- Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, SLT 2022.
- Varadhan et al., *Rasa: Building Expressive Speech Synthesis Systems for Indian Languages in Low-resource Settings*, INTERSPEECH 2024.
"""

AVAILABLE_FORMATS = f"""**Available Formats:** [PyTorch FP16 (`transformers`)](https://huggingface.co/{REPO_HF}) · [CTranslate2 FP16 (`faster-whisper`)](https://huggingface.co/{REPO_FP16}) · [CTranslate2 INT8 (`faster-whisper`, ~738 MB)](https://huggingface.co/{REPO_INT8})
Pick **PyTorch FP16** for `transformers`/fine-tuning, **CTranslate2 FP16** for GPU or flexible CPU/GPU `faster-whisper`, or **CTranslate2 INT8** for the smallest CPU/low-VRAM download."""

def write_readme(folder, title, library_tag, usage_block):
    content = f"""---
language:
- sd
license: cc-by-4.0
base_model: openai/whisper-medium
datasets:
- google/fleurs
- ai4bharat/Rasa
library_name: {library_tag}
tags:
- whisper
- sindhi
- automatic-speech-recognition
- speech-to-text
- perso-arabic
- faster-whisper
pipeline_tag: automatic-speech-recognition
---

# {title}

{AVAILABLE_FORMATS}

Fine-tuned `openai/whisper-medium` for **Sindhi Automatic Speech Recognition (ASR)** outputting **Perso-Arabic Sindhi script**.

{BENCHMARK_TABLE}

## Usage

{usage_block}
"""
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
        f.write(content)

write_readme(
    MERGED_DIR,
    "Whisper Medium — Sindhi (Perso-Arabic, Transformers FP16)",
    "transformers",
    f"""```python
import torch
from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="{REPO_HF}",
    torch_dtype=torch.float16,
    device=0 if torch.cuda.is_available() else -1,
)

result = pipe(
    "sample_sindhi.wav",
    generate_kwargs={{
        "language": "sindhi",
        "task": "transcribe",
        "num_beams": 5,
        "no_repeat_ngram_size": 6,
        "max_new_tokens": 320,
    }},
)
print(result["text"])
```""",
)

write_readme(
    CT2_FP16_DIR,
    "Faster-Whisper Medium — Sindhi (CTranslate2 FP16)",
    "ctranslate2",
    f"""Stored in `float16` CTranslate2 format (~1.54 GB). Supports runtime `compute_type="int8"` on CPU and `float16` / `int8_float16` on GPU.

```python
from faster_whisper import WhisperModel

# CPU: device="cpu", compute_type="int8" | GPU: device="cuda", compute_type="float16"
model = WhisperModel("{REPO_FP16}", device="cpu", compute_type="int8")

segments, info = model.transcribe(
    "sample_sindhi.wav",
    language="sd",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False,
    no_repeat_ngram_size=6,
    repetition_penalty=1.05,
)
print(" ".join(s.text.strip() for s in segments))
```""",
)

write_readme(
    CT2_INT8_DIR,
    "Faster-Whisper Medium — Sindhi (CTranslate2 INT8)",
    "ctranslate2",
    f"""Pre-quantized `int8` CTranslate2 weights (~770 MB download, ~1.5–2 GB RAM on CPU).

```python
from faster_whisper import WhisperModel

model = WhisperModel("{REPO_INT8}", device="cpu", compute_type="int8")

segments, info = model.transcribe(
    "sample_sindhi.wav",
    language="sd",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False,
    no_repeat_ngram_size=6,
    repetition_penalty=1.05,
)
print(" ".join(s.text.strip() for s in segments))
```""",
)

api = HfApi(token=HF_TOKEN)
targets = [
    (REPO_HF,   MERGED_DIR,   "Upload v1 merged Whisper-medium Sindhi FP16 (19.97% FLEURS WER)"),
    (REPO_FP16, CT2_FP16_DIR, "Upload v1 CTranslate2 FP16 faster-whisper Sindhi"),
    (REPO_INT8, CT2_INT8_DIR, "Upload v1 CTranslate2 INT8 faster-whisper Sindhi"),
]

for repo_id, folder, msg in targets:
    print(f"Creating/updating {repo_id} (private={PRIVATE})...", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=PRIVATE, exist_ok=True)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo_id,
        repo_type="model",
        commit_message=msg,
    )
    print(f"Uploaded -> https://huggingface.co/{repo_id}", flush=True)
