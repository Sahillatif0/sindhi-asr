import os
import re
import gc
import time
import json
import inspect
import subprocess
import numpy as np
import torch
from jiwer import cer
from peft import PeftModel
from transformers import (
    WhisperProcessor,
    WhisperTokenizerFast,
    WhisperForConditionalGeneration,
)

BASE_MODEL     = "openai/whisper-medium"
ADAPTER_DIR    = "/content/drive/MyDrive/sindhi_asr_models/whisper_medium_lora_runB_fleurs_rasa5k/best_adapter"
SANITY_WAV     = "/content/sanity_awr.wav"
EXPORT_ROOT    = "/content/hf_export"
MERGED_DIR     = os.path.join(EXPORT_ROOT, "whisper-medium-sindhi")
CT2_FP16_DIR   = os.path.join(EXPORT_ROOT, "faster-whisper-medium-sindhi")
CT2_INT8_DIR   = os.path.join(EXPORT_ROOT, "faster-whisper-medium-sindhi-int8")
REPORT_PATH    = os.path.join(EXPORT_ROOT, "parity_report.json")

assert os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json")), f"Adapter missing at {ADAPTER_DIR}"
assert os.path.exists(SANITY_WAV), f"Sanity audio missing at {SANITY_WAV}"
os.makedirs(EXPORT_ROOT, exist_ok=True)

# 1. Merge LoRA into standalone FP16 model
print("[1/4] Merging LoRA adapter into standalone FP16 Whisper-medium...", flush=True)
processor = WhisperProcessor.from_pretrained(ADAPTER_DIR, language="sindhi", task="transcribe")
fast_tok  = WhisperTokenizerFast.from_pretrained(BASE_MODEL, language="sindhi", task="transcribe")

load_sig = inspect.signature(WhisperForConditionalGeneration.from_pretrained).parameters
dtype_kw = {"dtype": torch.float16} if "dtype" in load_sig else {"torch_dtype": torch.float16}
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, **dtype_kw)
merged = PeftModel.from_pretrained(base_model, ADAPTER_DIR).merge_and_unload()

merged.config.use_cache = True
merged.generation_config.language = "sindhi"
merged.generation_config.task = "transcribe"
merged.generation_config.forced_decoder_ids = None
merged.generation_config.suppress_tokens = []
merged.generation_config.no_repeat_ngram_size = 6
merged.generation_config.max_new_tokens = 320

os.makedirs(MERGED_DIR, exist_ok=True)
merged.save_pretrained(MERGED_DIR, safe_serialization=True)
processor.save_pretrained(MERGED_DIR)
processor.feature_extractor.to_json_file(os.path.join(MERGED_DIR, "preprocessor_config.json"))
fast_tok.save_pretrained(MERGED_DIR)  # Required so tokenizer.json exists for CTranslate2

required_hf = ["config.json", "generation_config.json", "tokenizer.json", "preprocessor_config.json"]
for fname in required_hf:
    assert os.path.exists(os.path.join(MERGED_DIR, fname)), f"Missing {fname} in {MERGED_DIR}"

# Transcribe sanity clip with PyTorch FP16 before freeing GPU memory
def load_audio_16k(path):
    cmd = ["ffmpeg", "-nostdin", "-threads", "0", "-i", path, "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000", "-"]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0

audio = load_audio_16k(SANITY_WAV)
# Use first 28s for direct 1-to-1 single-window comparison against faster-whisper
clip = audio[: int(28.0 * 16000)]

merged = merged.to("cuda")
merged.eval()
t0 = time.time()
inputs = processor.feature_extractor(clip, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
with torch.inference_mode():
    pred_ids = merged.generate(
        inputs.input_features.to("cuda", dtype=torch.float16),
        attention_mask=inputs.attention_mask.to("cuda"),
        language="sindhi",
        task="transcribe",
        num_beams=5,
        max_new_tokens=320,
        no_repeat_ngram_size=6,
        repetition_penalty=1.05,
    )
hf_text = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
hf_time = round(time.time() - t0, 2)

del merged, base_model, inputs, pred_ids
gc.collect()
torch.cuda.empty_cache()

# 2. Convert merged model to CTranslate2 (FP16 + INT8)
def run_ct2_convert(out_dir, quant):
    cmd = [
        "ct2-transformers-converter",
        "--model", MERGED_DIR,
        "--output_dir", out_dir,
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
        "--quantization", quant,
        "--force",
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd)
    for req in ["model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"]:
        assert os.path.exists(os.path.join(out_dir, req)), f"Missing {req} in {out_dir}"

print("\n[2/4] Converting to CTranslate2 (float16)...", flush=True)
run_ct2_convert(CT2_FP16_DIR, "float16")

print("\n[3/4] Converting to CTranslate2 (int8)...", flush=True)
run_ct2_convert(CT2_INT8_DIR, "int8")

# 3. 3-Way Parity & Quality Gate
print("\n[4/4] Running faster-whisper parity checks (FP16 GPU & INT8 CPU)...", flush=True)
from faster_whisper import WhisperModel
import soundfile as sf

CLIP_WAV = "/content/sanity_clip_28s.wav"
sf.write(CLIP_WAV, clip, 16000)

def run_fw(model_dir, device, compute_type):
    t0 = time.time()
    m = WhisperModel(model_dir, device=device, compute_type=compute_type)
    segs, _ = m.transcribe(
        clip,
        language="sd",
        task="transcribe",
        beam_size=5,
        without_timestamps=True,
        condition_on_previous_text=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=6,
    )
    txt = " ".join(s.text.strip() for s in segs).strip()
    elapsed = round(time.time() - t0, 2)
    del m
    gc.collect()
    return txt, elapsed

try:
    ct2_fp16_text, ct2_fp16_time = run_fw(CT2_FP16_DIR, "cuda", "float16")
    ct2_fp16_device = "cuda/float16"
except RuntimeError as e:
    print(f"CUDA CT2 unavailable ({e}); falling back to CPU float32 for FP16 model parity...", flush=True)
    ct2_fp16_text, ct2_fp16_time = run_fw(CT2_FP16_DIR, "cpu", "float32")
    ct2_fp16_device = "cpu/float32"
ct2_int8_text, ct2_int8_time = run_fw(CT2_INT8_DIR, "cpu", "int8")

def arabic_script_ratio(s):
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return 0.0
    ar = sum(1 for c in chars if "\u0600" <= c <= "\u06FF")
    return ar / len(chars)

def dir_size_mb(path):
    return round(sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fns in os.walk(path) for f in fns) / (1024 * 1024), 1)

cer_fp16_vs_int8 = round(cer(ct2_fp16_text, ct2_int8_text) * 100, 2)
cer_hf_vs_int8   = round(cer(hf_text, ct2_int8_text) * 100, 2)

report = {
    "clip_duration_s": round(len(clip) / 16000.0, 2),
    "sizes_mb": {
        "whisper_medium_sindhi_fp16": dir_size_mb(MERGED_DIR),
        "faster_whisper_fp16": dir_size_mb(CT2_FP16_DIR),
        "faster_whisper_int8": dir_size_mb(CT2_INT8_DIR),
    },
    "inference_sec": {
        "hf_fp16_gpu": hf_time,
        "ct2_fp16_gpu": ct2_fp16_time,
        "ct2_int8_cpu": ct2_int8_time,
    },
    "parity_cer_pct": {
        "ct2_fp16_vs_ct2_int8": cer_fp16_vs_int8,
        "hf_fp16_vs_ct2_int8": cer_hf_vs_int8,
    },
    "arabic_script_ratio": {
        "hf_fp16": round(arabic_script_ratio(hf_text), 3),
        "ct2_fp16": round(arabic_script_ratio(ct2_fp16_text), 3),
        "ct2_int8": round(arabic_script_ratio(ct2_int8_text), 3),
    },
    "transcripts": {
        "hf_fp16": hf_text,
        "ct2_fp16": ct2_fp16_text,
        "ct2_int8": ct2_int8_text,
    },
}

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\n=== PARITY REPORT ===", flush=True)
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

# Quality Gate: Fail loudly before uploading if quantization corrupted the output
assert report["arabic_script_ratio"]["ct2_int8"] >= 0.70, "INT8 output is not valid Perso-Arabic Sindhi!"
assert cer_fp16_vs_int8 <= 8.0, f"INT8 drifted too far from FP16 (CER={cer_fp16_vs_int8}%)!"
print("\nQUALITY GATE PASSED. Ready for Step 4 (Hugging Face upload).", flush=True)
