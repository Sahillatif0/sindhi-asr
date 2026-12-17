import os
import re
import gc
import glob
import inspect
import torch
import pandas as pd
from tqdm.auto import tqdm
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from jiwer import wer, cer
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

gc.collect()
torch.cuda.empty_cache()

# 1. Paths & Auto-Load from RAM or Local Cache
BASE_MODEL     = "openai/whisper-medium"
RUN_B_DIR      = "/content/drive/MyDrive/sindhi_asr_models/whisper_medium_lora_runB_fleurs_rasa5k"
BEST_RUN_B_DIR = os.path.join(RUN_B_DIR, "best_adapter")
DONE_FLAG      = os.path.join(RUN_B_DIR, "TRAINING_COMPLETE.flag")
LOCAL_CACHE    = "/content/runB_local_cache"

assert os.path.exists("/content/drive/MyDrive"), "Google Drive not mounted—run `colab drivemount` first."
os.makedirs(RUN_B_DIR, exist_ok=True)

if "processor" not in globals():
    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="sindhi", task="transcribe")
if "train_dataset" not in globals():
    train_dataset = load_from_disk(os.path.join(LOCAL_CACHE, "train"))
if "eval_dataset" not in globals():
    eval_dataset = load_from_disk(os.path.join(LOCAL_CACHE, "eval"))
if "rasa_first50" not in globals():
    rasa_first50 = load_from_disk(os.path.join(LOCAL_CACHE, "rasa_first50"))
if "rasa_val" not in globals():
    rasa_val = load_from_disk(os.path.join(LOCAL_CACHE, "rasa_val"))
if "fleurs_test" not in globals():
    fleurs_test = load_from_disk(os.path.join(LOCAL_CACHE, "fleurs_test"))

def normalize_sindhi(text):
    text = str(text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = (
        text.replace("ی", "ي")
            .replace("ۍ", "ي")
            .replace("ے", "ي")
            .replace("ہ", "ه")
            .replace("ھ", "ه")
    )
    text = re.sub(r"[،۔؟\.,!\?;:'\"\-()\[\]{}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# 2. Auto-Configure Precision & Batching for A100 / L4 / T4 (Always Effective Batch = 16)
vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
use_bf16 = vram_gb >= 20.0 and torch.cuda.is_bf16_supported()
in_dtype = torch.bfloat16 if use_bf16 else torch.float16

if vram_gb >= 35.0:       # A100 (40/80 GB)
    TRAIN_BS, GRAD_ACCUM, EVAL_BS, BEAM_BS, NEED_CKPT = 16, 1, 16, 16, False
elif vram_gb >= 20.0:     # L4 (22.5 GB)
    TRAIN_BS, GRAD_ACCUM, EVAL_BS, BEAM_BS, NEED_CKPT = 4, 4, 8, 8, False
else:                     # T4 (15 GB)
    TRAIN_BS, GRAD_ACCUM, EVAL_BS, BEAM_BS, NEED_CKPT = 4, 4, 4, 4, True

print(
    f"Hardware Profile -> VRAM: {vram_gb:.1f} GB | dtype: {in_dtype} | "
    f"train_batch: {TRAIN_BS}x{GRAD_ACCUM}=16 | beam_batch: {BEAM_BS} | grad_ckpt: {NEED_CKPT}"
)

# 3. Helper: Find Latest Valid Checkpoint on Drive (Ignores Partial/Corrupt Saves)
def get_latest_valid_checkpoint(output_dir):
    ckpts = sorted(
        glob.glob(os.path.join(output_dir, "checkpoint-*")),
        key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else -1,
    )
    for ckpt in reversed(ckpts):
        state_ok = os.path.exists(os.path.join(ckpt, "trainer_state.json"))
        opt_ok   = os.path.exists(os.path.join(ckpt, "optimizer.pt"))
        if state_ok and opt_ok:
            return ckpt
    return None

# 4. Train (or Skip Straight to Benchmark if Already Completed)
if os.path.exists(DONE_FLAG) and os.path.exists(os.path.join(BEST_RUN_B_DIR, "adapter_config.json")):
    print(f"Training already finished ({DONE_FLAG} found). Loading saved best_adapter for evaluation...")
    base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=in_dtype)
    eval_model = PeftModel.from_pretrained(base_model, BEST_RUN_B_DIR).merge_and_unload().to("cuda")
else:
    base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=in_dtype)
    base_model.config.use_cache = False
    base_model.generation_config.language = "sindhi"
    base_model.generation_config.task = "transcribe"
    base_model.generation_config.forced_decoder_ids = None
    base_model.generation_config.suppress_tokens = []

    if NEED_CKPT:
        base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        target_dtype: torch.dtype

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(
                input_features, return_attention_mask=True, return_tensors="pt"
            )
            batch["input_features"] = batch["input_features"].to(self.target_dtype)

            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

            if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor, target_dtype=in_dtype)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pairs = [(normalize_sindhi(r), normalize_sindhi(p)) for r, p in zip(label_str, pred_str) if len(normalize_sindhi(r)) > 0]
        refs, hyps = zip(*pairs)
        return {
            "wer": round(wer(list(refs), list(hyps)) * 100, 2),
            "cer": round(cer(list(refs), list(hyps)) * 100, 2),
        }

    # Handle transformers v5 activation_checkpointing vs v4 gradient_checkpointing cleanly
    sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    extra_args = {}
    if NEED_CKPT:
        if "activation_checkpointing" in sig_params:
            extra_args["activation_checkpointing"] = True
        else:
            extra_args["gradient_checkpointing"] = True

    training_args = Seq2SeqTrainingArguments(
        output_dir=RUN_B_DIR,
        per_device_train_batch_size=TRAIN_BS,
        per_device_eval_batch_size=EVAL_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=1.5e-4,
        warmup_steps=115,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        fp16=not use_bf16,
        bf16=use_bf16,
        fp16_full_eval=not use_bf16,
        bf16_full_eval=use_bf16,
        eval_strategy="steps",
        eval_steps=150,          # Save & evaluate to Drive every ~10 min on L4
        save_strategy="steps",
        save_steps=150,
        save_total_limit=3,      # Keeps last 3 Drive checkpoints (~420 MB total)
        logging_steps=25,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        predict_with_generate=True,
        generation_max_length=200,
        generation_num_beams=1,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to="none",
        **extra_args,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    resume_ckpt = get_latest_valid_checkpoint(RUN_B_DIR)
    print(f"Starting Run B training | resume_from_checkpoint = {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    # Save Point 3: Persist best LoRA adapter + completion flag to Drive
    trainer.model.save_pretrained(BEST_RUN_B_DIR)
    processor.save_pretrained(BEST_RUN_B_DIR)
    with open(DONE_FLAG, "w") as f:
        f.write("completed\n")
    print(f"\nSaved Best Run B Adapter to: {BEST_RUN_B_DIR}\n")

    eval_model = trainer.model.merge_and_unload().to("cuda")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

# 5. Save Point 4: Resumable 5-Beam Evaluation Benchmark
eval_model.eval()

def evaluate_split(ds_split, split_label, save_csv, batch_size=BEAM_BS, num_beams=5):
    if os.path.exists(save_csv):
        cached = pd.read_csv(save_csv).fillna("")
        pairs = [(r, p) for r, p in zip(cached["ref_norm"], cached["pred_norm"]) if len(str(r).strip()) > 0]
        r_clean, p_clean = zip(*pairs)
        split_wer = wer(list(r_clean), list(p_clean)) * 100
        split_cer = cer(list(r_clean), list(p_clean)) * 100
        print(f"[CACHED - {split_label}] (n={len(r_clean)}) -> WER: {split_wer:.2f}% | CER: {split_cer:.2f}%")
        return

    preds = []
    n = len(ds_split)
    for start in tqdm(range(0, n, batch_size), desc=f"Evaluating {split_label}"):
        batch = ds_split.select(range(start, min(start + batch_size, n)))
        arrays = [item["array"] for item in batch["audio"]]
        inputs = processor.feature_extractor(
            arrays, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
        )
        input_features = inputs.input_features.to(device="cuda", dtype=in_dtype)
        attention_mask = inputs.attention_mask.to(device="cuda")

        with torch.inference_mode():
            pred_ids = eval_model.generate(
                input_features,
                attention_mask=attention_mask,
                language="sindhi",
                task="transcribe",
                num_beams=num_beams,
                max_new_tokens=200,
            )
        preds.extend(processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        del inputs, input_features, attention_mask, pred_ids
        torch.cuda.empty_cache()

    refs_norm  = [normalize_sindhi(t) for t in ds_split["norm_text"]]
    preds_norm = [normalize_sindhi(p) for p in preds]
    pairs = [(r, p) for r, p in zip(refs_norm, preds_norm) if len(r) > 0]
    r_clean, p_clean = zip(*pairs)

    split_wer = wer(list(r_clean), list(p_clean)) * 100
    split_cer = cer(list(r_clean), list(p_clean)) * 100
    print(f"[{split_label}] (n={len(r_clean)}) -> WER: {split_wer:.2f}% | CER: {split_cer:.2f}%")

    pd.DataFrame({
        "style": ds_split["style"] if "style" in ds_split.column_names else [""] * n,
        "ref_norm": refs_norm,
        "pred_raw": preds,
        "pred_norm": preds_norm,
    }).to_csv(save_csv, index=False, encoding="utf-8-sig")

print("=== Final Run B 5-Beam Benchmark ===")
evaluate_split(rasa_first50, "Rasa First-50 (vs Run A: 37.48% WER / 12.70% CER)", os.path.join(RUN_B_DIR, "eval_rasa_first50.csv"))
evaluate_split(rasa_val,     "Rasa Held-Out Val (500)",                           os.path.join(RUN_B_DIR, "eval_rasa_val500.csv"))
evaluate_split(fleurs_test,  "FLEURS Test (vs Run A: ~35.5% WER)",                os.path.join(RUN_B_DIR, "eval_fleurs_test.csv"))
