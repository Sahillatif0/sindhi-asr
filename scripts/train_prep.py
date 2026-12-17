import os
import re
import sys
import json
import glob
import subprocess
import importlib.util
import numpy as np
import pandas as pd

# 1. Ensure dependencies exist (works in both Colab UI and colab-cli)
REQUIRED_PKGS = {
    "transformers": "transformers>=4.45.0",
    "peft": "peft>=0.13.0",
    "accelerate": "accelerate>=0.34.0",
    "jiwer": "jiwer",
    "soundfile": "soundfile",
    "librosa": "librosa",
}
missing = [spec for mod, spec in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
if missing:
    print(f"Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import torch
from datasets import (
    load_dataset,
    load_from_disk,
    Dataset,
    DatasetDict,
    Audio,
    concatenate_datasets,
)
from transformers import WhisperProcessor

# 2. Verify GPU & Google Drive mount
assert torch.cuda.is_available(), "No GPU detected—allocate a T4, L4, or A100 runtime first."
props = torch.cuda.get_device_properties(0)
print(f"Connected GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB")

if not os.path.exists("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as exc:
        raise RuntimeError(
            "Google Drive is not mounted. Run `colab drivemount -s <session_name>` from OCI first."
        ) from exc

# 3. Persistent Drive Paths + Fast Local NVMe Cache
BASE_MODEL    = "openai/whisper-medium"
DRIVE_DS_DIR  = "/content/drive/MyDrive/sindhi_asr_datasets"
FLEURS_CACHE  = os.path.join(DRIVE_DS_DIR, "fleurs_sd_in_cache")
RUN_B_DIR     = "/content/drive/MyDrive/sindhi_asr_models/whisper_medium_lora_runB_fleurs_rasa5k"
SPLIT_FILE    = os.path.join(RUN_B_DIR, "split_indices.json")
LOCAL_CACHE   = "/content/runB_local_cache"
SEED          = 42

os.makedirs(DRIVE_DS_DIR, exist_ok=True)
os.makedirs(RUN_B_DIR, exist_ok=True)
os.makedirs(LOCAL_CACHE, exist_ok=True)

processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="sindhi", task="transcribe")

# Fixed Sindhi normalizer (preserves ک U+06A9 distinct from ڪ U+06AA)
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

# 4. SAVE POINT 1: Load FLEURS from Drive cache (or download once & cache)
if os.path.exists(os.path.join(FLEURS_CACHE, "dataset_dict.json")):
    print(f"Loading cached FLEURS from Drive: {FLEURS_CACHE}")
    fleurs_raw = load_from_disk(FLEURS_CACHE)
else:
    print("Downloading google/fleurs (sd_in) once and caching to Drive...")
    try:
        fleurs_raw = load_dataset("google/fleurs", "sd_in")
    except Exception:
        fleurs_raw = load_dataset("google/fleurs", data_dir="sd_in", revision="refs/convert/parquet")
    fleurs_raw.save_to_disk(FLEURS_CACHE)
    print(f"Cached FLEURS to Drive: {FLEURS_CACHE}")

fleurs_text_col = "transcription" if "transcription" in fleurs_raw["train"].column_names else "raw_transcription"

def prep_fleurs_split(ds_split, split_name):
    ds_split = ds_split.cast_column("audio", Audio(sampling_rate=16000)).select_columns(["audio", fleurs_text_col])
    return ds_split.map(
        lambda x: {"norm_text": normalize_sindhi(x[fleurs_text_col]), "source": "fleurs", "style": split_name},
        remove_columns=[fleurs_text_col],
    )

fleurs_train = prep_fleurs_split(fleurs_raw["train"], "FLEURS_TRAIN")
fleurs_val   = prep_fleurs_split(fleurs_raw["validation"], "FLEURS_VAL")
fleurs_test  = prep_fleurs_split(fleurs_raw["test"], "FLEURS_TEST")

# 5. Locate 5k Perso-Arabic CSV & Full Rasa Arrow Dataset (Verified by Filename Match)
csv_candidates = [
    os.path.join(DRIVE_DS_DIR, "rasa_sindhi_5k_perso_arabic.csv"),
    "/content/rasa_sindhi_5k_perso_arabic.csv",
] + sorted(glob.glob("/content/drive/MyDrive/**/rasa_sindhi_5k_perso_arabic.csv", recursive=True))
csv_candidates = [p for p in csv_candidates if os.path.exists(p)]
assert csv_candidates, "Could not find rasa_sindhi_5k_perso_arabic.csv on Drive or /content."
RASA_CSV_5K = csv_candidates[0]

df_5k = pd.read_csv(RASA_CSV_5K)
assert len(df_5k) == 5000, f"Expected 5000 rows in {RASA_CSV_5K}, got {len(df_5k)}"
target_filenames = set(df_5k["filename"].tolist()) if "filename" in df_5k.columns else set()

def try_load_rasa_candidate(folder):
    if os.path.abspath(folder).startswith(os.path.abspath(FLEURS_CACHE)):
        return None
    try:
        if os.path.exists(os.path.join(folder, "dataset_info.json")) or os.path.exists(os.path.join(folder, "dataset_dict.json")):
            obj = load_from_disk(folder)
        else:
            arrows = sorted(glob.glob(os.path.join(folder, "*.arrow")))
            if not arrows:
                return None
            obj = concatenate_datasets([Dataset.from_file(f) for f in arrows])

        if isinstance(obj, DatasetDict):
            # Prefer a split with >= 5000 rows; otherwise merge all splits
            if "train" in obj and len(obj["train"]) >= 5000:
                obj = obj["train"]
            else:
                biggest = max(obj.values(), key=len)
                obj = biggest if len(biggest) >= 5000 else concatenate_datasets(list(obj.values()))
        return obj if len(obj) >= 5000 else None
    except Exception:
        return None

candidate_dirs = sorted(set(
    [os.path.join(DRIVE_DS_DIR, "rasa_sindhi_16k")]
    + [os.path.dirname(p) for p in glob.glob("/content/drive/MyDrive/**/dataset_info.json", recursive=True)]
    + [os.path.dirname(p) for p in glob.glob("/content/drive/MyDrive/**/dataset_dict.json", recursive=True)]
    + [os.path.dirname(p) for p in glob.glob("/content/drive/MyDrive/**/*.arrow", recursive=True)]
))

rasa_ds, chosen_dir = None, None
for d in candidate_dirs:
    if not os.path.exists(d):
        continue
    ds_cand = try_load_rasa_candidate(d)
    if ds_cand is None:
        continue
    # Strictly verify filename overlap so we NEVER load a 200-row sample or wrong dataset
    if target_filenames and "filename" in ds_cand.column_names:
        cand_fns = set(ds_cand["filename"])
        if target_filenames.issubset(cand_fns):
            rasa_ds, chosen_dir = ds_cand, d
            break
    elif "rasa" in d.lower() and (rasa_ds is None or len(ds_cand) > len(rasa_ds)):
        rasa_ds, chosen_dir = ds_cand, d

assert rasa_ds is not None, (
    f"No Rasa Arrow dataset containing all 5,000 clips found under /content/drive/MyDrive. Checked: {candidate_dirs}"
)
print(f"Verified full Rasa Arrow dataset: {chosen_dir} ({len(rasa_ds)} rows)")

# Align exact 5,000 audio rows to df_5k order
if "filename" in rasa_ds.column_names and "filename" in df_5k.columns:
    if list(rasa_ds.select(range(5000))["filename"]) == df_5k["filename"].tolist():
        rasa_5k = rasa_ds.select(range(5000))
    else:
        fn_to_idx = {fn: i for i, fn in enumerate(rasa_ds["filename"])}
        rasa_5k = rasa_ds.select([fn_to_idx[fn] for fn in df_5k["filename"]])
else:
    rasa_5k = rasa_ds.select(range(5000))

rasa_5k = rasa_5k.cast_column("audio", Audio(sampling_rate=16000))
df_5k["norm_text"] = df_5k["sindhi_perso_arabic"].apply(normalize_sindhi)
df_5k["style"] = df_5k["style"].fillna("UNKNOWN").astype(str) if "style" in df_5k.columns else "RASA"

# 6. SAVE POINT 2: Load or Create Locked 4,500 Train / 500 Val Split Indices on Drive
if os.path.exists(SPLIT_FILE):
    with open(SPLIT_FILE, "r") as f:
        splits = json.load(f)
    train_indices = splits["train_indices"]
    val_indices   = splits["val_indices"]
    print(f"Loaded locked split indices from Drive: {SPLIT_FILE}")
else:
    rng = np.random.default_rng(SEED)
    val_set = set(range(50))  # Keep rows 0..49 in val for exact Run A comparison
    remaining_df = df_5k.iloc[50:]
    for _, grp in remaining_df.groupby("style"):
        n_take = max(1, round(450 * len(grp) / len(remaining_df)))
        chosen = rng.choice(grp.index.to_numpy(), size=min(n_take, len(grp)), replace=False)
        val_set.update(chosen.tolist())

    val_indices = sorted(val_set)
    if len(val_indices) > 500:
        extra = [i for i in val_indices if i >= 50]
        drop = set(rng.choice(extra, size=len(val_indices) - 500, replace=False).tolist())
        val_indices = [i for i in val_indices if i not in drop]
    elif len(val_indices) < 500:
        pool = [i for i in range(50, 5000) if i not in val_set]
        val_indices = sorted(val_indices + rng.choice(pool, size=500 - len(val_indices), replace=False).tolist())

    val_set = set(val_indices)
    train_indices = [i for i in range(5000) if i not in val_set]
    with open(SPLIT_FILE, "w") as f:
        json.dump({"train_indices": train_indices, "val_indices": val_indices}, f)
    print(f"Saved locked split indices to Drive: {SPLIT_FILE}")

rasa_5k_clean = (
    rasa_5k.select_columns(["audio"])
    .add_column("norm_text", df_5k["norm_text"].tolist())
    .add_column("source", ["rasa"] * 5000)
    .add_column("style", df_5k["style"].tolist())
)

rasa_train   = rasa_5k_clean.select(train_indices)
rasa_val     = rasa_5k_clean.select(val_indices)
rasa_first50 = rasa_5k_clean.select(range(50))

# 7. Fast Batched Feature Extraction -> Save to Local NVMe SSD (Ready for Cell 2)
def prepare_features_batched(batch):
    arrays = [a["array"] for a in batch["audio"]]
    durations = [len(a) / 16000.0 for a in arrays]
    feats = processor.feature_extractor(arrays, sampling_rate=16000).input_features
    labels = processor.tokenizer(batch["norm_text"]).input_ids
    return {
        "duration": durations,
        "input_features": list(feats),
        "labels": labels,
    }

def is_valid_example(ex):
    return 0.5 <= ex["duration"] <= 30.0 and len(ex["norm_text"].strip()) > 0 and len(ex["labels"]) <= 448

if os.path.exists(os.path.join(LOCAL_CACHE, "train", "dataset_info.json")):
    print(f"Loading pre-extracted features from local cache: {LOCAL_CACHE}")
    train_dataset = load_from_disk(os.path.join(LOCAL_CACHE, "train"))
    eval_dataset  = load_from_disk(os.path.join(LOCAL_CACHE, "eval"))
else:
    print("Extracting log-mel features (batched)...")
    train_dataset = (
        concatenate_datasets([fleurs_train, rasa_train])
        .shuffle(seed=SEED)
        .map(prepare_features_batched, batched=True, batch_size=32, remove_columns=["audio"])
        .filter(is_valid_example)
    )
    eval_dataset = (
        concatenate_datasets([
            fleurs_val.shuffle(seed=SEED).select(range(min(150, len(fleurs_val)))),
            rasa_val.shuffle(seed=SEED).select(range(min(150, len(rasa_val)))),
        ])
        .map(prepare_features_batched, batched=True, batch_size=32, remove_columns=["audio"])
        .filter(is_valid_example)
    )
    train_dataset.save_to_disk(os.path.join(LOCAL_CACHE, "train"))
    eval_dataset.save_to_disk(os.path.join(LOCAL_CACHE, "eval"))

# Save lightweight raw-audio eval splits locally so Cell 2 can run standalone on this VM
rasa_first50.save_to_disk(os.path.join(LOCAL_CACHE, "rasa_first50"))
rasa_val.save_to_disk(os.path.join(LOCAL_CACHE, "rasa_val"))
fleurs_test.save_to_disk(os.path.join(LOCAL_CACHE, "fleurs_test"))

print(f"\nCELL 1 COMPLETE -> Train: {len(train_dataset)} | Fast Val: {len(eval_dataset)}")
