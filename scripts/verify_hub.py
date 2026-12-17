import os
import soundfile as sf
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

local_dl = snapshot_download(
    repo_id=f"{os.environ['HF_USERNAME'].strip()}/faster-whisper-medium-sindhi-int8",
    token=os.environ["HF_TOKEN"].strip(),
    local_dir="/content/verify_hub_int8",
)
audio_arr, _ = sf.read("/content/sanity_clip_28s.wav", dtype="float32")
m = WhisperModel(local_dl, device="cpu", compute_type="int8")
segs, _ = m.transcribe(
    audio_arr,
    language="sd",
    beam_size=5,
    without_timestamps=True,
    no_repeat_ngram_size=6,
)
out = " ".join(s.text.strip() for s in segs).strip()
assert len(out) > 20, "Round-trip HF transcription returned empty output!"
print("ROUND-TRIP HUB VERIFICATION PASSED:", out, flush=True)
