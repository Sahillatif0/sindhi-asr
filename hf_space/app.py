import os
import time
import subprocess
import numpy as np
import gradio as gr
from faster_whisper import WhisperModel

MODEL_ID = "sahillatif0/faster-whisper-medium-sindhi-int8"
model = WhisperModel(MODEL_ID, device="cpu", compute_type="int8")


def load_audio_16k(path: str) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0", "-i", path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000", "-",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def transcribe(audio_path: str, beam_size: int = 5, vad_filter: bool = True):
    if not audio_path:
        return "", "Please record or upload a Sindhi audio clip."

    t0 = time.time()
    audio = load_audio_16k(audio_path)
    dur_s = len(audio) / 16000.0

    segments, _ = model.transcribe(
        audio,
        language="sd",
        task="transcribe",
        beam_size=int(beam_size),
        without_timestamps=True,
        vad_filter=bool(vad_filter),
        condition_on_previous_text=False,
        no_repeat_ngram_size=6,
        repetition_penalty=1.05,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    elapsed = time.time() - t0
    stats = f"Audio: {dur_s:.1f}s | Inference: {elapsed:.1f}s (CPU INT8, beam={int(beam_size)})"
    return text, stats


EXAMPLES = [
    ["examples/03_awr_radio.wav", 5, True],
    ["examples/05_formal_sermon.wav", 5, True],
]
EXAMPLES = [ex for ex in EXAMPLES if os.path.exists(ex[0])]

CSS = """
#sindhi-output textarea {
    direction: rtl;
    text-align: right;
    font-size: 1.35rem;
    line-height: 2.0;
}
"""

with gr.Blocks(title="Sindhi ASR — Whisper Medium", css=CSS) as demo:
    gr.Markdown(
        """
# 🎙️ Sindhi Speech-to-Text (Perso-Arabic)

Powered by **[`sahillatif0/faster-whisper-medium-sindhi-int8`](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8)** (19.97% FLEURS WER, running on CPU INT8).

**Model Repos:** [PyTorch FP16](https://huggingface.co/sahillatif0/whisper-medium-sindhi) · [CTranslate2 FP16](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi) · [CTranslate2 INT8](https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8)
"""
    )

    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Sindhi Audio",
            )
            with gr.Row():
                beam_slider = gr.Slider(1, 5, value=5, step=1, label="Beam Size (1 = faster, 5 = best accuracy)")
                vad_chk = gr.Checkbox(value=True, label="VAD Silence Filter")
            run_btn = gr.Button("Transcribe", variant="primary")

        with gr.Column():
            text_out = gr.Textbox(
                label="Sindhi Transcription (سنڌي)",
                lines=6,
                elem_id="sindhi-output",
                show_copy_button=True,
            )
            stats_out = gr.Textbox(label="Stats", interactive=False)

    run_btn.click(
        fn=transcribe,
        inputs=[audio_in, beam_slider, vad_chk],
        outputs=[text_out, stats_out],
    )

    if EXAMPLES:
        gr.Examples(
            examples=EXAMPLES,
            inputs=[audio_in, beam_slider, vad_chk],
            outputs=[text_out, stats_out],
            fn=transcribe,
            cache_examples=False,
        )

if __name__ == "__main__":
    demo.launch()
