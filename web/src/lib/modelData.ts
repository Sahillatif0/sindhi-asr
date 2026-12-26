export type ModelVariantId = "ct2-int8" | "ct2-fp16" | "hf-fp16";

export interface SampleClip {
  id: string;
  title: string;
  subtitle: string;
  domain: string;
  durationSec: number;
  audioUrl: string;
  baseOutput: string;
  baseNote: string;
  outputs: Record<ModelVariantId, { text: string; inferenceSec: number }>;
}

export const SAMPLE_CLIPS: SampleClip[] = [
  {
    id: "awr-radio",
    title: "AWR Sindh Radio Broadcast",
    subtitle: "Unseen Vicholi dialect broadcast speech",
    domain: "Broadcast Radio",
    durationSec: 25.0,
    audioUrl: "/samples/03_awr_radio.wav",
    baseOutput: "ស្ក្ វះទំះ ឡក ហក ះះ",
    baseNote: "Base Whisper hallucinates Khmer script",
    outputs: {
      "hf-fp16": {
        text: "هڪ روحاني گيد سان ڪنداسون ۽ انهن کانپوء ٻارن جي لاء بائبل ڪهاڻي پيش ڪئي ويندي ۽ ساٿيو انهي کانپوء خدا تعاله جو خادم يونس ڀٽي بائبل مقدس مان خدا تعالي جو ڪلام پيش ڏانهن ۽ آخر ۾ هڪ روحاڻي گيد پيو پيو ويندو",
        inferenceSec: 8.94,
      },
      "ct2-fp16": {
        text: "هڪ روحاني گيد سان ڪنداسون ۽ انهي کانپوء ٻارن جي لاء بائبل ڪهاڻي پيش ڪئي ويندي ۽ ساٿيو انهي کان پوء خدا تعالي جو خادم يونس ڀٽي بائبل مقدسما خدا تعالي کي ڪلام پيش ڏانهن ۽ آخر ۾ هڪ روحني گيد پيش ڳيو ويندو",
        inferenceSec: 6.12,
      },
      "ct2-int8": {
        text: "هڪ روحاني گيد سان ڪنداسون ۽ انهي کانپوء ٻارن جي لاء بائبل ڪهاڻي پيش ڪئي ويندي ۽ ساٿيو انهي کان پوء خدا تعاله جو خادم يونس ڀيٽي بائبل مقدس مان خدا تعاله کي ڪلام پيش ڏندا ۽ آخر ۾ هڪ روحاڻي گيد پيش ڀيو ويندو",
        inferenceSec: 43.92,
      },
    },
  },
  {
    id: "formal-sermon",
    title: "Formal Sindhi Discourse",
    subtitle: "Clean formal Pakistani Sindhi speech",
    domain: "Formal Speech",
    durationSec: 25.0,
    audioUrl: "/samples/05_formal_sermon.wav",
    baseOutput: "ḍḤḪḤ ḁḥḪ ḤᶜḤ",
    baseNote: "Base Whisper outputs random Latin diacritics",
    outputs: {
      "hf-fp16": {
        text: "انهن جي ذات ۾ نظر اچي ٿو جتي پاڻ پنهنجي عمل سان ان جو اظهار فرمايائون اتي ڪيترن ئي موقعن تي نصيحت فرمائائون ته جيڪڏهن الله تعالي جا فضل حاصل ڪرڻ چاهيو ٿا ته پنهجي اندر هي صفت پيدا ڪيو پنهانجي ڀائرن جي غلطين جي پرده پوشي",
        inferenceSec: 7.42,
      },
      "ct2-fp16": {
        text: "انهن جي ذات ۾ نظر اچي ٿو جتي پاڻ پنهنجي عمل سان ان جو اظهار فرمايائون اتي ڪيترن ئي موقعن تي نصيحت فرمائائون ته جيڪڏهن الله تعالي جا فضل حاصل ڪرڻ چاهيو ٿا ته پنهجي اندر هي صفت پيدا ڪيو پنهانجي ڀائرن جي غلطين جي پرده پوشي",
        inferenceSec: 5.38,
      },
      "ct2-int8": {
        text: "انهن جي ذات ۾ نظر اچي ٿو جتي پاڻ پنهنجي عمل سان ان جو اظهار فرمايائون اتي ڪيترن ئي موقعن تي نصيحت فرمائائون ته جيڪڏهن الله تعالي جا فضل حاصل ڪرڻ چاهيو ٿا ته پنهجي اندر هي صفت پيدا ڪيو پنهانجي ڀائرن جي غلطين جي پرده پوشي",
        inferenceSec: 39.8,
      },
    },
  },
  {
    id: "silencio-karachi",
    title: "Karachi Spontaneous Speech",
    subtitle: "Natural conversational free speech (Silencio)",
    domain: "Conversational",
    durationSec: 25.0,
    audioUrl: "/samples/07_silencio_karachi.wav",
    baseOutput:
      "जी बिल्कुल मेवा खाइंदा हैं। जेके भी मौसम अरा मइवा हूँदायां बड़ी शोकाजां खाहिंधाय। आइं ऐसां के भुए मइयावा कहाँणा में बलकल मज़ोहीद।",
    baseNote: "Base Whisper outputs distorted Devanagari Hindi",
    outputs: {
      "hf-fp16": {
        text: "جي بلڪل ميوا کائيندا آهيون جيڪي به موسم وارا ميوا هوندا آهن وڏي شوڪزان کائيندائيون آهن ۽ اسان کي اهو ميوا کاڻڻ ۾ بلقل مزو ايندو آهي ۽ ڪوشش ڪندي آهيو ته گهڻي کان گهٽ ميوا خائونجي کان اهو نه جي موسم هجي ڇا کائڻ ته مي",
        inferenceSec: 8.11,
      },
      "ct2-fp16": {
        text: "جي بلڪل ميوا کائيندا آهيون جيڪي به موسم وارا ميوا هوندا آهن وڏي شوڪزان کائيندائيون آهن ۽ اسان کي اهو ميوا کاڻڻ ۾ بلقل مزو ايندو آهي ۽ ڪوشش ڪندي آهيو ته گهڻي کان گهٽ ميوا خائونجي کان اهو نه جي موسم هجي ڇا کائڻ ته مي",
        inferenceSec: 5.9,
      },
      "ct2-int8": {
        text: "جي بلڪل ميوا کائيندا آهيون جيڪي به موسم وارا ميوا هوندا آهن وڏي شوڪزان کائيندائيون آهن ۽ اسان کي اهو ميوا کاڻڻ ۾ بلقل مزو ايندو آهي ۽ ڪوشش ڪندي آهيو ته گهڻي کان گهٽ ميوا خائونجي کان اهو نه جي موسم هجي ڇا کائڻ ته مي",
        inferenceSec: 42.1,
      },
    },
  },
  {
    id: "kachehri-podcast",
    title: "Kachehri AI Podcast",
    subtitle: "Fast code-switched Sindhi + English discussion",
    domain: "Podcast (Hard)",
    durationSec: 25.0,
    audioUrl: "/samples/01_kachehri_ai.wav",
    baseOutput: "How do you think?",
    baseNote: "Base Whisper drops 95% of speech & switches to English",
    outputs: {
      "hf-fp16": {
        text: "هاڻي هن کي اسٽرڪچر ڪيئ ڪجهه هن ڊسڪشن کي رکيش هون آهي هاڊيو تنگ هن ۽ ايفري وڊي ٽاپٽي کي ڪئين اسٽريٽس ڪرڻ سگهيو ته ڪنهن بيڪ ڊائون ڪڍجي هن جي فلڪمنٽ ۾ پهچجيت پوء اسان وڙهيون هن مٿ",
        inferenceSec: 7.85,
      },
      "ct2-fp16": {
        text: "هاڻي هن کي اسٽرڪچر ڪيئ ڪجهه هن ڊسڪشن کي رکيش هون آهي هاڊيو تنگ هن ۽ ايفري وڊي ٽاپٽي کي ڪئين اسٽريٽس ڪرڻ سگهيو ته ڪنهن بيڪ ڊائون ڪڍجي هن جي فلڪمنٽ ۾ پهچجيت پوء اسان وڙهيون هن مٿ",
        inferenceSec: 5.71,
      },
      "ct2-int8": {
        text: "هاڻي هن کي اسٽرڪچر ڪيئ ڪجهه هن ڊسڪشن کي رکيش هون آهي هاڊيو تنگ هن ۽ ايفري وڊي ٽاپٽي کي ڪئين اسٽريٽس ڪرڻ سگهيو ته ڪنهن بيڪ ڊائون ڪڍجي هن جي فلڪمنٽ ۾ پهچجيت پوء اسان وڙهيون هن مٿ",
        inferenceSec: 41.3,
      },
    },
  },
];

export interface ModelVariant {
  id: ModelVariantId;
  name: string;
  repoId: string;
  format: string;
  sizeLabel: string;
  ramLabel: string;
  hardware: string;
  badge: string;
  url: string;
}

export const MODEL_VARIANTS: ModelVariant[] = [
  {
    id: "ct2-int8",
    name: "Faster-Whisper INT8",
    repoId: "sahillatif0/faster-whisper-medium-sindhi-int8",
    format: "CTranslate2 (int8)",
    sizeLabel: "738.3 MB",
    ramLabel: "~1.5–2 GB RAM",
    hardware: "CPU / Edge / Low-VRAM",
    badge: "Smallest Download",
    url: "https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi-int8",
  },
  {
    id: "ct2-fp16",
    name: "Faster-Whisper FP16",
    repoId: "sahillatif0/faster-whisper-medium-sindhi",
    format: "CTranslate2 (float16)",
    sizeLabel: "1.46 GB",
    ramLabel: "~2.5 GB VRAM",
    hardware: "GPU FP16 or CPU INT8",
    badge: "Systran Standard",
    url: "https://huggingface.co/sahillatif0/faster-whisper-medium-sindhi",
  },
  {
    id: "hf-fp16",
    name: "Transformers FP16",
    repoId: "sahillatif0/whisper-medium-sindhi",
    format: "PyTorch safetensors",
    sizeLabel: "1.46 GB",
    ramLabel: "~3.0 GB VRAM",
    hardware: "PyTorch / Fine-Tuning",
    badge: "Base Merged",
    url: "https://huggingface.co/sahillatif0/whisper-medium-sindhi",
  },
];

export const BENCHMARK_SPLITS = [
  {
    label: "ai4bharat/Rasa (Held-Out Val)",
    clips: 500,
    runBWer: 8.22,
    runBCer: 2.35,
    baseWer: 100,
    tag: "Studio Read",
  },
  {
    label: "FLEURS sd_in (Pure Sindhi)",
    clips: 737,
    runBWer: 16.17,
    runBCer: 5.56,
    baseWer: 100,
    tag: "No Latin/Digits",
  },
  {
    label: "Unseen SaUrSiSynth Test",
    clips: 269,
    runBWer: 17.5,
    runBCer: 8.79,
    baseWer: 101.25,
    tag: "Zero-Shot Voices",
  },
  {
    label: "google/fleurs (sd_in Full Test)",
    clips: 980,
    runBWer: 19.97,
    runBCer: 8.6,
    baseWer: 100.53,
    tag: "Primary Benchmark",
  },
];

export const NOISE_SWEEP = [
  { snr: "Clean", wer: 26.03, cer: 10.78, delta: "Baseline", env: "Studio / Quiet Room" },
  { snr: "15 dB", wer: 29.19, cer: 12.58, delta: "+3.16%", env: "Office / Fan Hum" },
  { snr: "10 dB", wer: 33.35, cer: 14.94, delta: "+7.32%", env: "Cafe / Street Traffic" },
  { snr: "5 dB", wer: 40.5, cer: 18.76, delta: "+14.47%", env: "Heavy Background Noise" },
];

export const CODE_SNIPPETS: Record<string, { label: string; install: string; code: string }> = {
  "fw-int8": {
    label: "faster-whisper (INT8 CPU)",
    install: "pip install faster-whisper",
    code: `from faster_whisper import WhisperModel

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
print(" ".join(s.text.strip() for s in segments))`,
  },
  "fw-fp16": {
    label: "faster-whisper (FP16 GPU)",
    install: "pip install faster-whisper",
    code: `from faster_whisper import WhisperModel

model = WhisperModel(
    "sahillatif0/faster-whisper-medium-sindhi",
    device="cuda",
    compute_type="float16",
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
print(" ".join(s.text.strip() for s in segments))`,
  },
  transformers: {
    label: "Transformers (PyTorch)",
    install: "pip install transformers torch librosa soundfile",
    code: `import torch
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
print(result["text"])`,
  },
};

export function normalizeSindhi(text: string): string {
  return String(text)
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/ی/g, "ي")
    .replace(/ۍ/g, "ي")
    .replace(/ے/g, "ي")
    .replace(/ہ/g, "ه")
    .replace(/ھ/g, "ه")
    .replace(/[،۔؟.,!?;:'"\-()\[\]{}]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function arabicScriptRatio(text: string): number {
  const chars = [...text].filter((c) => !/\s/.test(c));
  if (chars.length === 0) return 0;
  const arabic = chars.filter((c) => c >= "\u0600" && c <= "\u06FF").length;
  return arabic / chars.length;
}
