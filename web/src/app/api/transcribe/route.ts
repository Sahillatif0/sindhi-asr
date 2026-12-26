import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(request: NextRequest) {
  try {
    const formData = await request.formData();
    const audioFile = formData.get("audio") as File | null;
    if (!audioFile) {
      return NextResponse.json({ error: "No audio file provided." }, { status: 400 });
    }

    const customEndpoint = (formData.get("customEndpoint") as string | null)?.trim() || "";
    const clientHfToken = (formData.get("hfToken") as string | null)?.trim() || "";
    const beamSize = (formData.get("beamSize") as string | null) || "5";
    const noRepeatNgramSize = (formData.get("noRepeatNgramSize") as string | null) || "6";
    const repetitionPenalty = (formData.get("repetitionPenalty") as string | null) || "1.05";
    const vadFilter = (formData.get("vadFilter") as string | null) || "true";
    const withoutTimestamps = (formData.get("withoutTimestamps") as string | null) || "true";

    const backendUrl = customEndpoint || process.env.ASR_BACKEND_URL || "";
    const hfToken = clientHfToken || process.env.HF_TOKEN || "";

    const t0 = Date.now();

    // 1. Custom FastAPI / Colab / OCI / Dedicated Endpoint
    if (backendUrl) {
      const forwardForm = new FormData();
      forwardForm.append("audio", audioFile, audioFile.name || "recording.wav");
      forwardForm.append("beam_size", beamSize);
      forwardForm.append("no_repeat_ngram_size", noRepeatNgramSize);
      forwardForm.append("repetition_penalty", repetitionPenalty);
      forwardForm.append("vad_filter", vadFilter);
      forwardForm.append("without_timestamps", withoutTimestamps);

      const headers: Record<string, string> = {};
      if (hfToken) headers["Authorization"] = `Bearer ${hfToken}`;

      const res = await fetch(backendUrl, {
        method: "POST",
        headers,
        body: forwardForm,
      });

      if (!res.ok) {
        const errText = await res.text();
        return NextResponse.json(
          { error: `Backend returned ${res.status}: ${errText.slice(0, 300)}` },
          { status: 502 }
        );
      }

      const data = await res.json();
      const text = data.text || data.transcription || data.output || "";
      return NextResponse.json({
        text,
        inferenceSec: Number(((Date.now() - t0) / 1000).toFixed(2)),
        provider: "custom-endpoint",
      });
    }

    // 2. Hugging Face Inference API fallback (if HF_TOKEN provided)
    if (hfToken) {
      const bytes = await audioFile.arrayBuffer();
      const res = await fetch(
        "https://router.huggingface.co/hf-inference/models/sahillatif0/whisper-medium-sindhi",
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${hfToken}`,
            "Content-Type": audioFile.type || "audio/wav",
          },
          body: bytes,
        }
      );

      if (!res.ok) {
        const errText = await res.text();
        return NextResponse.json(
          {
            error: `Hugging Face Inference returned ${res.status}. Configure a dedicated GPU/CPU endpoint in Settings for guaranteed live inference.`,
            details: errText.slice(0, 260),
          },
          { status: 502 }
        );
      }

      const data = await res.json();
      return NextResponse.json({
        text: data.text || "",
        inferenceSec: Number(((Date.now() - t0) / 1000).toFixed(2)),
        provider: "hf-inference",
      });
    }

    // 3. No live inference backend configured
    return NextResponse.json(
      {
        error:
          "No live inference backend is connected yet. Open Settings (top-right gear) to paste your FastAPI / Colab / OCI endpoint URL or Hugging Face token, or explore the 4 pre-verified real Sindhi clips in the Samples tab.",
        needsBackend: true,
      },
      { status: 503 }
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unexpected transcription error";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
