"use client";

import { useEffect, useState } from "react";

interface Props {
  url: string;
  progress: number;
}

const empty = Array<number>(160).fill(0);

export function WaveformVisualizer({ url, progress }: Props) {
  const [bars, setBars] = useState(empty);

  useEffect(() => {
    setBars(empty);
    if (!window.AudioContext || !url.startsWith("/samples/")) return;
    const context = new AudioContext();
    const controller = new AbortController();
    const { signal } = controller;
    // Keep native playback available even for large or unsupported files.
    const load = async () => {
      const response = await fetch(url, { signal });
      if (!response.ok || Number(response.headers.get("content-length")) > 16_000_000) return;
      const buffer = await context.decodeAudioData(await response.arrayBuffer());
      if (signal.aborted) return;
      const samples = buffer.getChannelData(0);
      const stride = samples.length / empty.length;
      const peaks = empty.map((_, i) => {
        let energy = 0;
        for (let j = Math.floor(i * stride); j < Math.floor((i + 1) * stride); j++) {
          energy += samples[j] ** 2;
        }
        return Math.sqrt(energy / stride);
      });
      const max = Math.max(0.001, ...peaks);
      setBars(peaks.map(peak => peak / max));
    };
    load().catch(() => {}).finally(() => {
      if (!signal.aborted) void context.close();
    });
    return () => {
      controller.abort();
      if (context.state !== "closed") void context.close();
    };
  }, [url]);

  return (
    <svg viewBox="0 0 960 80" preserveAspectRatio="none" className="block h-16 w-full" aria-hidden>
      {bars.map((peak, i) => {
        const h = 4 + peak * 66;
        return <rect key={i} x={6*i+1} y={40-h/2} width="4" height={h} rx="2"
          fill={i < progress * bars.length ? "var(--accent)" : "currentColor"}
          opacity={i < progress * bars.length ? 1 : 0.24} />;
      })}
    </svg>
  );
}
