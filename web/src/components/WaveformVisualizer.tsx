"use client";

import React, { useEffect, useRef } from "react";

interface WaveformVisualizerProps {
  stream: MediaStream | null;
  isRecording: boolean;
  isPlaying: boolean;
  accentColor?: string;
}

export function WaveformVisualizer({
  stream,
  isRecording,
  isPlaying,
  accentColor = "#0071e3",
}: WaveformVisualizerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let audioCtx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let dataArray: Uint8Array<ArrayBuffer> | null = null;

    if (isRecording && stream) {
      audioCtx = new AudioContext();
      const source = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);
      dataArray = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
    }

    const bars = 48;
    const draw = (time: number) => {
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const gap = 3;
      const barWidth = Math.max(2, (width - gap * (bars - 1)) / bars);
      const midY = height / 2;

      if (analyser && dataArray) {
        analyser.getByteFrequencyData(dataArray);
      }

      for (let i = 0; i < bars; i++) {
        let amp = 0.08;
        if (isRecording && dataArray) {
          const idx = Math.floor((i / bars) * (dataArray.length * 0.7));
          amp = Math.max(0.08, dataArray[idx] / 255);
        } else if (isPlaying) {
          const wave1 = Math.sin(time * 0.006 + i * 0.38) * 0.35 + 0.4;
          const wave2 = Math.cos(time * 0.009 - i * 0.22) * 0.25 + 0.3;
          const envelope = Math.sin((i / (bars - 1)) * Math.PI);
          amp = Math.max(0.1, (wave1 * 0.6 + wave2 * 0.4) * (0.4 + envelope * 0.6));
        } else {
          const envelope = Math.sin((i / (bars - 1)) * Math.PI);
          amp = 0.08 + envelope * 0.14 * (0.6 + 0.4 * Math.sin(i * 0.7));
        }

        const barHeight = Math.max(4, amp * (height - 10));
        const x = i * (barWidth + gap);
        const y = midY - barHeight / 2;

        ctx.fillStyle = isRecording
          ? "#ff3b30"
          : isPlaying
          ? accentColor
          : "rgba(134, 134, 139, 0.38)";

        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, 999);
        ctx.fill();
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafId);
      if (audioCtx) {
        audioCtx.close().catch(() => {});
      }
    };
  }, [stream, isRecording, isPlaying, accentColor]);

  return (
    <canvas
      ref={canvasRef}
      className="h-14 w-full block"
      aria-label="Audio waveform visualizer"
    />
  );
}
