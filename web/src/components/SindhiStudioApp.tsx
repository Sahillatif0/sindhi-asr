"use client";

import Image from "next/image";
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  Check,
  Copy,
  DownloadSimple,
  GearSix,
  GithubLogo,
  Microphone,
  Moon,
  Pause,
  Play,
  Stop,
  Sun,
  UploadSimple,
  Waveform, PlayCircle, CaretLeft, CaretRight, Info, Columns,
  X,
} from "@phosphor-icons/react";
import {
  arabicScriptRatio,
  BENCHMARK_SPLITS,
  CODE_SNIPPETS,
  MODEL_VARIANTS,
  ModelVariantId,
  NOISE_SWEEP,
  normalizeSindhi,
  SAMPLE_CLIPS,
} from "@/lib/modelData";
import { WaveformVisualizer } from "./WaveformVisualizer";

type InputMode = "samples" | "record" | "upload";
type OutputView = "runb" | "compare";

export function SindhiStudioApp({ serverConfigured }: { serverConfigured: boolean }) {
  const [darkMode, setDarkMode] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Input state
  const [inputMode, setInputMode] = useState<InputMode>("samples");
  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_CLIPS[0].id);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Recording state
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [micStream, setMicStream] = useState<MediaStream | null>(null);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  // Playback state
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(25);

  // Decoding controls
  const [modelVariant, setModelVariant] = useState<ModelVariantId>("ct2-int8");
  const [beamSize, setBeamSize] = useState(5);
  const [noRepeatNgram, setNoRepeatNgram] = useState(6);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.05);
  const [vadFilter, setVadFilter] = useState(true);
  const [withoutTimestamps, setWithoutTimestamps] = useState(true);
  const [normalizeOutput, setNormalizeOutput] = useState(false);

  // Engine settings
  const [customEndpoint, setCustomEndpoint] = useState("");
  const [hfToken, setHfToken] = useState("");

  // Output state
  const [outputView, setOutputView] = useState<OutputView>("runb");
  const [fontStep, setFontStep] = useState<0 | 1 | 2>(1);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState<string | null>(null);
  const [liveLatency, setLiveLatency] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Benchmarks & Code
  const [noiseIdx, setNoiseIdx] = useState(0);
  const [codeTab, setCodeTab] = useState("fw-int8");

  const activeSample = useMemo(
    () => SAMPLE_CLIPS.find((s) => s.id === selectedSampleId) ?? SAMPLE_CLIPS[0],
    [selectedSampleId]
  );

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    if (!isRecording) return;
    const id = window.setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [isRecording]);

  const activeAudioUrl = useMemo(() => {
    if (inputMode === "samples") return activeSample.audioUrl;
    if (inputMode === "record") return recordedUrl;
    return uploadedUrl;
  }, [inputMode, activeSample, recordedUrl, uploadedUrl]);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [activeAudioUrl]);

  useEffect(() => () => { if (uploadedUrl) URL.revokeObjectURL(uploadedUrl); }, [uploadedUrl]);
  useEffect(() => () => { if (recordedUrl) URL.revokeObjectURL(recordedUrl); }, [recordedUrl]);

  const rawText = useMemo(() => {
    if (inputMode === "samples" && liveTranscript === null) {
      return activeSample.outputs[modelVariant].text;
    }
    return liveTranscript ?? "";
  }, [inputMode, activeSample, modelVariant, liveTranscript]);

  const displayedText = useMemo(
    () => (rawText ? (normalizeOutput ? normalizeSindhi(rawText) : rawText) : ""),
    [rawText, normalizeOutput]
  );

  const displayedLatency =
    inputMode === "samples" && liveLatency === null
      ? activeSample.outputs[modelVariant].inferenceSec
      : liveLatency;

  const scriptPurity = displayedText ? Math.round(arabicScriptRatio(displayedText) * 100) : 0;
  const wordCount = displayedText ? displayedText.split(/\s+/).filter(Boolean).length : 0;

  const copyText = (id: string, value: string) => {
    navigator.clipboard.writeText(value);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1600);
  };

  const formatSec = (s: number) =>
    `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

  const startRecording = async () => {
    setErrorMsg(null);
    setLiveTranscript(null);
    try {
      audioRef.current?.pause();
      setLiveLatency(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      setMicStream(stream);
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        setRecordedBlob(blob);
        setRecordedUrl(URL.createObjectURL(blob));
        stream.getTracks().forEach((t) => t.stop());
        setMicStream(null);
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecordSeconds(0);
      setIsRecording(true);
    } catch {
      setErrorMsg("Microphone permission was denied or is unavailable.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const handleFile = (file: File | null) => {
    if (!file) return;
    setErrorMsg(null);
    setLiveTranscript(null);
    setLiveLatency(null);
    setUploadedFile(file);
    setUploadedUrl(URL.createObjectURL(file));
  };

  const togglePlay = () => {
    if (!audioRef.current || !activeAudioUrl) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current.play().catch(() => setErrorMsg("Unable to play this clip."));
    }
  };

  const runTranscription = async () => {
    setErrorMsg(null);

    if (inputMode === "samples" && !configured) {
      setIsTranscribing(true);
      setLiveTranscript(null);
      await new Promise((r) => setTimeout(r, 360));
      setLiveTranscript(activeSample.outputs[modelVariant].text);
      setLiveLatency(activeSample.outputs[modelVariant].inferenceSec);
      setIsTranscribing(false);
      return;
    }

    let fileToSend: Blob | null = null;
    let filename = "audio.wav";

    if (inputMode === "record") {
      if (!recordedBlob) {
        setErrorMsg("Record a clip first before transcribing.");
        return;
      }
      fileToSend = recordedBlob;
      filename = "recording.webm";
    } else if (inputMode === "upload") {
      if (!uploadedFile) {
        setErrorMsg("Select an audio file first.");
        return;
      }
      fileToSend = uploadedFile;
      filename = uploadedFile.name;
    } else {
      const resp = await fetch(activeSample.audioUrl);
      fileToSend = await resp.blob();
      filename = `${activeSample.id}.wav`;
    }

    setIsTranscribing(true);
    try {
      const form = new FormData();
      form.append("audio", fileToSend, filename);
      form.append("modelVariant", modelVariant);
      form.append("beamSize", String(beamSize));
      form.append("noRepeatNgramSize", String(noRepeatNgram));
      form.append("repetitionPenalty", String(repetitionPenalty));
      form.append("vadFilter", String(vadFilter));
      form.append("withoutTimestamps", String(withoutTimestamps));
      if (customEndpoint) form.append("customEndpoint", customEndpoint);
      if (hfToken) form.append("hfToken", hfToken);

      const res = await fetch("/api/transcribe", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        setErrorMsg(data.error || "Transcription failed.");
      } else {
        setLiveTranscript(data.text);
        setLiveLatency(data.inferenceSec);
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Network error.");
    } finally {
      setIsTranscribing(false);
    }
  };

  const exportFile = (ext: "txt" | "json" | "srt") => {
    if (!displayedText) return;
    let content = displayedText;
    let mime = "text/plain;charset=utf-8";
    if (ext === "json") {
      content = JSON.stringify(
        {
          model: MODEL_VARIANTS.find((m) => m.id === modelVariant)?.repoId,
          language: "sd",
          beam_size: beamSize,
          no_repeat_ngram_size: noRepeatNgram,
          repetition_penalty: repetitionPenalty,
          text: displayedText,
        },
        null,
        2
      );
      mime = "application/json;charset=utf-8";
    } else if (ext === "srt") {
      content = `1\n00:00:00,000 --> 00:00:${String(Math.round(duration || 25)).padStart(2, "0")},000\n${displayedText}\n`;
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([content], { type: mime }));
    a.download = `sindhi_transcript.${ext}`;
    a.click();
  };

  const sindhiSizeClass =
    fontStep === 0
      ? "text-[19px] leading-[2.15]"
      : fontStep === 2
      ? "text-[26px] sm:text-[36px] leading-[2.25]"
      : "text-[22px] sm:text-[29px] leading-[1.95]";

  const activeVariantObj = MODEL_VARIANTS.find((m) => m.id === modelVariant)!;
  const [speed, setSpeed] = useState(1);
  const sampleIndex = SAMPLE_CLIPS.indexOf(activeSample);
  const configured = serverConfigured || Boolean(customEndpoint.trim() || hfToken.trim());
  const changeSource = (mode: InputMode, index = sampleIndex) => {
    setInputMode(mode);
    setSelectedSampleId(SAMPLE_CLIPS[(index + SAMPLE_CLIPS.length) % SAMPLE_CLIPS.length].id);
    setLiveTranscript(null);
    setLiveLatency(null);
    setErrorMsg(null);
  };

  return (
    <div className="min-h-dvh">
      <header className="studio-line mx-auto max-w-[1240px] px-4 sm:px-8">
        <nav className="studio-line w-full border-b border-[var(--border-strong)] py-3 text-sm sm:text-base">
          <a href="#studio" className="mr-auto flex items-center gap-2 text-lg sm:text-2xl font-extrabold tracking-tight">
            <Waveform weight="bold" size={32} color="var(--accent)" />Sindhi Studio
          </a>
          <a className="studio-action" href="#benchmarks" aria-label="About the model"><Info className="sm:hidden"/><span className="hidden sm:inline">About the model</span></a>
          <a className="studio-action" href="https://github.com/Sahillatif0/sindhi-asr" aria-label="GitHub"><GithubLogo weight="fill"/><span className="hidden sm:inline">GitHub</span><ArrowUpRight className="hidden sm:block"/></a>
          <button className="studio-action" aria-label="Settings" onClick={() => setSettingsOpen(true)}><GearSix/></button>
        </nav>
      </header>
      <main className="mx-auto max-w-[1240px] px-4 sm:px-8 pb-20 space-y-20">
        <section id="studio">
          <div className="grid grid-cols-[1fr_32%] items-center py-6 sm:py-3">
            <div>
              <h1 className="studio-title">Sindhi speech to text</h1>
              <p className="hidden sm:block mt-4 text-[clamp(16px,1.85vw,25px)] text-[var(--text-secondary)]">Play a sample to see how Whisper writes spoken Sindhi.</p>
            </div>
            <Image src="/kingfisher.png" alt="" width={1536} height={1024} priority />
            <p className="sm:hidden col-span-2 mt-3 text-[var(--text-secondary)]">Play a sample to see how Whisper writes spoken Sindhi.</p>
          </div>
          <div className="studio-line flex-wrap mb-4 text-lg">
            {([["samples","Samples",PlayCircle],["record","Record",Microphone],["upload","Upload",UploadSimple]] as const).map(([mode,label,Icon]) => (
              <button key={mode} className="studio-action studio-tab" aria-pressed={inputMode===mode}
                disabled={isRecording || isTranscribing} onClick={() => changeSource(mode)}>
                <Icon weight={inputMode===mode ? "fill" : "regular"}/>{label}
              </button>
            ))}
            <button className="studio-action sm:ml-auto text-sm text-[var(--text-secondary)]" onClick={() => setSettingsOpen(true)}>
              <GearSix/>{configured ? "Engine settings" : "Live input needs setup"}
            </button>
          </div>
          <div className="studio-panel">
            {inputMode === "samples" && (
              <div className="studio-line studio-row">
                <select className="studio-box min-w-0 truncate mr-auto" aria-label="Select sample" disabled={isTranscribing}
                  value={sampleIndex} onChange={e => changeSource("samples", Number(e.target.value))}>
                  {SAMPLE_CLIPS.map((clip,i) => <option key={clip.id} value={i}>{clip.title}</option>)}
                </select>
                <span className="hidden sm:inline text-[var(--text-secondary)]">{sampleIndex+1} of {SAMPLE_CLIPS.length}</span>
                <div className="flex gap-2">
                  {[-1,1].map(step => <button key={step} className="studio-box" disabled={isTranscribing}
                    aria-label={step<0 ? "Previous sample" : "Next sample"} onClick={() => changeSource("samples",sampleIndex+step)}>
                    {step<0 ? <CaretLeft/> : <CaretRight/>}
                  </button>)}
                </div>
              </div>
            )}
            <fieldset disabled={isTranscribing} className="min-w-0">
                  {inputMode === "record" && (
                    <div className="py-3 space-y-3">
                      <div className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                        Record Sindhi speech from your microphone. Connect a backend in Engine
                        Settings for live inference.
                      </div>
                      <button
                        type="button"
                        onClick={isRecording ? stopRecording : startRecording}
                        className={`w-full h-10 rounded-[10px] text-[13px] font-medium flex items-center justify-center gap-2 transition-colors cursor-pointer ${
                          isRecording
                            ? "bg-[#ff3b30] text-white"
                            : "bg-[var(--text-primary)] text-[var(--bg-surface)]"
                        }`}
                      >
                        {isRecording ? (
                          <>
                            <Stop size={15} weight="fill" />
                            <span>Stop ({formatSec(recordSeconds)})</span>
                          </>
                        ) : (
                          <>
                            <Microphone size={15} weight="fill" />
                            <span>Start Recording</span>
                          </>
                        )}
                      </button>
                    </div>
                  )}

                  {inputMode === "upload" && (
                    <label
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDragging(true);
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setIsDragging(false);
                        handleFile(e.dataTransfer.files?.[0] ?? null);
                      }}
                      className={`block p-5 rounded-[12px] border border-dashed text-center transition-colors cursor-pointer ${
                        isDragging
                          ? "border-[var(--accent)] bg-[var(--accent)]/5"
                          : "border-[var(--border-strong)] hover:border-[var(--accent)]"
                      }`}
                    >
                      <input
                        type="file"
                        accept="audio/*"
                        className="hidden"
                        onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
                      />
                      <UploadSimple size={20} className="mx-auto text-[var(--text-secondary)] mb-1.5" />
                      <div className="text-[13px] font-medium truncate">
                        {uploadedFile ? uploadedFile.name : "Choose or drop audio"}
                      </div>
                      <div className="text-[11.5px] text-[var(--text-tertiary)] mt-0.5">
                        WAV, MP3, M4A, OGG, FLAC
                      </div>
                    </label>
                  )}

            </fieldset>
            <audio ref={audioRef} src={activeAudioUrl ?? undefined}
              onTimeUpdate={e => setCurrentTime(e.currentTarget.currentTime)}
              onLoadedMetadata={e => {
                const el = e.currentTarget;
                el.playbackRate = speed;
                if (Number.isFinite(el.duration)) setDuration(el.duration);
              }}
              onDurationChange={e => { if (Number.isFinite(e.currentTarget.duration)) setDuration(e.currentTarget.duration); }}
              onPlay={() => setIsPlaying(true)} onPause={() => setIsPlaying(false)}/>
            {(activeAudioUrl || isRecording) && (
              <div className="studio-line studio-row flex-wrap">
                {!isRecording && <button className="grid place-items-center rounded-full bg-[var(--accent)] text-white size-12 sm:size-16 hover:bg-[var(--accent-hover)]"
                  aria-label={isPlaying ? "Pause" : "Play"} onClick={togglePlay}>
                  {isPlaying ? <Pause size={26} weight="fill"/> : <Play size={26} weight="fill"/>}
                </button>}
                <div className="studio-track relative flex-1 min-w-[130px] sm:min-w-[200px]">
                  <WaveformVisualizer stream={micStream} isRecording={isRecording} url={activeAudioUrl} progress={currentTime/duration}/>
                  {!isRecording && <>
                    <span className="absolute inset-y-0 w-0.5 bg-[var(--accent)] before:absolute before:-left-1 before:size-2.5 before:bg-inherit before:rounded-full" style={{left:Math.min(100,currentTime/duration*100)+"%"}}/>
                    <input type="range" aria-label="Seek audio" className="studio-seek" min="0" max={duration} step="0.01" value={currentTime}
                      onChange={e => { if(audioRef.current) audioRef.current.currentTime = Number(e.target.value); }}/>
                  </>}
                </div>
                {!isRecording && <div className="studio-line ml-auto text-sm tabular-nums text-[var(--text-secondary)]">
                  {formatSec(currentTime)} / {formatSec(duration)}
                  <select aria-label="Playback speed" className="studio-box" value={speed} onChange={e => {
                    setSpeed(Number(e.target.value));
                    if(audioRef.current) audioRef.current.playbackRate = Number(e.target.value);
                  }}>{[0.5,0.75,1,1.25,1.5,2].map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select>
                </div>}
              </div>
            )}
            {errorMsg && <p role="alert" className="py-3 text-red-600">{errorMsg}</p>}
            {(inputMode !== "samples" || configured) && <button className="studio-box mt-4" disabled={isRecording || isTranscribing || !activeAudioUrl}
              onClick={configured ? runTranscription : () => setSettingsOpen(true)}>
              {isTranscribing ? "Transcribing…" : configured ? "Transcribe audio" : "Set up live transcription"}
            </button>}
            <div className="studio-line flex-wrap py-5">
              <h2 className="mr-auto text-xl sm:text-2xl tracking-tight font-bold">Sindhi transcript</h2>
              {displayedText && <div className="studio-line text-sm sm:text-base flex-wrap">
                {inputMode==="samples" && <button className="studio-action" aria-pressed={outputView==="compare"} onClick={() => setOutputView(outputView==="compare"?"runb":"compare")}><Columns/>Compare</button>}
                <button className="studio-action" onClick={() => copyText("transcript",displayedText)}>{copiedId==="transcript"? <><Check/>Copied</>:<><Copy/>Copy</>}</button>
                <label className="studio-action relative focus-within:outline"><DownloadSimple/>Download
                  <select aria-label="Download transcript" className="absolute inset-0 w-full opacity-0" value="" onChange={e => exportFile(e.target.value as "txt"|"json"|"srt")}>
                    <option disabled value="">Download as</option><option value="txt">Text</option><option value="json">JSON</option><option value="srt">SRT</option>
                  </select>
                </label>
              </div>}
            </div>
            {displayedText ? <p className={`font-sindhi pb-5 break-words ${sindhiSizeClass}`} dir="rtl" lang="sd">{displayedText}</p> :
              <p className="pb-6 text-[var(--text-secondary)]" role="status">{isTranscribing ? "Listening to your clip…" : "Your Sindhi text will appear here after transcription."}</p>}
            {outputView==="compare" && inputMode==="samples" && <div className="border-t border-[var(--border-strong)] py-5">
              <h3 className="font-semibold">Original Whisper Medium</h3><p className="text-sm">{activeSample.baseNote}</p>
              <p dir="auto" className="font-sindhi text-2xl mt-4">{activeSample.baseOutput}</p>
            </div>}
          </div>
          <div className="studio-line py-3 flex-wrap text-sm text-[var(--text-secondary)]">
            {displayedText && <span className="mr-auto">{inputMode==="samples" && liveTranscript===null ? "Saved example · " : ""}{wordCount} words · {scriptPurity}% Arabic script · {displayedLatency}s inference</span>}
            <label>Text size <select className="ml-1" value={fontStep} onChange={e => setFontStep(Number(e.target.value) as 0|1|2)}>
              <option value={0}>Small</option><option value={1}>Medium</option><option value={2}>Large</option></select></label>
          </div>
          <details className="border-y border-[var(--border-strong)] py-4">
            <summary className="cursor-pointer">Model and decoding options · {activeVariantObj.repoId.split("/")[1]}</summary>
                <div className="pt-5 border-t border-[var(--border-hairline)] space-y-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-tertiary)]">
                    Decoding Options
                  </div>

                  {/* Model Export Select */}
                  <div className="space-y-1.5">
                    <label className="text-[12px] text-[var(--text-secondary)] block">
                      Model Export
                    </label>
                    <select
                      value={modelVariant}
                      onChange={(e) => {
                        setModelVariant(e.target.value as ModelVariantId);
                        setLiveTranscript(null);
                        setLiveLatency(null);
                      }}
                      className="w-full h-9 px-2.5 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[12.5px] font-medium outline-none cursor-pointer"
                    >
                      <option value="ct2-int8">Faster-Whisper INT8 (738 MB)</option>
                      <option value="ct2-fp16">Faster-Whisper FP16 (1.46 GB)</option>
                      <option value="hf-fp16">Transformers FP16 (1.46 GB)</option>
                    </select>
                  </div>

                  {/* Beam Size */}
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[12px]">
                      <span className="text-[var(--text-secondary)]">Beam Size</span>
                      <span className="font-mono-tech">{beamSize}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={beamSize}
                      onChange={(e) => setBeamSize(Number(e.target.value))}
                      className="mac-slider w-full"
                    />
                  </div>

                  {/* Repetition Penalty */}
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[12px]">
                      <span className="text-[var(--text-secondary)]">Repetition Penalty</span>
                      <span className="font-mono-tech">{repetitionPenalty.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={1.0}
                      max={1.2}
                      step={0.01}
                      value={repetitionPenalty}
                      onChange={(e) => setRepetitionPenalty(Number(e.target.value))}
                      className="mac-slider w-full"
                    />
                  </div>

                  {/* N-Gram Row */}
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="text-[var(--text-secondary)]">No-Repeat N-Gram</span>
                    <div className="flex gap-1">
                      {[4, 6, 8].map((n) => (
                        <button
                          key={n}
                          type="button"
                          onClick={() => setNoRepeatNgram(n)}
                          className={`w-7 h-6 rounded-[6px] font-mono-tech text-[11px] cursor-pointer transition-colors ${
                            noRepeatNgram === n
                              ? "bg-[var(--text-primary)] text-[var(--bg-surface)]"
                              : "bg-[var(--bg-control)] text-[var(--text-secondary)]"
                          }`}
                        >
                          {n}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Clean Toggle Rows */}
                  <div className="space-y-2 pt-1 text-[12px]">
                    <label className="flex items-center justify-between cursor-pointer">
                      <span className="text-[var(--text-secondary)]">VAD Silence Filter</span>
                      <input
                        type="checkbox"
                        checked={vadFilter}
                        onChange={(e) => setVadFilter(e.target.checked)}
                        className="accent-[var(--accent)] w-4 h-4"
                      />
                    </label>
                    <label className="flex items-center justify-between cursor-pointer">
                      <span className="text-[var(--text-secondary)]">Without Timestamps</span>
                      <input
                        type="checkbox"
                        checked={withoutTimestamps}
                        onChange={(e) => setWithoutTimestamps(e.target.checked)}
                        className="accent-[var(--accent)] w-4 h-4"
                      />
                    </label>
                    <label className="flex items-center justify-between cursor-pointer">
                      <span className="text-[var(--text-secondary)]">Normalize Perso-Arabic</span>
                      <input
                        type="checkbox"
                        checked={normalizeOutput}
                        onChange={(e) => setNormalizeOutput(e.target.checked)}
                        className="accent-[var(--accent)] w-4 h-4"
                      />
                    </label>
                  </div>
                </div>

          </details>
        </section>
        {/* Clean Unboxed Benchmarks Section */}
        <section id="benchmarks" className="grid grid-cols-1 lg:grid-cols-12 gap-12 pt-4">
          <div className="lg:col-span-7 space-y-6">
            <div className="space-y-2">
              <div className="text-[12px] font-medium uppercase tracking-wider text-[var(--accent)]">
                5-Beam Evaluation
              </div>
              <h2 className="text-3xl font-semibold tracking-tight">
                From unusable baseline to sub-20% FLEURS WER.
              </h2>
            </div>

            <div className="divide-y divide-[var(--border-hairline)] border-t border-b border-[var(--border-hairline)]">
              {BENCHMARK_SPLITS.map((b) => (
                <div key={b.label} className="py-4 space-y-2.5">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <div>
                      <span className="text-[14.5px] font-medium">{b.label}</span>
                      <span className="ml-2 text-[12px] text-[var(--text-tertiary)]">
                        {b.tag} · n={b.clips}
                      </span>
                    </div>
                    <div className="font-mono-tech text-[13px] flex items-center gap-4">
                      <span className="font-semibold text-[var(--text-primary)]">
                        {b.runBWer.toFixed(2)}% WER
                      </span>
                      <span className="text-[var(--text-secondary)]">
                        {b.runBCer.toFixed(2)}% CER
                      </span>
                    </div>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-[var(--bg-control)] overflow-hidden">
                    <div
                      style={{ width: `${Math.min(100, b.runBWer)}%` }}
                      className="h-full rounded-full bg-[var(--accent)]"
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Right: Noise Stress Sweep */}
          <div className="lg:col-span-5 space-y-6">
            <div className="space-y-2">
              <div className="text-[12px] font-medium uppercase tracking-wider text-[var(--text-tertiary)]">
                Noise Stress Sweep (100 FLEURS Clips)
              </div>
              <h3 className="text-2xl font-semibold tracking-tight">
                Graceful degradation down to 5 dB SNR.
              </h3>
            </div>

            <div className="grid grid-cols-4 gap-1 p-1 rounded-[10px] bg-[var(--bg-control)]">
              {NOISE_SWEEP.map((n, i) => (
                <button
                  key={n.snr}
                  type="button"
                  onClick={() => setNoiseIdx(i)}
                  className={`py-1.5 rounded-[7px] font-mono-tech text-[12px] font-medium transition-all cursor-pointer ${
                    noiseIdx === i
                      ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  {n.snr}
                </button>
              ))}
            </div>

            <div className="pt-2 space-y-4">
              <div className="flex items-center justify-between text-[13px] text-[var(--text-secondary)]">
                <span>{NOISE_SWEEP[noiseIdx].env}</span>
                <span className="font-mono-tech">{NOISE_SWEEP[noiseIdx].delta} vs Clean</span>
              </div>
              <div className="flex items-baseline gap-10">
                <div>
                  <div className="font-mono-tech text-4xl font-semibold tracking-tight">
                    {NOISE_SWEEP[noiseIdx].wer.toFixed(2)}%
                  </div>
                  <div className="text-[12px] text-[var(--text-tertiary)] mt-1">Word Error Rate</div>
                </div>
                <div>
                  <div className="font-mono-tech text-4xl font-semibold tracking-tight text-[var(--text-secondary)]">
                    {NOISE_SWEEP[noiseIdx].cer.toFixed(2)}%
                  </div>
                  <div className="text-[12px] text-[var(--text-tertiary)] mt-1">Char Error Rate</div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Clean Borderless Apple Spec Table (Models) */}
        <section id="models" className="space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <div className="text-[12px] font-medium uppercase tracking-wider text-[var(--accent)]">
                Hugging Face Releases
              </div>
              <h2 className="text-3xl font-semibold tracking-tight">Available formats.</h2>
            </div>
            <div className="text-[13px] text-[var(--text-secondary)]">
              HF FP16 vs. CT2 INT8 parity: 5.42% CER
            </div>
          </div>

          <div className="overflow-x-auto border-t border-b border-[var(--border-hairline)]">
            <table className="w-full text-left border-collapse min-w-[640px]">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[11.5px] uppercase tracking-wider text-[var(--text-tertiary)]">
                  <th className="py-3 pr-4 font-medium">Model</th>
                  <th className="py-3 px-4 font-medium">Format</th>
                  <th className="py-3 px-4 font-medium">Size</th>
                  <th className="py-3 px-4 font-medium">Hardware</th>
                  <th className="py-3 pl-4 font-medium text-right">Links</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] text-[13.5px]">
                {MODEL_VARIANTS.map((m) => (
                  <tr key={m.id}>
                    <td className="py-4 pr-4">
                      <div className="font-medium">{m.name}</div>
                      <div className="font-mono-tech text-[12px] text-[var(--text-secondary)]">
                        {m.repoId}
                      </div>
                    </td>
                    <td className="py-4 px-4 text-[var(--text-secondary)]">{m.format}</td>
                    <td className="py-4 px-4 font-mono-tech font-medium">{m.sizeLabel}</td>
                    <td className="py-4 px-4 text-[var(--text-secondary)]">{m.hardware}</td>
                    <td className="py-4 pl-4 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => copyText(m.id, m.repoId)}
                          className="h-8 px-2.5 rounded-[8px] bg-[var(--bg-control)] hover:bg-[var(--bg-control-hover)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
                        >
                          {copiedId === m.id ? <Check size={13} /> : <Copy size={13} />}
                          <span>{copiedId === m.id ? "Copied" : "Copy ID"}</span>
                        </button>
                        <a
                          href={m.url}
                          target="_blank"
                          rel="noreferrer"
                          className="h-8 px-3 rounded-[8px] bg-[var(--text-primary)] text-[var(--bg-surface)] text-[12px] font-medium inline-flex items-center gap-1"
                        >
                          <span>Hub</span>
                          <ArrowUpRight size={13} />
                        </a>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Clean Dark macOS Terminal Quickstart */}
        <section id="code" className="space-y-6">
          <div className="space-y-1">
            <div className="text-[12px] font-medium uppercase tracking-wider text-[var(--accent)]">
              Python Quickstart
            </div>
            <h2 className="text-3xl font-semibold tracking-tight">Run locally in seconds.</h2>
          </div>

          <div className="rounded-[16px] bg-[#161618] text-[#f5f5f7] overflow-hidden border border-white/10">
            <div className="px-4 py-2.5 border-b border-white/10 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1.5">
                {Object.entries(CODE_SNIPPETS).map(([key, item]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setCodeTab(key)}
                    className={`px-3 py-1 rounded-[7px] text-[12px] font-medium transition-colors cursor-pointer ${
                      codeTab === key
                        ? "bg-white/15 text-white"
                        : "text-white/55 hover:text-white"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() =>
                  copyText(
                    "code",
                    `${CODE_SNIPPETS[codeTab].install}\n\n${CODE_SNIPPETS[codeTab].code}`
                  )
                }
                className="h-7 px-3 rounded-[7px] bg-white/10 hover:bg-white/20 text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                {copiedId === "code" ? <Check size={13} /> : <Copy size={13} />}
                <span>{copiedId === "code" ? "Copied" : "Copy"}</span>
              </button>
            </div>
            <div className="p-5 sm:p-6 space-y-4 font-mono-tech text-[13px] overflow-x-auto">
              <div className="text-[#8be9fd]">$ {CODE_SNIPPETS[codeTab].install}</div>
              <pre className="leading-relaxed text-white/90">
                <code>{CODE_SNIPPETS[codeTab].code}</code>
              </pre>
            </div>
          </div>
        </section>
      </main>

      {/* Minimal Apple Footer */}
      <footer className="border-t border-[var(--border-hairline)] py-8">
        <div className="max-w-[1160px] mx-auto px-5 flex flex-wrap items-center justify-between gap-4 text-[12.5px] text-[var(--text-secondary)]">
          <span>Sahil Latif · Whisper Medium Sindhi v1 · CC-BY-4.0</span>
          <div className="flex items-center gap-6">
            <a
              href="https://huggingface.co/sahillatif0/whisper-medium-sindhi"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[var(--text-primary)]"
            >
              Hugging Face
            </a>
            <a
              href="https://github.com/Sahillatif0/sindhi-asr"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[var(--text-primary)]"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>

      {/* Engine Settings Modal */}
      {settingsOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setSettingsOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md rounded-[16px] bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl overflow-hidden"
          >
            <div className="px-5 py-3.5 border-b border-[var(--border-hairline)] flex items-center justify-between">
              <span className="font-semibold text-[14.5px]">Studio settings</span><button aria-label="Toggle theme" onClick={() => setDarkMode(!darkMode)}>{darkMode ? <Sun/> : <Moon/>}</button>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="w-7 h-7 rounded-full bg-[var(--bg-control)] flex items-center justify-center cursor-pointer"
              >
                <X size={14} />
              </button>
            </div>
            <div className="p-5 space-y-4 text-[13px]">
              <p className="text-[var(--text-secondary)] leading-relaxed">
                The 4 unseen Sindhi samples work immediately. For live microphone or custom file
                transcription, connect a FastAPI / Colab / OCI endpoint or Hugging Face token
                (sent with transcription requests).
              </p>
              <div className="space-y-1.5">
                <label className="font-medium block">Custom ASR Endpoint URL</label>
                <input
                  type="url"
                  placeholder="https://your-server.example.com/transcribe"
                  value={customEndpoint}
                  onChange={(e) => setCustomEndpoint(e.target.value)}
                  className="w-full h-9 px-3 rounded-[9px] bg-[var(--bg-sidebar)] border border-[var(--border-strong)] outline-none font-mono-tech text-[12px]"
                />
              </div>
              <div className="space-y-1.5">
                <label className="font-medium block">Hugging Face Token</label>
                <input
                  type="password"
                  placeholder="hf_..."
                  value={hfToken}
                  onChange={(e) => setHfToken(e.target.value)}
                  className="w-full h-9 px-3 rounded-[9px] bg-[var(--bg-sidebar)] border border-[var(--border-strong)] outline-none font-mono-tech text-[12px]"
                />
              </div>
              <div className="pt-2 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setCustomEndpoint("");
                    setHfToken("");
                  }}
                  className="h-8 px-3 rounded-[8px] bg-[var(--bg-control)] text-[12.5px] font-medium cursor-pointer"
                >
                  Clear
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="h-8 px-4 rounded-[8px] bg-[var(--accent)] text-white text-[12.5px] font-medium cursor-pointer"
                >
                  Done
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
