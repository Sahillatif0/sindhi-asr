import { SindhiStudioApp } from "@/components/SindhiStudioApp";

export default function HomePage() {
  return <SindhiStudioApp serverConfigured={Boolean(process.env.ASR_BACKEND_URL || process.env.HF_TOKEN)} />;
}
