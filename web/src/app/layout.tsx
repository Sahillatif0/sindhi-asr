import type { Metadata } from "next";
import { Geist, Geist_Mono, Noto_Naskh_Arabic } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
  display: "swap",
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
  display: "swap",
});

const notoSindhi = Noto_Naskh_Arabic({
  variable: "--font-sindhi",
  subsets: ["arabic"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Sindhi Studio — Whisper Medium (Perso-Arabic)",
  description:
    "Sample-only Sindhi speech-to-text explorer with saved transcripts from sahillatif0/whisper-medium-sindhi: open-source Perso-Arabic Sindhi speech-to-text achieving 19.97% FP16 FLEURS WER and a separate 738 MB INT8 CPU export.",
  openGraph: {
    title: "Sindhi Studio — Whisper Medium (Perso-Arabic)",
    description:
      "Open-source Sindhi Speech-to-Text (سنڌي آواز کان متن). Saved sample transcripts; 19.97% FP16 FLEURS WER, 8.22% Rasa WER, separate 738 MB CTranslate2 INT8 CPU model.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} ${notoSindhi.variable}`}
      suppressHydrationWarning
    >
      <body className="min-h-[100dvh] antialiased selection:bg-[#0071e3]/20">
        {children}
      </body>
    </html>
  );
}
