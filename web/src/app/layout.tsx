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
  title: "Sindhi ASR Studio — Whisper Medium (Perso-Arabic)",
  description:
    "Interactive Apple-styled studio demo for sahillatif0/whisper-medium-sindhi: open-source Perso-Arabic Sindhi speech-to-text achieving 19.97% FLEURS WER and running on CPU in 738 MB INT8.",
  openGraph: {
    title: "Sindhi ASR Studio — Whisper Medium (Perso-Arabic)",
    description:
      "Open-source Sindhi Speech-to-Text (سنڌي آواز کان متن). 19.97% FLEURS WER, 8.22% Rasa WER, 738 MB CTranslate2 INT8 CPU model.",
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
