import type { Metadata } from "next";
import { AuthProvider } from "./components/AuthContext";
import "./globals.css";

export const metadata: Metadata = {
  title: "Framecheck — Video Authenticity & Deepfake Forensics",
  description: "Check videos for face manipulation, inspect frame-by-frame evidence, and review benchmark limits.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"
        />
      </head>
      <body>
        <AuthProvider>{children}</AuthProvider>
      </body>
    </html>
  );
}
