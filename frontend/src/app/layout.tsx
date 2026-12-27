import type { Metadata } from "next";
import "./globals.css";
import { PlatformProvider } from "@/context/PlatformContext";
import { ThemeProvider } from "@/context/ThemeContext";
import { AppShell } from "@/components/layout/AppShell";

export const metadata: Metadata = {
  title: "College Vidya — AI Voice Calling Platform",
  description:
    "Enterprise SaaS Control Plane for College Vidya Multi-Agent Cascade Voice Calling Platform.",
};

const THEME_INIT_SCRIPT = `
(function() {
  try {
    var saved = localStorage.getItem('cv_theme');
    var isDark = saved === 'dark' || (!saved && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    if (isDark) document.documentElement.classList.add('dark');
    else document.documentElement.classList.remove('dark');
  } catch (e) {}
})();
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body>
        <ThemeProvider>
          <PlatformProvider>
            <AppShell>{children}</AppShell>
          </PlatformProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
