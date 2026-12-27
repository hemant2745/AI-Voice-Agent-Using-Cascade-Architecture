"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  AlertTriangle,
  Bell,
  Bot,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileCode2,
  History,
  IndianRupee,
  LayoutDashboard,
  Menu,
  Megaphone,
  Mic,
  Moon,
  RefreshCw,
  Settings,
  Sun,
  Users,
  X,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import { useTheme } from "@/context/ThemeContext";
import { API_BASE_URL } from "@/services/apiClient";

interface NavItem {
  label: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { label: "Dashboard", href: "/", icon: LayoutDashboard },
  { label: "AI Agents", href: "/agents", icon: Bot },
  { label: "Agent Playground", href: "/playground", icon: Mic },
  { label: "Calling Campaigns", href: "/campaigns", icon: Megaphone },
  { label: "Student Data", href: "/students", icon: Users },
  { label: "Provider Settings", href: "/providers", icon: Cpu },
  { label: "Prompt Management", href: "/prompts", icon: FileCode2 },
  { label: "Billing & Usage", href: "/billing", icon: IndianRupee },
  { label: "Call History & Reports", href: "/calls", icon: History },
  { label: "Platform Settings", href: "/settings", icon: Settings },
];

const ROUTE_TITLES: Record<string, { title: string; breadcrumb: string }> = {
  "/": { title: "Dashboard", breadcrumb: "Overview" },
  "/agents": { title: "AI Agents", breadcrumb: "Agents / Production Catalog" },
  "/playground": { title: "Agent Playground", breadcrumb: "Voice Lab / Browser Testing" },
  "/campaigns": { title: "Calling Campaigns", breadcrumb: "Campaigns / Outbound Operations" },
  "/students": { title: "Student Data", breadcrumb: "Students / Agent-Aware Registry" },
  "/providers": { title: "Provider Settings", breadcrumb: "Infrastructure / LLM, STT, TTS & Telephony" },
  "/prompts": { title: "Prompt Management", breadcrumb: "Prompts / Versioning & Drafts" },
  "/billing": { title: "Billing & Usage", breadcrumb: "Finance / INR Expenditure & Budgets" },
  "/calls": { title: "Call History & Reports", breadcrumb: "Reports / Transcripts & Summaries" },
  "/settings": { title: "Platform Settings", breadcrumb: "Administration / Preferences" },
};

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const { theme, mounted, toggleTheme } = useTheme();
  const {
    dataMode,
    backendError,
    retryBackendConnection,
    activateDemoMode,
    toasts,
    dismissToast,
  } = usePlatform();

  const meta = ROUTE_TITLES[pathname] ?? {
    title: "College Vidya Voice Platform",
    breadcrumb: "Workspace",
  };

  const renderSidebarContent = (isMobile = false) => (
    <div className="flex h-full flex-col bg-[#124B87] text-white dark:bg-[#0B1629]">
      <div className="flex h-16 items-center justify-between border-b border-white/15 px-4 dark:border-slate-800">
        <Link
          href="/"
          onClick={() => isMobile && setMobileOpen(false)}
          className="flex items-center gap-2.5 overflow-hidden"
        >
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-white text-sm font-extrabold text-[#124B87] shadow-sm dark:bg-sky-500 dark:text-slate-950">
            CV
          </div>
          {(!collapsed || isMobile) && (
            <div className="min-w-0">
              <div className="truncate text-sm font-bold tracking-tight text-white">
                College Vidya
              </div>
              <div className="truncate text-[11px] font-medium text-blue-100 dark:text-sky-300">
                AI Voice Calling Platform
              </div>
            </div>
          )}
        </Link>
        {!isMobile ? (
          <button
            type="button"
            onClick={() => setCollapsed((prev) => !prev)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="rounded-md p-1.5 text-blue-100 hover:bg-white/15 hover:text-white"
          >
            {collapsed ? (
              <ChevronRight className="h-4 w-4" />
            ) : (
              <ChevronLeft className="h-4 w-4" />
            )}
          </button>
        ) : (
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
            className="rounded-md p-1.5 text-blue-100 hover:bg-white/15 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        )}
      </div>

      <nav
        className="flex-1 space-y-1 overflow-y-auto px-3 py-4"
        aria-label="Sidebar Navigation"
      >
        {NAV_ITEMS.map((item) => {
          const active = pathname === item.href;
          const Icon = item.icon;
          return (
            <Link
              key={item.href}
              href={item.href}
              onClick={() => isMobile && setMobileOpen(false)}
              title={collapsed && !isMobile ? item.label : undefined}
              className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-all ${
                active
                  ? "bg-white text-[#124B87] shadow-sm dark:bg-sky-500/20 dark:text-sky-300 dark:ring-1 dark:ring-sky-500/40"
                  : "text-blue-100/90 hover:bg-white/12 hover:text-white dark:text-slate-300 dark:hover:bg-slate-800/80 dark:hover:text-white"
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${
                  active ? "text-[#1764B1] dark:text-sky-300" : "text-blue-100 dark:text-slate-400"
                }`}
              />
              {(!collapsed || isMobile) && (
                <span className="truncate">{item.label}</span>
              )}
            </Link>
          );
        })}
      </nav>

      <div className="border-t border-white/15 p-3 dark:border-slate-800">
        <div className="flex items-center gap-3 rounded-lg bg-white/10 p-2.5 dark:bg-slate-900/70">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-white text-xs font-bold text-[#124B87] dark:bg-sky-500 dark:text-slate-950">
            OP
          </div>
          {(!collapsed || isMobile) && (
            <div className="min-w-0 flex-1">
              <div className="truncate text-xs font-semibold text-white">CV Ops Lead</div>
              <div className="truncate text-[11px] text-blue-100/90 dark:text-slate-400">
                {dataMode === "backend" ? "API Connected (Dev)" : "Local Operator"}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#FFFFFF] text-[#172B4D] transition-colors dark:bg-[#090F1E] dark:text-slate-100">
      <aside
        className={`hidden shrink-0 border-r border-[#0F3D6E] bg-[#124B87] transition-all duration-150 dark:border-slate-800 dark:bg-[#0B1629] lg:block ${
          collapsed ? "w-[72px]" : "w-64"
        }`}
      >
        <div className="sticky top-0 h-screen">{renderSidebarContent(false)}</div>
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/60"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-64 bg-[#124B87] dark:bg-[#0B1629]">
            {renderSidebarContent(true)}
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col bg-[#F8FAFC] dark:bg-[#090F1E]">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[#124B87] bg-[#1764B1] px-4 text-white shadow-xs dark:border-slate-800 dark:bg-[#0F1E36] sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg p-2 text-blue-100 hover:bg-white/15 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <div className="text-[11px] font-medium text-blue-100/90 dark:text-slate-400">
                College Vidya / {meta.breadcrumb}
              </div>
              <h1 className="truncate text-lg font-bold tracking-tight text-white">
                {meta.title}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {dataMode === "backend" && (
              <span className="hidden items-center gap-1.5 rounded-full border border-emerald-300/60 bg-emerald-500/20 px-3 py-1 text-xs font-semibold text-white sm:inline-flex">
                <span className="h-2 w-2 rounded-full bg-emerald-300" />
                Backend Connected
              </span>
            )}
            {dataMode === "demo" && (
              <span className="hidden items-center gap-1.5 rounded-full border border-amber-300/60 bg-amber-400/20 px-3 py-1 text-xs font-semibold text-amber-100 sm:inline-flex">
                <span className="h-2 w-2 rounded-full bg-amber-300" />
                Demo Fallback
              </span>
            )}
            {dataMode === "error" && (
              <span className="hidden items-center gap-1.5 rounded-full border border-rose-300/60 bg-rose-500/25 px-3 py-1 text-xs font-semibold text-white sm:inline-flex">
                <span className="h-2 w-2 rounded-full bg-rose-300" />
                API Disconnected
              </span>
            )}
            {dataMode === "connecting" && (
              <span className="hidden items-center gap-1.5 rounded-full border border-white/25 bg-white/10 px-3 py-1 text-xs font-medium text-blue-100 sm:inline-flex">
                Connecting API...
              </span>
            )}

            {/* Persistent Light / Dark Theme Switch */}
            <button
              type="button"
              onClick={toggleTheme}
              data-testid="theme-toggle-button"
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              title={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/25 bg-white/12 px-2.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-white/20 dark:border-slate-700 dark:bg-slate-800/80 dark:text-slate-100 dark:hover:bg-slate-700"
            >
              {mounted && theme === "dark" ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-300" />
                  <span className="hidden md:inline">Light</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-blue-100" />
                  <span className="hidden md:inline">Dark</span>
                </>
              )}
            </button>

            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setNotifOpen((o) => !o);
                  setProfileOpen(false);
                }}
                aria-label="View notifications"
                className="relative rounded-lg border border-white/25 bg-white/12 p-2 text-white hover:bg-white/20 dark:border-slate-700 dark:bg-slate-800/80"
              >
                <Bell className="h-4 w-4" />
              </button>
              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-800 shadow-lg dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2 dark:border-slate-800">
                    <span className="font-semibold">System Status</span>
                    <button
                      type="button"
                      onClick={() => setNotifOpen(false)}
                      className="text-[#1764B1] hover:underline dark:text-sky-400"
                    >
                      Close
                    </button>
                  </div>
                  <div className="mt-2 space-y-2 text-slate-600 dark:text-slate-300">
                    <div className="rounded-lg bg-slate-100 p-2 dark:bg-slate-800">
                      Mode: <strong>{dataMode.toUpperCase()}</strong> • Theme:{" "}
                      <strong>{theme.toUpperCase()}</strong>
                    </div>
                    <div className="rounded-lg bg-amber-50 p-2 text-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
                      Telephony &amp; outbound calling are disabled pending Stage 5.
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setProfileOpen((o) => !o);
                  setNotifOpen(false);
                }}
                className="flex items-center gap-2 rounded-lg border border-white/25 bg-white/12 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-white/20 dark:border-slate-700 dark:bg-slate-800/80"
              >
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-white text-[11px] font-bold text-[#124B87] dark:bg-sky-500 dark:text-slate-950">
                  OP
                </span>
                <span className="hidden sm:inline">CV Ops Lead</span>
              </button>
              {profileOpen && (
                <div className="absolute right-0 mt-2 w-60 rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-800 shadow-lg dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100">
                  <div className="font-semibold">CV Ops Lead</div>
                  <div className="text-slate-500 dark:text-slate-400">
                    Local Development Environment
                  </div>
                  <hr className="my-2 border-slate-100 dark:border-slate-800" />
                  <button
                    type="button"
                    onClick={() => {
                      setProfileOpen(false);
                      void retryBackendConnection();
                    }}
                    className="block w-full rounded-md px-2 py-1.5 text-left hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    Reconnect Backend API
                  </button>
                  {dataMode !== "demo" && (
                    <button
                      type="button"
                      onClick={() => {
                        setProfileOpen(false);
                        void activateDemoMode();
                      }}
                      className="block w-full rounded-md px-2 py-1.5 text-left text-amber-700 hover:bg-amber-50 dark:text-amber-300 dark:hover:bg-amber-950/40"
                    >
                      Switch to Demo Mock Mode
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>
        </header>

        {dataMode === "error" && (
          <div className="border-b border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-200 sm:px-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
                <div>
                  <strong>FastAPI Backend Unreachable:</strong> {backendError}. Mock data is NOT loaded automatically. Verify the FastAPI backend at{" "}
                  <code>{API_BASE_URL || "NEXT_PUBLIC_API_BASE_URL (not configured)"}</code> or explicitly activate Demo Fallback Mode.
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void retryBackendConnection()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#1764B1] px-3 py-1.5 font-semibold text-white hover:bg-[#124B87]"
                >
                  <RefreshCw className="h-3.5 w-3.5" /> Retry Backend
                </button>
                <button
                  type="button"
                  onClick={() => void activateDemoMode()}
                  className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 font-semibold text-amber-800 hover:bg-amber-100 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-200"
                >
                  Use Demo Fallback Mode
                </button>
              </div>
            </div>
          </div>
        )}

        {dataMode === "demo" && (
          <div className="border-b border-blue-200 bg-blue-50 px-4 py-2 text-xs text-[#124B87] dark:border-sky-900 dark:bg-sky-950/40 dark:text-sky-200 sm:px-6">
            <strong>Demo Fallback Mode Active:</strong> Showing simulated mock data. Click{" "}
            <button
              type="button"
              onClick={() => void retryBackendConnection()}
              className="font-semibold underline"
            >
              Reconnect Backend
            </button>{" "}
            once FastAPI is running.
          </div>
        )}

        <main className="flex-1 bg-[#FFFFFF] p-4 dark:bg-[#090F1E] sm:p-6">
          {children}
        </main>
      </div>

      {toasts.length > 0 && (
        <div className="fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
          {toasts.map((t) => {
            const borderColor =
              t.tone === "success"
                ? "border-emerald-300 bg-emerald-50 text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950 dark:text-emerald-200"
                : t.tone === "warning"
                  ? "border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200"
                  : t.tone === "error"
                    ? "border-rose-300 bg-rose-50 text-rose-900 dark:border-rose-800 dark:bg-rose-950 dark:text-rose-200"
                    : "border-blue-200 bg-blue-50 text-[#124B87] dark:border-sky-800 dark:bg-sky-950 dark:text-sky-200";
            return (
              <div
                key={t.id}
                className={`flex items-start justify-between gap-2 rounded-xl border p-3 text-xs shadow-md ${borderColor}`}
              >
                <div>
                  <div className="font-semibold">{t.title}</div>
                  {t.message ? <div className="mt-0.5 opacity-90">{t.message}</div> : null}
                </div>
                <button
                  type="button"
                  onClick={() => dismissToast(t.id)}
                  aria-label="Dismiss notification"
                  className="rounded p-0.5 opacity-70 hover:opacity-100"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
