import React, { Suspense } from "react";
import { AgentPlaygroundClient } from "@/components/playground/AgentPlaygroundClient";

export default function AgentPlaygroundPage() {
  return (
    <Suspense
      fallback={
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          Loading Agent Playground...
        </div>
      }
    >
      <AgentPlaygroundClient />
    </Suspense>
  );
}
