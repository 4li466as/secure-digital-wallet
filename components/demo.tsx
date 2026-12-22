"use client";

import { useState } from "react";
import {
  PARTICLE_AGENT_STATES,
  ParticleAgent,
  type ParticleAgentState,
} from "@/components/ui/particle-agent";

export default function ParticleAgentDemo() {
  const [state, setState] = useState<ParticleAgentState>("idle");

  return (
    <div className="relative flex min-h-[640px] w-full flex-col items-center justify-end overflow-hidden rounded-3xl bg-black p-4">
      <ParticleAgent state={state} className="absolute inset-0" />

      <div
        role="radiogroup"
        aria-label="Agent state"
        className="relative flex max-w-full flex-wrap justify-center gap-1 rounded-2xl border border-white/10 bg-white/5 p-1.5 backdrop-blur-md"
      >
        {PARTICLE_AGENT_STATES.map((item) => (
          <button
            key={item.id}
            id={`state-${item.id}`}
            type="button"
            role="radio"
            aria-checked={state === item.id}
            title={item.note}
            onClick={() => setState(item.id)}
            className={`rounded-xl px-3 py-1.5 text-xs transition-colors ${
              state === item.id
                ? "bg-white/15 text-white shadow-[inset_0_1px_0_rgb(255_255_255/0.2)]"
                : "text-white/55 hover:text-white"
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
}
