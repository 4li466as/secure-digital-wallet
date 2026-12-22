import { createRoot } from "react-dom/client";
import { ParticleAgent } from "@/components/ui/particle-agent";

const backdrop = document.getElementById("agent-background");
if (backdrop) {
  const scanning = document.getElementById("progress-card");
  createRoot(backdrop).render(
    <ParticleAgent
      className="absolute inset-0"
      state={scanning ? "thinking" : "idle"}
      background
    />,
  );
}
