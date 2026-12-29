const STAGES = [
  { id: 1, label: "Vitals & Gate", sub: "Stage 01" },
  { id: 2, label: "Agent Trace", sub: "Stage 02" },
  { id: 3, label: "Sign-Off", sub: "Stage 03" },
];

export default function Navbar({ stage, setStage, decision, auditCount }) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-4 pb-6">
      <div className="flex items-center gap-3">
        <div className="h-11 w-11 rounded-2xl bg-[#FF6000] flex items-center justify-center shadow-[0_8px_28px_rgba(255,96,0,0.35)]">
          <svg
            viewBox="0 0 24 24"
            className="h-6 w-6 text-white"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M3 12h4l2.5-6 4 12 2.5-6H21" />
          </svg>
        </div>
        <div>
          <h1 className="font-display text-xl font-semibold tracking-tight leading-none">
            Clinica<span className="text-[#FF6000]">Guard</span>
          </h1>
          <p className="text-xs text-white/50 mt-1">Sepsis Clinical Decision Support</p>
        </div>
      </div>

      {/* Center Stage Pill Switcher */}
      <nav className="flex items-center gap-1.5 rounded-full bg-[#1A1A1C] border border-white/10 p-1.5">
        {STAGES.map((item) => {
          const active = stage === item.id;
          const locked = item.id > 1 && !decision;
          return (
            <button
              key={item.id}
              onClick={() => setStage(item.id)}
              className={`px-4 py-2 rounded-full text-xs sm:text-sm font-semibold transition-all duration-200 flex items-center gap-2 ${
                active
                  ? "bg-[#FF6000] text-white shadow-[0_4px_20px_rgba(255,96,0,0.4)]"
                  : locked
                  ? "text-white/35 hover:text-white/60"
                  : "text-white/70 hover:text-white hover:bg-white/5"
              }`}
            >
              <span>{item.label}</span>
              {item.id === 3 && auditCount > 0 && (
                <span className="rounded-full bg-[#6C5BD4] px-1.5 py-0.5 text-[10px] text-white leading-none">
                  {auditCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Right Status Pill */}
      <div className="hidden md:flex items-center gap-2.5 rounded-full bg-[#242424] border border-white/10 px-4 py-2 text-xs">
        <span
          className={`h-2 w-2 rounded-full ${
            decision
              ? decision.trigger_rag
                ? "bg-[#FF6000] pulse-dot"
                : "bg-emerald-400"
              : "bg-[#6C5BD4]"
          }`}
        />
        <span className="text-white/75 font-medium">
          {decision
            ? decision.trigger_rag
              ? "RAG Triggered"
              : "Routine Monitoring"
            : "Ready for Triage"}
        </span>
      </div>
    </header>
  );
}