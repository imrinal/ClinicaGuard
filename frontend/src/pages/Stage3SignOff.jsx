const ACTIONS = [
  {
    id: "APPROVED",
    title: "Approve",
    sub: "Accept guidance",
    style: "bg-emerald-500 text-slate-950 hover:bg-emerald-400",
  },
  {
    id: "MODIFIED",
    title: "Modify",
    sub: "Adjust with notes",
    style: "bg-[#6C5BD4] text-white hover:bg-[#7D6CE6]",
  },
  {
    id: "REJECTED",
    title: "Reject",
    sub: "Do not endorse",
    style: "bg-[#FF6000] text-white hover:bg-[#ff731f]",
  },
];

export default function Stage3SignOff({
  vitals,
  decision,
  clinicianId,
  setClinicianId,
  notes,
  setNotes,
  auditLog,
  onSignOff,
  onPrevStage,
}) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[#FF6000]">
            Stage 03 · Human-in-the-Loop
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight mt-1">
            Clinician Sign-Off & Audit Trail
          </h2>
        </div>

        <button
          onClick={onPrevStage}
          className="rounded-full bg-[#242424] border border-white/10 px-4 py-2 text-xs font-semibold text-white/80 hover:text-white"
        >
          ← Back to Trace
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Sign-Off Form */}
        <div className="lg:col-span-5 bento-card p-6 space-y-5">
          <div className="bento-soft p-4 flex items-center justify-between">
            <div>
              <p className="text-xs text-white/50">Active Case</p>
              <p className="font-display text-xl font-semibold">Stay #{vitals.stay_id}</p>
            </div>
            <div className="text-right">
              <p className="text-xs text-white/50">Risk Score</p>
              <p className="font-display text-xl font-semibold text-[#FF6000]">
                {decision ? decision.risk_score.toFixed(4) : "—"}
              </p>
            </div>
          </div>

          <label className="block space-y-2">
            <span className="text-xs font-semibold text-white/60">Clinician ID</span>
            <input
              value={clinicianId}
              onChange={(e) => setClinicianId(e.target.value)}
              placeholder="DR-ICU-04"
              className="w-full rounded-2xl bg-[#1A1A1C] border border-white/10 px-4 py-3 text-sm font-medium focus:outline-none focus:border-[#6C5BD4]"
            />
          </label>

          <label className="block space-y-2">
            <span className="text-xs font-semibold text-white/60">
              Clinical Notes / Modifications
            </span>
            <textarea
              rows={4}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Add rationale, dosing edits, or override notes..."
              className="w-full rounded-2xl bg-[#1A1A1C] border border-white/10 px-4 py-3 text-sm focus:outline-none focus:border-[#6C5BD4] resize-none"
            />
          </label>

          <div className="grid grid-cols-3 gap-3 pt-1">
            {ACTIONS.map((a) => (
              <button
                key={a.id}
                onClick={() => onSignOff(a.id)}
                className={`rounded-2xl p-3 text-left transition active:scale-[0.98] ${a.style}`}
              >
                <span className="font-display text-sm font-bold block">{a.title}</span>
                <span className="text-[10px] opacity-80 block mt-0.5">{a.sub}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Right: Audit Trail Timeline */}
        <div className="lg:col-span-7 bento-card p-6 space-y-5">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-xl font-medium">Audit Trail</h3>
            <span className="rounded-full bg-[#6C5BD4]/20 text-[#BDB4FF] px-3 py-1 text-xs font-semibold">
              {auditLog.length} Recorded
            </span>
          </div>

          {auditLog.length === 0 ? (
            <div className="bento-soft p-8 text-center text-sm text-white/50">
              No clinician sign-offs recorded in this session yet.
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {auditLog.map((entry, idx) => (
                <div key={idx} className="bento-soft p-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                        entry.decision === "APPROVED"
                          ? "bg-emerald-500/20 text-emerald-300"
                          : entry.decision === "MODIFIED"
                          ? "bg-[#6C5BD4]/25 text-[#BDB4FF]"
                          : "bg-[#FF6000]/20 text-[#FF9B60]"
                      }`}
                    >
                      {entry.decision}
                    </span>
                    <span className="text-[10px] text-white/40">
                      Stay #{entry.stay_id ?? "—"}
                    </span>
                  </div>
                  <p className="font-display text-base font-semibold">{entry.clinician_id}</p>
                  {entry.notes && (
                    <p className="text-xs text-white/70 leading-relaxed">{entry.notes}</p>
                  )}
                  <p className="text-[10px] text-white/40 pt-1 border-t border-white/5">
                    {entry.timestamp}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}