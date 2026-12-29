import { useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

const VITAL_FIELDS = [
  "hr",
  "sbp",
  "map",
  "rr",
  "spo2",
  "temp",
  "lactate",
  "hr_diff_3h",
  "map_diff_3h",
];

const SIGN_OFF_ACTIONS = ["APPROVED", "MODIFIED", "REJECTED"];

export default function App() {
  const [dark, setDark] = useState(true);
  const [vitals, setVitals] = useState({
    stay_id: 1001,
    hr: 118,
    sbp: 88,
    map: 58,
    rr: 26,
    spo2: 91,
    temp: 38.9,
    lactate: 3.4,
    hr_diff_3h: 18,
    map_diff_3h: -12,
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [decision, setDecision] = useState(null);
  const [clinicianId, setClinicianId] = useState("DR-ICU-04");
  const [notes, setNotes] = useState("");
  const [auditLog, setAuditLog] = useState([]);

  async function runTriage() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/predict-and-advise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(vitals),
      });
      if (!res.ok) throw new Error(`API ${res.status}`);
      const data = await res.json();
      setDecision(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  async function submitSignOff(signOffDecision) {
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/sign-off`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          stay_id: vitals.stay_id,
          clinician_id: clinicianId,
          decision: signOffDecision,
          notes,
        }),
      });
      if (!res.ok) throw new Error(`Sign-off ${res.status}`);
      const data = await res.json();
      setAuditLog((prev) => [data.entry, ...prev]);
      setNotes("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sign-off failed");
    }
  }

  const cardClass = dark
    ? "rounded-2xl border border-emerald-400/20 bg-white/5 backdrop-blur-xl p-5 shadow-lg"
    : "rounded-2xl border border-emerald-700/15 bg-white/80 backdrop-blur-xl p-5 shadow-md";

  return (
    <div
      className={
        dark
          ? "min-h-screen bg-gradient-to-br from-slate-950 via-emerald-950/60 to-slate-900 text-slate-100 p-4 md:p-8"
          : "min-h-screen bg-gradient-to-br from-emerald-50 via-amber-50/40 to-slate-100 text-slate-900 p-4 md:p-8"
      }
    >
      <div className="max-w-6xl mx-auto space-y-6">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              ClinicaGuard <span className="text-amber-400">GlassBox</span>
            </h1>
            <p className="text-sm opacity-75">
              Stacked Ensemble Triage · Supabase pgvector RAG · Verifier Sign-Off
            </p>
          </div>
          <button
            onClick={() => setDark((d) => !d)}
            className="px-4 py-2 rounded-xl border border-amber-400/40 text-sm font-medium hover:bg-amber-400/10 transition"
          >
            {dark ? "Light Mode" : "Dark Mode"}
          </button>
        </header>

        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <section className={cardClass + " space-y-4"}>
            <h2 className="font-semibold text-emerald-400">1. Vitals & Risk Gate</h2>
            <div className="grid grid-cols-2 gap-3 text-sm">
              {VITAL_FIELDS.map((key) => (
                <label key={key} className="space-y-1">
                  <span className="uppercase text-xs opacity-70">{key}</span>
                  <input
                    type="number"
                    step="any"
                    value={vitals[key]}
                    onChange={(e) =>
                      setVitals((v) => ({ ...v, [key]: Number(e.target.value) }))
                    }
                    className="w-full rounded-lg border border-emerald-500/25 bg-black/20 px-2.5 py-1.5"
                  />
                </label>
              ))}
            </div>
            <button
              onClick={runTriage}
              disabled={loading}
              className="w-full rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold py-2.5 transition disabled:opacity-50"
            >
              {loading ? "Running Pipeline..." : "Predict & Advise"}
            </button>

            {decision && (
              <div className="rounded-xl border border-amber-400/30 bg-amber-400/10 p-3 text-sm space-y-1">
                <div className="flex justify-between">
                  <span>Risk Score</span>
                  <strong className="text-amber-300">{decision.risk_score.toFixed(4)}</strong>
                </div>
                <div className="flex justify-between">
                  <span>Threshold / RAG</span>
                  <span>
                    {decision.threshold.toFixed(2)} ·{" "}
                    <strong className="text-emerald-300">
                      {decision.trigger_rag ? "TRIGGERED" : "MONITOR"}
                    </strong>
                  </span>
                </div>
                <div className="text-xs opacity-80 pt-1">
                  XGB {decision.base_probs.xgb} · LGBM {decision.base_probs.lgbm} · RF{" "}
                  {decision.base_probs.rf}
                </div>
              </div>
            )}
          </section>

          <section className={cardClass + " lg:col-span-2 space-y-4"}>
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-emerald-400">2. Agent Trace & Citations</h2>
              {decision?.verification && (
                <span className="text-xs px-2.5 py-1 rounded-full border border-amber-400/40 bg-amber-400/15 text-amber-200">
                  Verifier: {decision.verification.verdict} (
                  {((decision.verification.grounded_score ?? 0) * 100).toFixed(0)}%)
                  {decision.verification.revision_applied ? " · Revised" : ""}
                </span>
              )}
            </div>

            <div className="rounded-xl bg-black/20 p-4 text-sm whitespace-pre-wrap max-h-80 overflow-y-auto">
              {decision?.recommendation ?? "Run Predict & Advise to inspect grounded guidance."}
            </div>

            {decision?.verification?.issues && decision.verification.issues.length > 0 && (
              <div className="text-xs space-y-1 text-amber-300">
                <div className="font-semibold">Verifier Flags:</div>
                <ul className="list-disc pl-5 space-y-0.5">
                  {decision.verification.issues.map((issue, idx) => (
                    <li key={idx}>{issue}</li>
                  ))}
                </ul>
              </div>
            )}

            {decision && decision.citations.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-semibold uppercase opacity-75">
                  Retrieved Guideline Chunks
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  {decision.citations.map((c) => (
                    <div
                      key={c.id}
                      className="rounded-xl border border-emerald-500/20 bg-black/15 p-3 text-xs space-y-1"
                    >
                      <div className="font-semibold text-emerald-300">
                        {c.chunk_id ? `${c.chunk_id} · ` : ""}p. {c.metadata?.page_range || c.metadata?.page || "?"} · RRF {Number(c.rrf_score ?? c.similarity ?? 0).toFixed(4)}{c.metadata?.rec_ids ? ` · Rec ${c.metadata.rec_ids}` : ""}
                      </div>
                      <p className="line-clamp-4 opacity-85">{c.content}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>

        <section className={cardClass + " space-y-4"}>
          <h2 className="font-semibold text-emerald-400">3. Clinician Sign-Off & Audit Trail</h2>
          <div className="flex flex-wrap gap-3">
            <input
              value={clinicianId}
              onChange={(e) => setClinicianId(e.target.value)}
              placeholder="Clinician ID"
              className="rounded-xl border border-emerald-500/25 bg-black/20 px-3 py-2 text-sm w-40"
            />
            <input
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Sign-off notes / modifications..."
              className="rounded-xl border border-emerald-500/25 bg-black/20 px-3 py-2 text-sm flex-1 min-w-[220px]"
            />
            {SIGN_OFF_ACTIONS.map((action) => (
              <button
                key={action}
                onClick={() => submitSignOff(action)}
                className="rounded-xl border border-amber-400/40 bg-amber-400/15 hover:bg-amber-400/25 px-4 py-2 text-sm font-semibold transition"
              >
                {action}
              </button>
            ))}
          </div>

          {auditLog.length > 0 && (
            <div className="divide-y divide-emerald-500/15 text-xs">
              {auditLog.map((entry, i) => (
                <div key={i} className="py-2 flex flex-wrap justify-between gap-2">
                  <span>
                    <strong className="text-emerald-300">{entry.decision}</strong> ·{" "}
                    {entry.clinician_id} (stay {entry.stay_id ?? "—"})
                    {entry.notes ? ` — ${entry.notes}` : ""}
                  </span>
                  <span className="opacity-60">{entry.timestamp}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}