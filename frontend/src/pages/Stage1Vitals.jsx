const PRESETS = {
  shock: {
    label: "Septic Shock",
    values: {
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
    },
  },
  borderline: {
    label: "Borderline",
    values: {
      stay_id: 1002,
      hr: 102,
      sbp: 104,
      map: 70,
      rr: 21,
      spo2: 95,
      temp: 38.1,
      lactate: 2.1,
      hr_diff_3h: 8,
      map_diff_3h: -4,
    },
  },
  stable: {
    label: "Low Risk",
    values: {
      stay_id: 1003,
      hr: 76,
      sbp: 124,
      map: 86,
      rr: 14,
      spo2: 99,
      temp: 36.8,
      lactate: 0.9,
      hr_diff_3h: 0,
      map_diff_3h: 2,
    },
  },
};

const FIELD_META = [
  { key: "hr", label: "Heart Rate", unit: "bpm" },
  { key: "sbp", label: "Systolic BP", unit: "mmHg" },
  { key: "map", label: "Mean Arterial BP", unit: "mmHg" },
  { key: "rr", label: "Resp. Rate", unit: "/min" },
  { key: "spo2", label: "SpO₂", unit: "%" },
  { key: "temp", label: "Temperature", unit: "°C" },
  { key: "lactate", label: "Lactate", unit: "mmol/L" },
  { key: "hr_diff_3h", label: "HR 3h Δ", unit: "bpm" },
  { key: "map_diff_3h", label: "MAP 3h Δ", unit: "mmHg" },
];

export default function Stage1Vitals({
  vitals,
  setVitals,
  loading,
  decision,
  onRunTriage,
  onNextStage,
}) {
  const isCritical = vitals.map < 65 || vitals.lactate >= 2.0 || vitals.hr >= 110;
  const riskPct = decision ? Math.min(100, Math.round(decision.risk_score * 100)) : 0;
  const thresholdPct = decision ? Math.min(100, Math.round(decision.threshold * 100)) : 27;

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[#6C5BD4]">
            Stage 01 · Triage Screening
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight mt-1">
            Vitals & Risk Gate
          </h2>
        </div>

        {/* Presets */}
        <div className="flex flex-wrap items-center gap-2">
          {Object.entries(PRESETS).map(([id, preset]) => (
            <button
              key={id}
              onClick={() => setVitals(preset.values)}
              className="rounded-full bg-[#242424] border border-white/10 hover:border-[#FF6000]/60 px-3.5 py-1.5 text-xs font-medium text-white/80 hover:text-white transition"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Bento Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Hero Orange Heartbeat Card + Gate Decision */}
        <div className="lg:col-span-5 space-y-6">
          <div className="rounded-[28px] bg-[#FF6000] p-6 text-white shadow-[0_20px_50px_rgba(255,96,0,0.28)] relative overflow-hidden">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs uppercase tracking-widest text-white/80 font-semibold">
                  Live Heartbeat Monitor
                </p>
                <div className="font-display text-5xl font-bold mt-2 tracking-tight">
                  {vitals.hr} <span className="text-xl font-medium text-white/85">bpm</span>
                </div>
              </div>
              <span className="rounded-full bg-black/20 backdrop-blur px-3 py-1 text-xs font-semibold">
                {isCritical ? "ELEVATED" : "STABLE"}
              </span>
            </div>

            {/* Animated SVG ECG */}
            <div className="mt-6">
              <svg viewBox="0 0 360 80" className="w-full h-20 overflow-visible">
                <path
                  d="M0,45 L45,45 L58,28 L70,60 L82,12 L96,70 L110,45 L155,45 L168,36 L180,52 L195,45 L240,45 L252,20 L264,66 L278,10 L292,68 L306,45 L360,45"
                  fill="none"
                  stroke="rgba(255,255,255,0.92)"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="ecg-line"
                />
              </svg>
            </div>

            <div className="mt-4 grid grid-cols-3 gap-3 text-xs">
              <div className="rounded-2xl bg-black/15 p-3">
                <span className="text-white/70 block">MAP</span>
                <strong className="text-base font-display">{vitals.map} mmHg</strong>
              </div>
              <div className="rounded-2xl bg-black/15 p-3">
                <span className="text-white/70 block">Lactate</span>
                <strong className="text-base font-display">{vitals.lactate} mmol/L</strong>
              </div>
              <div className="rounded-2xl bg-black/15 p-3">
                <span className="text-white/70 block">SpO₂</span>
                <strong className="text-base font-display">{vitals.spo2}%</strong>
              </div>
            </div>
          </div>

          {/* Risk Gate Output Card */}
          <div className="bento-card p-6 space-y-5">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-lg font-medium">Gate Decision</h3>
              {decision ? (
                <span
                  className={`rounded-full px-3 py-1 text-xs font-bold ${
                    decision.trigger_rag
                      ? "bg-[#FF6000]/20 text-[#FF8A45] border border-[#FF6000]/40"
                      : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                  }`}
                >
                  {decision.trigger_rag ? "TRIGGERED" : "MONITOR"}
                </span>
              ) : (
                <span className="rounded-full px-3 py-1 text-xs font-semibold bg-white/5 text-white/45">
                  Awaiting Run
                </span>
              )}
            </div>

            {decision ? (
              <>
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="text-xs text-white/50">Calibrated Ensemble Risk</p>
                    <p className="font-display text-4xl font-bold text-white">
                      {decision.risk_score.toFixed(4)}
                    </p>
                    <p className="text-[11px] text-white/40 mt-0.5">
                      Stacked Logistic Meta-Learner over base probabilities
                    </p>
                  </div>
                  <div className="text-right shrink-0">
                    <p className="text-xs text-white/50">Threshold (τ)</p>
                    <p className="font-display text-2xl font-semibold text-[#6C5BD4]">
                      {decision.threshold.toFixed(3)}
                    </p>
                  </div>
                </div>

                {/* Progress Gauge */}
                <div className="relative h-3 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      decision.trigger_rag ? "bg-[#FF6000]" : "bg-emerald-400"
                    }`}
                    style={{ width: `${Math.max(4, riskPct)}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white"
                    style={{ left: `${thresholdPct}%` }}
                    title={`Threshold ${decision.threshold}`}
                  />
                </div>

                {/* Base Model Bars */}
                <div className="grid grid-cols-3 gap-3 pt-1">
                  {[
                    { label: "XGBoost", val: decision.base_probs.xgb, color: "#6C5BD4" },
                    { label: "LightGBM", val: decision.base_probs.lgbm, color: "#9C8EFF" },
                    { label: "Random Forest", val: decision.base_probs.rf, color: "#FF6000" },
                  ].map((m) => (
                    <div key={m.label} className="bento-soft p-3 space-y-1.5">
                      <span className="text-[11px] text-white/55 block truncate">{m.label}</span>
                      <span className="font-display text-lg font-semibold block">
                        {Number(m.val).toFixed(4)}
                      </span>
                      <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, Number(m.val) * 100)}%`,
                            backgroundColor: m.color,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <button
                  onClick={onNextStage}
                  className="w-full rounded-2xl bg-[#6C5BD4] hover:bg-[#7D6CE6] py-3 text-sm font-semibold text-white transition flex items-center justify-center gap-2"
                >
                  <span>Proceed to Stage 2: Agent Trace & Citations</span>
                  <span>→</span>
                </button>
              </>
            ) : (
              <p className="text-sm text-white/55 leading-relaxed">
                Enter patient vitals on the right (or choose a preset above) and click{" "}
                <strong className="text-white">Predict & Advise</strong> to run the ML safety gate.
              </p>
            )}
          </div>
        </div>

        {/* Right: Vitals Input Matrix */}
        <div className="lg:col-span-7 bento-card p-6 sm:p-7 flex flex-col justify-between gap-6">
          <div>
            <div className="flex items-center justify-between mb-5">
              <div>
                <h3 className="font-display text-xl font-medium">Patient Telemetry</h3>
                <p className="text-xs text-white/50 mt-0.5">
                  Stay ID #{vitals.stay_id} · Hourly ICU snapshot
                </p>
              </div>
              <label className="text-xs text-white/55 flex items-center gap-2">
                <span>Stay ID</span>
                <input
                  type="number"
                  value={vitals.stay_id}
                  onChange={(e) =>
                    setVitals((v) => ({ ...v, stay_id: Number(e.target.value) }))
                  }
                  className="w-24 rounded-xl bg-[#1A1A1C] border border-white/10 px-3 py-1.5 text-white font-semibold focus:outline-none focus:border-[#6C5BD4]"
                />
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {FIELD_META.map((field) => (
                <label
                  key={field.key}
                  className="bento-soft p-4 flex flex-col gap-2 focus-within:border-[#FF6000]/60 transition"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-white/60 font-medium">{field.label}</span>
                    <span className="text-white/35">{field.unit}</span>
                  </div>
                  <input
                    type="number"
                    step="any"
                    value={vitals[field.key]}
                    onChange={(e) =>
                      setVitals((v) => ({ ...v, [field.key]: Number(e.target.value) }))
                    }
                    className="bg-transparent font-display text-2xl font-semibold text-white focus:outline-none"
                  />
                </label>
              ))}
            </div>
          </div>

          <button
            onClick={onRunTriage}
            disabled={loading}
            className="w-full rounded-2xl bg-[#FF6000] hover:bg-[#ff731f] active:scale-[0.99] py-4 text-base font-bold text-white shadow-[0_12px_32px_rgba(255,96,0,0.35)] transition disabled:opacity-50"
          >
            {loading ? "Running Risk Gate & Multi-Agent RAG..." : "Predict & Advise →"}
          </button>
        </div>
      </div>
    </div>
  );
}