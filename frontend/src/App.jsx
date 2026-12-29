import { useState } from "react";
import Navbar from "./components/Navbar";
import Stage1Vitals from "./pages/Stage1Vitals";
import Stage2Trace from "./pages/Stage2Trace";
import Stage3SignOff from "./pages/Stage3SignOff";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export default function App() {
  const [stage, setStage] = useState(1);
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

  return (
    <div className="min-h-screen px-4 py-6 sm:px-8 sm:py-8">
      <div className="max-w-7xl mx-auto">
        <Navbar
          stage={stage}
          setStage={setStage}
          decision={decision}
          auditCount={auditLog.length}
        />

        {error && (
          <div className="mb-6 rounded-2xl border border-[#FF6000]/40 bg-[#FF6000]/10 px-4 py-3 text-sm text-[#FF9B60]">
            {error}
          </div>
        )}

        {stage === 1 && (
          <Stage1Vitals
            vitals={vitals}
            setVitals={setVitals}
            loading={loading}
            decision={decision}
            onRunTriage={runTriage}
            onNextStage={() => setStage(2)}
          />
        )}

        {stage === 2 && (
          <Stage2Trace
            decision={decision}
            onPrevStage={() => setStage(1)}
            onNextStage={() => setStage(3)}
          />
        )}

        {stage === 3 && (
          <Stage3SignOff
            vitals={vitals}
            decision={decision}
            clinicianId={clinicianId}
            setClinicianId={setClinicianId}
            notes={notes}
            setNotes={setNotes}
            auditLog={auditLog}
            onSignOff={submitSignOff}
            onPrevStage={() => setStage(2)}
          />
        )}
      </div>
    </div>
  );
}