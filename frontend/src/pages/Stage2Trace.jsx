function renderInline(text) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={i} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code
          key={i}
          className="rounded bg-white/10 px-1.5 py-0.5 text-[12px] text-[#BDB4FF]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    // Strip any stray/unmatched ** left by imperfect LLM Markdown
    return <span key={i}>{part.replace(/\*\*/g, "")}</span>;
  });
}

function MarkdownView({ content }) {
  if (!content) return null;
  const lines = content.split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();

    if (!line) {
      i++;
      continue;
    }

    if (line === "---") {
      blocks.push(<hr key={`hr-${i}`} className="border-white/10 my-4" />);
      i++;
      continue;
    }

    // Markdown Headings (# .. ######)
    if (line.startsWith("#")) {
      const text = line.replace(/^#{1,6}\s+/, "");
      blocks.push(
        <h4
          key={`h-${i}`}
          className="font-display text-sm font-semibold text-white mt-4 mb-1.5"
        >
          {renderInline(text)}
        </h4>
      );
      i++;
      continue;
    }

    // Markdown Table
    if (line.startsWith("|") && lines[i + 1]?.trim().startsWith("|")) {
      const tableLines = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i].trim());
        i++;
      }
      const parseRow = (r) =>
        r
          .replace(/^\||\|$/g, "")
          .split("|")
          .map((cell) => cell.trim());

      const headers = parseRow(tableLines[0]);
      const dataRows = tableLines.slice(2).map(parseRow);

      blocks.push(
        <div
          key={`tbl-${i}`}
          className="overflow-x-auto my-3 rounded-xl border border-white/10 bg-[#141416]"
        >
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-white/5 border-b border-white/10">
                {headers.map((h, hi) => (
                  <th
                    key={hi}
                    className="px-3.5 py-2.5 font-semibold text-[#BDB4FF] whitespace-nowrap"
                  >
                    {renderInline(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {dataRows.map((row, ri) => (
                <tr key={ri} className="hover:bg-white/[0.03] transition">
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-3.5 py-2.5 text-white/80 align-top">
                      {renderInline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Standard paragraph
    blocks.push(
      <p key={`p-${i}`} className="text-sm text-white/85 leading-relaxed my-2">
        {renderInline(line)}
      </p>
    );
    i++;
  }

  return <div>{blocks}</div>;
}

export default function Stage2Trace({ decision, onPrevStage, onNextStage }) {
  if (!decision) {
    return (
      <div className="bento-card p-10 text-center space-y-4">
        <p className="font-display text-2xl">No triage run yet</p>
        <p className="text-sm text-white/60">
          Complete Stage 1 first to inspect the agent reasoning trace and guideline citations.
        </p>
        <button
          onClick={onPrevStage}
          className="rounded-full bg-[#FF6000] px-6 py-2.5 text-sm font-semibold text-white"
        >
          ← Go to Stage 1
        </button>
      </div>
    );
  }

  const v = decision.verification || {};
  const scorePct = Math.round((v.grounded_score ?? 0) * 100);
  const verdict = v.verdict || "UNKNOWN";

  const verdictStyle =
    verdict === "PASS"
      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
      : verdict === "SKIPPED"
      ? "bg-[#6C5BD4]/20 text-[#BDB4FF] border-[#6C5BD4]/40"
      : "bg-[#FF6000]/20 text-[#FF9B60] border-[#FF6000]/40";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[#6C5BD4]">
            Stage 02 · Evidence & Verification
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight mt-1">
            Agent Trace & Citations
          </h2>
        </div>

        <div className="flex gap-2.5">
          <button
            onClick={onPrevStage}
            className="rounded-full bg-[#242424] border border-white/10 px-4 py-2 text-xs font-semibold text-white/80 hover:text-white"
          >
            ← Back
          </button>
          <button
            onClick={onNextStage}
            className="rounded-full bg-[#FF6000] hover:bg-[#ff731f] px-5 py-2 text-xs font-semibold text-white shadow-[0_6px_20px_rgba(255,96,0,0.35)]"
          >
            Proceed to Sign-Off →
          </button>
        </div>
      </div>

      {/* Top Metrics Row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bento-card p-5 space-y-2">
          <p className="text-xs text-white/50">Verifier Verdict</p>
          <div className="flex items-center gap-2">
            <span className={`rounded-full border px-3 py-1 text-sm font-bold ${verdictStyle}`}>
              {verdict}
            </span>
            {v.revision_applied && (
              <span className="rounded-full bg-white/10 px-2.5 py-1 text-[11px] font-semibold">
                Revised Once
              </span>
            )}
          </div>
          {v.summary && <p className="text-xs text-white/60 pt-1">{v.summary}</p>}
        </div>

        <div className="bento-card p-5 space-y-3">
          <div className="flex justify-between items-baseline">
            <p className="text-xs text-white/50">Groundedness Score</p>
            <p className="font-display text-3xl font-bold text-[#6C5BD4]">{scorePct}%</p>
          </div>
          <div className="h-2.5 rounded-full bg-white/10 overflow-hidden">
            <div
              className="h-full rounded-full bg-[#6C5BD4] transition-all duration-500"
              style={{ width: `${scorePct}%` }}
            />
          </div>
        </div>

        <div className="bento-card p-5 space-y-2">
          <p className="text-xs text-white/50">Retrieved Sources</p>
          <p className="font-display text-3xl font-bold text-white">
            {decision.citations.length}
            <span className="text-sm font-normal text-white/45 ml-2">
              {" "}SSC 2021 chunks
            </span>
          </p>
          <p className="text-xs text-white/55">Reference bibliography excluded</p>
        </div>
      </div>

      {/* Main Content Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Recommendation Card */}
        <div className="lg:col-span-7 bento-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-lg font-medium">Generated Clinical Guidance</h3>
            <span className="text-[11px] rounded-full bg-white/5 px-3 py-1 text-white/55">
              Advisory · Requires Sign-Off
            </span>
          </div>

          <div className="bento-soft p-5 max-h-[540px] overflow-y-auto">
            <MarkdownView content={decision.recommendation} />
          </div>

          {v.issues && v.issues.length > 0 && (
            <div className="rounded-2xl border border-[#FF6000]/40 bg-[#FF6000]/10 p-4 space-y-1.5">
              <p className="text-xs font-bold uppercase tracking-wider text-[#FF8A45]">
                Verifier Flags
              </p>
              <ul className="list-disc pl-5 text-xs text-white/85 space-y-1">
                {v.issues.map((issue, idx) => (
                  <li key={idx}>{issue}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Guideline Citations Column */}
        <div className="lg:col-span-5 bento-card p-6 space-y-4">
          <h3 className="font-display text-lg font-medium">Evidence Chunks</h3>

          {decision.citations.length === 0 ? (
            <div className="bento-soft p-5 text-sm text-white/55">
              RAG retrieval was skipped because the risk score was below the triage threshold.
            </div>
          ) : (
            <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
              {decision.citations.map((c) => (
                <article
                  key={c.id}
                  className="bento-soft p-4 space-y-2.5 border-l-4 border-l-[#6C5BD4]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-bold text-[#BDB4FF]">
                      {c.chunk_id || `Chunk #${c.id}`} · p.{" "}
                      {c.metadata?.page_range || c.metadata?.page || "?"}
                    </span>
                    <span className="rounded-full bg-[#6C5BD4]/20 px-2.5 py-0.5 text-[11px] font-semibold text-white/90">
                      RRF {Number(c.rrf_score ?? c.similarity ?? 0).toFixed(4)}
                    </span>
                  </div>
                  {c.metadata?.section && (
                    <p className="text-[11px] text-white/45">{c.metadata.section}</p>
                  )}
                  <p className="text-xs text-white/80 leading-relaxed">{c.content}</p>
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}