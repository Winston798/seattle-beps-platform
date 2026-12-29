import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { api, STATUS, fmt } from "../api";
import { DispatchLog, Markdown, Note, SectionHead, Stamp, Tower, docName } from "./ui";

const ORDER = ["NON_COMPLIANT_ACTION_REQUIRED", "BORDERLINE_REVIEW", "COMPLIANT"];
const BAR = { NON_COMPLIANT_ACTION_REQUIRED: "bg-ember", BORDERLINE_REVIEW: "bg-ochre", COMPLIANT: "bg-moss" };
const when = (iso) => new Date(iso).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

function Filed({ audit, onClose }) {
  const p = audit.prediction || {}, a = audit.beps_assessment || {}, b = audit.building_input || {};
  useEffect(() => {
    const k = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return createPortal(
    <div className="fixed inset-0 z-30 flex justify-end bg-ink/40" onClick={onClose}>
      <div className="rise relative h-full w-full max-w-3xl overflow-y-auto bg-paper px-8 py-7 shadow-[-20px_0_60px_rgba(20,19,16,0.25)]" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between border-b-2 border-ink pb-3">
          <div>
            <div className="label">Audit ticket</div>
            <div className="display mt-1 text-[2rem] leading-none">{audit.audit_id}</div>
            <div className="mt-1 font-mono text-[11px] text-ink-faint">filed {when(audit.created_at)}{audit.scenario_label ? ` · scenario "${audit.scenario_label}"` : ""}</div>
          </div>
          <button onClick={onClose} className="btn-line">Close</button>
        </div>
        <Stamp status={audit.compliance_status} className="absolute right-10 top-28 rotate-[-8deg] scale-150 bg-paper/80" />

        <div className="mt-8 grid gap-8 md:grid-cols-[210px_1fr]">
          <Tower ghgi={p.estimated_ghgi_kgco2e_per_sf} target={a.target_ghgit_kgco2e_per_sf} floors={b.number_of_floors || 10} />
          <dl className="grid content-start grid-cols-2 gap-x-6 gap-y-4 font-mono text-[12px]">
            {[["Use", b.primary_property_type], ["Floor area", `${fmt(b.property_gfa_building)} SF`], ["Built", b.year_built],
              ["Fuel", [b.has_natural_gas && "gas", b.has_steam && "steam", b.has_electricity && "electric"].filter(Boolean).join(" + ")],
              ["Annual emissions", `${fmt(p.predicted_total_ghg_mtco2e, 1)} tCO2e`], ["GHGI / target", `${p.estimated_ghgi_kgco2e_per_sf} / ${a.target_ghgit_kgco2e_per_sf}`],
              ["Gap", `${a.gap_to_target_pct}%`], ["Size tier", p.building_size_tier]].map(([k, v]) => (
              <div key={k}><dt className="label">{k}</dt><dd className="mt-0.5 text-ink">{v ?? "n/a"}</dd></div>
            ))}
          </dl>
        </div>
        <p className="mt-6 text-[13px] text-ink-soft">{a.status_reason}</p>
        <p className="mt-1 font-mono text-[11px] text-ink-faint">
          Provided: {audit.input_audit?.user_provided?.join(", ")} · left empty: {audit.input_audit?.missing_optional?.join(", ") || "none"}
        </p>
        <div className="mt-6 flex gap-2">
          <a className="btn-line" href={api.exportUrl(audit.audit_id, "md")}>Download Markdown</a>
          <a className="btn-line" href={api.exportUrl(audit.audit_id, "json")}>Download JSON</a>
        </div>
        <div className="mt-8 border-t border-ink pt-2 label text-ink">Assessment</div>
        <Markdown className="mt-2">{audit.summary}</Markdown>
        {audit.citations?.length > 0 && (
          <p className="mt-6 font-mono text-[11px] text-ink-soft">
            Sources: {audit.citations.map((c) => `${docName(c.source)} p.${c.page}`).join(" · ")}
          </p>
        )}
      </div>
    </div>,
    document.body,
  );
}

export default function AuditLedger() {
  const [filter, setFilter] = useState("");
  const [data, setData] = useState({ items: [], counts: {} });
  const [hist, setHist] = useState([]);
  const [tab, setTab] = useState("audits");
  const [sel, setSel] = useState(null);
  const [openHist, setOpenHist] = useState(null);
  const [err, setErr] = useState(null);

  async function load() {
    setErr(null);
    try {
      const [a, h] = await Promise.all([api.audits(filter), api.history()]);
      setData(a); setHist(h.items);
    } catch (e) { setErr(e.message); }
  }
  useEffect(() => { load(); }, [filter]);
  const counts = data.counts || {};
  const total = Object.values(counts).reduce((x, y) => x + y, 0);

  return (
    <div>
      <SectionHead no="04" title="Ledger" right={<button onClick={load} className="btn-line">Refresh</button>} />
      {err && <div className="mt-4"><Note tone="ember" title="Error">{err}</Note></div>}

      <div className="mt-8 grid grid-cols-2 gap-y-6 md:grid-cols-4">
        <div className="md:border-r md:border-ink/20 md:pr-6">
          <div className="label">Audits on file</div>
          <div className="display-wonk mt-1 text-[4.5rem] leading-none">{total}</div>
        </div>
        {ORDER.map((s) => (
          <button key={s} onClick={() => setFilter(filter === s ? "" : s)}
            className={`text-left md:px-6 ${s !== "COMPLIANT" ? "md:border-r md:border-ink/20" : ""} ${filter && filter !== s ? "opacity-40" : ""}`}>
            <Stamp status={s} />
            <div className={`display mt-2 text-[3rem] leading-none text-${STATUS[s].tone}`}>{counts[s] ?? 0}</div>
          </button>
        ))}
      </div>
      {total > 0 && (
        <div className="mt-5 flex h-2.5 w-full">
          {ORDER.map((s) => counts[s] ? <div key={s} className={`${BAR[s]} grow-y`} style={{ width: `${(counts[s] / total) * 100}%` }} /> : null)}
        </div>
      )}

      <div className="mt-10 flex gap-6 border-b-2 border-ink">
        {[["audits", "Register"], ["history", "Correspondence log"]].map(([k, l]) => (
          <button key={k} onClick={() => setTab(k)}
            className={`-mb-[2px] border-b-2 pb-2 display text-[1.25rem] ${tab === k ? "border-ember text-ink" : "border-transparent text-ink-faint hover:text-ink"}`}>{l}</button>
        ))}
        {filter && <button onClick={() => setFilter("")} className="ml-auto self-center font-mono text-[10.5px] uppercase tracking-label text-ember">clear filter</button>}
      </div>

      {tab === "audits" ? (
        <div className="overflow-x-auto">
          <table className="w-full font-mono text-[12px]">
            <thead><tr className="border-b border-ink text-left uppercase tracking-wider text-ink-soft">
              <th className="py-2 font-medium">Ticket</th><th className="font-medium">Filed</th><th className="font-medium">Use</th>
              <th className="text-right font-medium">Floor area</th><th className="text-right font-medium">tCO2e</th>
              <th className="text-right font-medium">GHGI / target</th><th className="pl-6 font-medium">Status</th><th /></tr></thead>
            <tbody>
              {data.items.map((a) => (
                <tr key={a.audit_id} className="cursor-pointer border-b border-ink/15 hover:bg-paper-deep" onClick={() => setSel(a)}>
                  <td className="py-2.5 font-medium">{a.audit_id}</td>
                  <td className="text-ink-soft">{when(a.created_at)}</td>
                  <td>{a.building_input?.primary_property_type}</td>
                  <td className="text-right">{fmt(a.building_input?.property_gfa_building)}</td>
                  <td className="text-right">{fmt(a.prediction?.predicted_total_ghg_mtco2e, 0)}</td>
                  <td className="text-right">{a.prediction?.estimated_ghgi_kgco2e_per_sf} / {a.beps_assessment?.target_ghgit_kgco2e_per_sf}</td>
                  <td className="pl-6"><Stamp status={a.compliance_status} /></td>
                  <td className="text-right text-ember">open →</td>
                </tr>
              ))}
              {!data.items.length && <tr><td colSpan="8" className="py-12 text-center display text-xl text-ink-faint">Nothing on file yet.</td></tr>}
            </tbody>
          </table>
        </div>
      ) : (
        <ol>
          {hist.map((h) => (
            <li key={h.interaction_id} className="border-b border-ink/15 py-4">
              <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 font-mono text-[10.5px] uppercase tracking-wider text-ink-faint">
                <span className="text-ink">{h.interaction_id}</span>
                <span>{h.intent?.replace("_", " ") || "n/a"}</span>
                <span className={h.status === "ok" || h.status === "policy_answer" ? "" : "text-ember"}>{h.status}</span>
                {h.audit_id && <span className="text-ember">{h.audit_id}</span>}
                <span className="ml-auto normal-case">{when(h.created_at)}</span>
              </div>
              <button className="mt-1.5 block text-left" onClick={() => setOpenHist(openHist === h.interaction_id ? null : h.interaction_id)}>
                <span className="display text-[1.2rem] italic leading-snug">{h.user_message}</span>
              </button>
              {openHist === h.interaction_id && (
                <div className="mt-4 grid gap-6 border-l-2 border-ink pl-5 lg:grid-cols-[1fr_340px]">
                  <Markdown>{h.agent_response}</Markdown>
                  <DispatchLog trace={h.tool_trace} defaultOpen />
                </div>
              )}
            </li>
          ))}
          {!hist.length && <li className="py-12 text-center display text-xl text-ink-faint">No conversations yet.</li>}
        </ol>
      )}
      {sel && <Filed audit={sel} onClose={() => setSel(null)} />}
    </div>
  );
}
