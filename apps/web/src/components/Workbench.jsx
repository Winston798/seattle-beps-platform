import { useEffect, useRef, useState } from "react";
import { api, BUILDING_TYPES, FIELD_LABELS, NEIGHBORHOODS, PRESETS, PROPERTY_TYPES, REQUIRED_FIELDS, fmt } from "../api";
import { DispatchLog, Figure, Horizon, Markdown, Note, SectionHead, SourceNote, Stamp, Tower } from "./ui";

const EMPTY = Object.fromEntries(Object.keys(FIELD_LABELS).map((k) => [k, ""]));
const NUMERIC = ["property_gfa_building", "year_built", "number_of_buildings", "number_of_floors", "property_gfa_total", "property_gfa_parking"];
const BOOL = ["has_natural_gas", "has_steam", "has_electricity"];
const STEPS = ["Reading the request", "Estimating emissions", "Searching the regulations and the EPA manual",
  "Writing the cited answer", "Filing the audit"];

export function toPayload(form) {
  const out = {};
  for (const [k, v] of Object.entries(form)) {
    if (v === "" || v == null) continue;
    if (NUMERIC.includes(k)) out[k] = Number(v);
    else if (BOOL.includes(k)) out[k] = v === "true";
    else out[k] = v;
  }
  return out;
}
const fromPreset = (b) => ({ ...EMPTY, ...Object.fromEntries(Object.entries(b).map(([k, v]) => [k, String(v)])) });

function Field({ name, form, setForm, wide }) {
  const required = REQUIRED_FIELDS.includes(name);
  const set = (e) => setForm({ ...form, [name]: e.target.value });
  const options = { primary_property_type: PROPERTY_TYPES, building_type: BUILDING_TYPES, neighborhood: NEIGHBORHOODS }[name];
  let input;
  if (BOOL.includes(name)) {
    input = (
      <div className="mt-1 flex border border-ink/30">
        {[["true", "Yes"], ["false", "No"], ["", "Unknown"]].map(([v, l]) => (
          <button key={l} type="button" onClick={() => setForm({ ...form, [name]: v })}
            className={`flex-1 py-1 font-mono text-[10.5px] uppercase tracking-wider ${form[name] === v ? "bg-ink text-paper" : "text-ink-soft hover:bg-paper-deep"}`}>{l}</button>
        ))}
      </div>
    );
  } else if (options) {
    input = (
      <select className="field" value={form[name]} onChange={set}>
        <option value="">not given</option>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    );
  } else {
    input = <input type="number" className="field" value={form[name]} onChange={set} placeholder={required ? "required" : "optional"} />;
  }
  return (
    <label className={`block ${wide ? "col-span-2" : ""}`}>
      <span className="label">{FIELD_LABELS[name]}{required && <span className="text-ember"> *</span>}</span>
      {input}
    </label>
  );
}

function Scenarios({ rows }) {
  const ok = rows.filter((r) => r.status === "ok");
  if (ok.length < 2) return null;
  return (
    <div className="mt-8">
      <div className="label mb-3">Scenarios the agent chose to run</div>
      <div className="flex flex-wrap items-end gap-x-10 gap-y-6">
        {ok.map((r) => (
          <figure key={r.label} className="w-[210px]">
            <Tower ghgi={r.estimated_ghgi_kgco2e_per_sf} target={r.target_ghgit_kgco2e_per_sf} />
            <figcaption className="mt-2">
              <div className="display text-[15px] leading-tight">{r.label}</div>
              <div className="mt-1 font-mono text-[10.5px] text-ink-faint">
                {r.kind === "separate_building" ? "separate building" :
                  r.changed_vs_baseline?.length ? r.changed_vs_baseline.map((c) => `${c.field} → ${String(c.scenario)}`).join(", ") : "as provided"}
              </div>
              <Stamp status={r.compliance_status} className="mt-2" />
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}

function Findings({ result }) {
  const pred = result.prediction_result;
  const a = pred?.beps_assessment;
  const ok = pred?.status === "ok";
  const gapTone = !a ? "ink" : a.gap_to_target_pct > a.borderline_band_pct ? "ember" : a.gap_to_target_pct >= -a.borderline_band_pct ? "ochre" : "moss";
  return (
    <section className="rise mt-12">
      <SectionHead no="B" title="Findings" kicker={result.intent?.replace("_", " ")}
        right={<span className="flex items-center gap-3">
          {(result.audits?.length ? result.audits : result.audit_id ? [{ audit_id: result.audit_id, compliance_status: result.compliance_status }] : []).map((x) => (
            <span key={x.audit_id} className="font-mono text-[11px]">filed <b>{x.audit_id}</b></span>))}
          {a && <Stamp status={a.compliance_status} />}
        </span>} />

      <div className="mt-4 space-y-2">
        {result.status === "degraded" && <Note tone="ember" title="Offline">The language model is unavailable. Only the model estimate is shown and nothing was filed.</Note>}
        {result.status === "insufficient_info" && (
          <Note tone="ochre" title="Missing">{result.missing_required_fields.map((f) => FIELD_LABELS[f] || f).join(", ")}. The agent stopped before filing an audit.</Note>
        )}
        {pred?.out_of_distribution && <Note tone="ochre" title="Unusual input">{pred.ood_details.map((d) => `${d.field}: ${d.reason}`).join("; ")}</Note>}
        {a?.flags?.includes("BORDERLINE_AUDIT_RECOMMENDED") && (
          <Note tone="ochre" title="Borderline">GHGI is {a.gap_to_target_pct}% from the 2031-35 target, inside the ±{a.borderline_band_pct}% band. An on-site audit should decide.</Note>
        )}
      </div>

      {ok && (
        <>
          <div className="mt-6 grid grid-cols-2 gap-x-8 gap-y-6 lg:grid-cols-4">
            <Figure big label="Annual emissions" value={fmt(pred.predicted_total_ghg_mtco2e, 0)} unit="tCO2e"
              sub={`80% range ${fmt(pred.prediction_interval_mtco2e.p10, 0)} to ${fmt(pred.prediction_interval_mtco2e.p90, 0)}`} />
            <Figure big label="Estimated GHGI" value={fmt(pred.estimated_ghgi_kgco2e_per_sf, 2)} unit="kg/SF·yr" sub={`± ${pred.prediction_uncertainty_band_pct}% typical error`} />
            <Figure big label="2031-35 target" value={fmt(a.target_ghgit_kgco2e_per_sf, 2)} unit="kg/SF·yr" sub={a.beps_activity_type} />
            <Figure big tone={gapTone} label="Distance to target" value={`${a.gap_to_target_pct > 0 ? "+" : ""}${fmt(a.gap_to_target_pct, 0)}%`}
              sub={`${pred.building_size_tier} · ${pred.is_all_electric ? "all-electric" : "fossil fuel on site"}`} />
          </div>
          <div className="mt-8 grid items-end gap-8 lg:grid-cols-[210px_1fr]">
            <Tower ghgi={pred.estimated_ghgi_kgco2e_per_sf} target={a.target_ghgit_kgco2e_per_sf}
              floors={result.building_input?.number_of_floors || 10} />
            <div>
              <div className="label mb-1">Compliance horizon, 2027-2050</div>
              <Horizon assessment={a} ghgi={pred.estimated_ghgi_kgco2e_per_sf} allElectric={pred.is_all_electric} />
            </div>
          </div>
          <table className="mt-6 w-full font-mono text-[11.5px]">
            <thead><tr className="border-b border-ink text-left uppercase tracking-wider text-ink-soft">
              <th className="py-1.5 font-medium">Interval</th><th className="font-medium">Due</th><th className="font-medium">Obligation</th><th className="text-right font-medium">Target</th></tr></thead>
            <tbody>
              {a.schedule.map((s) => (
                <tr key={s.interval} className="border-b border-ink/15">
                  <td className="py-1.5">{s.interval}</td><td>{s.due}</td><td className="text-ink-soft">{s.obligation}</td>
                  <td className="text-right">{s.ghgit_kgco2e_sf ?? "n/a"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {result.scenarios?.length > 0 && <Scenarios rows={result.scenarios} />}
      <div className="mt-8 grid gap-8 lg:grid-cols-[1fr_320px]">
        <DispatchLog trace={result.tool_trace} />
        {result.citations?.length > 0 && (
          <div className="border-t border-ink">
            <div className="label py-2 text-ink">Sources cited · {result.citations.length}</div>
            {result.citations.map((c, i) => <SourceNote key={i} c={c} n={i + 1} />)}
          </div>
        )}
      </div>
    </section>
  );
}

export default function Workbench() {
  const [form, setForm] = useState(fromPreset(PRESETS[0].building));
  const [message, setMessage] = useState(PRESETS[0].message);
  const [active, setActive] = useState(PRESETS[0].id);
  const [chat, setChat] = useState([]);
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState(null);
  const [attach, setAttach] = useState(true);
  const [more, setMore] = useState(false);
  const session = useRef(`S-${Date.now()}`);
  const endRef = useRef(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }); }, [chat, loading]);
  useEffect(() => {
    if (!loading) return undefined;
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 3500);
    return () => clearInterval(t);
  }, [loading]);

  function pick(p) { setForm(fromPreset(p.building)); setMessage(p.message); setActive(p.id); }

  async function submit() {
    if (!message.trim() || loading) return;
    const building = attach ? toPayload(form) : undefined;
    setChat((c) => [...c, { role: "user", text: message, building }]);
    setLoading(true); setStep(0);
    try {
      const res = await api.agent(message, building && Object.keys(building).length ? building : undefined, session.current);
      setResult(res);
      setChat((c) => [...c, { role: "agent", text: res.agent_response, res }]);
    } catch (e) {
      setChat((c) => [...c, { role: "agent", text: `The request failed: ${e.message}`, error: true }]);
    } finally {
      setLoading(false);
    }
  }

  const optional = Object.keys(FIELD_LABELS).filter((f) => !REQUIRED_FIELDS.includes(f));
  return (
    <div>
      <div className="grid gap-10 xl:grid-cols-[360px_1fr]">
        {/* left: case files + dossier */}
        <aside>
          <SectionHead no="A" title="Case files" />
          <ol className="mt-1">
            {PRESETS.map((p, i) => (
              <li key={p.id}>
                <button onClick={() => pick(p)}
                  className={`group grid w-full grid-cols-[1.6rem_1fr] items-baseline border-b border-ink/15 py-2.5 text-left ${active === p.id ? "" : "opacity-70 hover:opacity-100"}`}>
                  <span className={`font-mono text-[11px] ${active === p.id ? "text-ember" : "text-ink-faint"}`}>{String(i + 1).padStart(2, "0")}</span>
                  <span>
                    <span className={`display text-[17px] leading-tight ${active === p.id ? "italic" : ""}`}>{p.label}</span>
                    <span className="block font-mono text-[10.5px] text-ink-faint">{p.note}</span>
                  </span>
                </button>
              </li>
            ))}
          </ol>

          <div className="mt-8 flex items-baseline justify-between border-b border-ink pb-1">
            <span className="label text-ink">Building dossier</span>
            <button className="font-mono text-[10.5px] uppercase tracking-label text-ember" onClick={() => { setForm({ ...EMPTY }); setActive(null); }}>clear</button>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-x-5 gap-y-4">
            {REQUIRED_FIELDS.map((f) => <Field key={f} name={f} form={form} setForm={setForm} wide={f === "primary_property_type"} />)}
          </div>
          <button onClick={() => setMore(!more)} className="mt-5 font-mono text-[10.5px] uppercase tracking-label text-ink-soft hover:text-ink">
            {more ? "Hide" : "Show"} optional details ({optional.length})
          </button>
          {more && (
            <div className="mt-3 grid grid-cols-2 gap-x-5 gap-y-4">
              {optional.map((f) => <Field key={f} name={f} form={form} setForm={setForm} />)}
            </div>
          )}
          <p className="mt-5 text-[12.5px] leading-snug text-ink-faint">
            Fields left empty stay empty. The model handles them as missing and the agent never fills them in for you.
          </p>
          <label className="mt-3 flex items-center gap-2 font-mono text-[11px] text-ink-soft">
            <input type="checkbox" className="accent-ember" checked={attach} onChange={(e) => setAttach(e.target.checked)} />
            Send the dossier with the message
          </label>
        </aside>

        {/* right: correspondence */}
        <section className="min-w-0">
          <SectionHead no="A.2" title="Correspondence" />
          <div className="max-h-[620px] min-h-[300px] overflow-y-auto pr-2">
            {chat.length === 0 && !loading && (
              <div className="py-10">
                <p className="display max-w-2xl text-[1.75rem] leading-snug text-ink-soft">
                  Pick a case file or describe a building. Ask a <em className="text-ink">policy question</em>, request an
                  <em className="text-ink"> audit</em>, or ask <em className="text-ember">what if</em>: the agent decides which tools it needs.
                </p>
              </div>
            )}
            {chat.map((m, i) => m.role === "user" ? (
              <div key={i} className="mt-8 grid grid-cols-[4.5rem_1fr] gap-4">
                <span className="label pt-1.5">You</span>
                <div>
                  <p className="display text-[1.35rem] italic leading-snug">{m.text}</p>
                  {m.building && <span className="mt-1 block font-mono text-[10.5px] text-ink-faint">with {Object.keys(m.building).length} dossier fields</span>}
                </div>
              </div>
            ) : (
              <div key={i} className="mt-6 grid grid-cols-[4.5rem_1fr] gap-4 border-t border-ink/15 pt-4">
                <span className={`label pt-1 ${m.error ? "text-ember" : "text-ink"}`}>Agent</span>
                <div className="min-w-0">
                  <Markdown>{m.text}</Markdown>
                  {m.res && m.res !== result && (
                    <button onClick={() => setResult(m.res)} className="mt-2 font-mono text-[10.5px] uppercase tracking-label text-ember">show these findings</button>
                  )}
                </div>
              </div>
            ))}
            {loading && (
              <div className="mt-6 grid grid-cols-[4.5rem_1fr] gap-4 border-t border-ink/15 pt-4">
                <span className="label pt-0.5 text-ink">Agent</span>
                <ol className="font-mono text-[12px]">
                  {STEPS.map((s, i) => (
                    <li key={s} className={i > step ? "text-ink-faint/50" : i === step ? "text-ink" : "text-ink-faint line-through decoration-ember"}>
                      {String(i + 1).padStart(2, "0")} {s}{i === step && <span className="blink">_</span>}
                    </li>
                  ))}
                </ol>
              </div>
            )}
            <div ref={endRef} />
          </div>
          <div className="mt-4 border-t-2 border-ink pt-3">
            <textarea rows={3} value={message} onChange={(e) => setMessage(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(); }}
              className="display w-full resize-none border-0 bg-transparent p-0 text-[1.2rem] leading-snug placeholder:text-ink-faint focus:outline-none focus:ring-0"
              placeholder="Write to the agent..." />
            <div className="mt-2 flex items-center justify-between">
              <span className="font-mono text-[10.5px] text-ink-faint">Ctrl + Enter to send</span>
              <button onClick={submit} disabled={loading} className="btn-ink">{loading ? "Working" : "Send"} <span aria-hidden>→</span></button>
            </div>
          </div>
        </section>
      </div>
      {result && <Findings result={result} />}
    </div>
  );
}
