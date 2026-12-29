import { useEffect, useMemo, useState } from "react";
import { api, PROPERTY_TYPES, fmt } from "../api";
import { Figure, Horizon, Meter, Note, SectionHead, Stamp, Tower } from "./ui";

const GFA_GRID = [21000, 30000, 45000, 60000, 90000, 130000, 180000, 220000, 300000, 420000, 600000];
const FUELS = [
  { key: "electric", label: "Electric only", gas: false, steam: false },
  { key: "gas", label: "Electric + gas", gas: true, steam: false },
  { key: "steam", label: "Electric + steam", gas: false, steam: true },
  { key: "both", label: "Gas + steam", gas: true, steam: true },
];
const TIERS = [20000, 50000, 90000, 220000];

function useDebounced(value, ms = 280) {
  const [v, setV] = useState(value);
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t); }, [value, ms]);
  return v;
}

function AreaCurve({ points, current }) {
  if (points.length < 2) return <div className="h-[230px]" />;
  const W = 640, H = 230, L = 46, R = 14, T = 16, B = 30;
  const lx = points.map((p) => Math.log(p.gfa));
  const xMin = Math.min(...lx), xMax = Math.max(...lx);
  const yMax = Math.max(...points.map((p) => p.total), current?.total || 0) * 1.12;
  const X = (g) => L + ((Math.log(g) - xMin) / (xMax - xMin)) * (W - L - R);
  const Y = (v) => H - B - (v / yMax) * (H - T - B);
  const d = points.map((p, i) => `${i ? "L" : "M"}${X(p.gfa).toFixed(1)},${Y(p.total).toFixed(1)}`).join(" ");
  const area = `${d} L${X(points.at(-1).gfa)},${H - B} L${X(points[0].gfa)},${H - B} Z`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Predicted annual emissions across floor areas">
      {TIERS.filter((t) => t > points[0].gfa).map((t) => (
        <g key={t}>
          <line x1={X(t)} x2={X(t)} y1={T} y2={H - B} stroke="#141310" strokeOpacity="0.12" strokeDasharray="3 3" />
          <text x={X(t) + 3} y={T + 8} className="tick">{t / 1000}k tier</text>
        </g>
      ))}
      <path d={area} fill="#141310" opacity="0.06" />
      <path d={d} fill="none" stroke="#141310" strokeWidth="2" />
      {points.map((p) => <rect key={p.gfa} x={X(p.gfa) - 2} y={Y(p.total) - 2} width="4" height="4" fill="#141310" />)}
      {current && (
        <g>
          <line x1={X(current.gfa)} x2={X(current.gfa)} y1={Y(current.total)} y2={H - B} stroke="#e5481f" />
          <circle cx={X(current.gfa)} cy={Y(current.total)} r="6" fill="#e5481f" />
          <text x={X(current.gfa) + 9} y={Y(current.total) - 8} className="tick" style={{ fill: "#e5481f" }}>{fmt(current.total, 0)} t</text>
        </g>
      )}
      {[0.5, 1].map((f) => <text key={f} x={L - 6} y={Y((yMax / 1.12) * f) + 3} textAnchor="end" className="tick">{fmt((yMax / 1.12) * f, 0)}</text>)}
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="#141310" />
      {[points[0].gfa, 50000, 220000, points.at(-1).gfa].map((g) => (
        <text key={g} x={X(g)} y={H - 10} textAnchor="middle" className="tick">{g >= 1000 ? `${Math.round(g / 1000)}k` : g} SF</text>
      ))}
    </svg>
  );
}

export default function Sandbox() {
  const [p, setP] = useState({ primary_property_type: "Office", property_gfa_building: 150000, year_built: 1975, has_natural_gas: true, has_steam: false });
  const q = useDebounced(p);
  const [res, setRes] = useState(null);
  const [curve, setCurve] = useState([]);
  const [fuels, setFuels] = useState([]);
  const [err, setErr] = useState(null);
  const base = useMemo(() => ({ ...q, has_electricity: true }), [q]);

  useEffect(() => {
    let alive = true;
    setErr(null);
    api.predict(base).then((r) => alive && setRes(r)).catch((e) => alive && setErr(e.message));
    Promise.all(GFA_GRID.map((g) => api.predict({ ...base, property_gfa_building: g })))
      .then((rs) => alive && setCurve(rs.map((r, i) => ({ gfa: GFA_GRID[i], total: r.predicted_total_ghg_mtco2e }))))
      .catch(() => {});
    Promise.all(FUELS.map((f) => api.predict({ ...base, has_natural_gas: f.gas, has_steam: f.steam })))
      .then((rs) => alive && setFuels(rs.map((r, i) => ({ ...FUELS[i], r }))))
      .catch(() => {});
    return () => { alive = false; };
  }, [base]);

  const a = res?.beps_assessment;
  const target = a?.target_ghgit_kgco2e_per_sf;
  const fuelMax = Math.max(...fuels.map((f) => f.r.estimated_ghgi_kgco2e_per_sf), target || 0, 0.1) * 1.08;
  const age = new Date().getFullYear() - p.year_built;

  return (
    <div className="grid gap-12 lg:grid-cols-[320px_1fr]">
      <aside>
        <SectionHead no="02" title="Inputs" />
        <p className="mt-3 text-[13px] leading-snug text-ink-soft">
          Every change calls the prediction endpoint directly. Only the six required fields are sent; the optional ones stay missing.
        </p>
        <label className="mt-6 block">
          <span className="label">Primary use</span>
          <select className="field" value={p.primary_property_type} onChange={(e) => setP({ ...p, primary_property_type: e.target.value })}>
            {PROPERTY_TYPES.map((t) => <option key={t}>{t}</option>)}
          </select>
        </label>
        <label className="mt-7 block">
          <span className="flex items-baseline justify-between"><span className="label">Floor area</span>
            <span className="display text-xl">{fmt(p.property_gfa_building)}<span className="ml-1 font-mono text-[10.5px] text-ink-faint">SF</span></span></span>
          <input type="range" className="range mt-1" min={Math.log10(15000)} max={Math.log10(1200000)} step="0.01" value={Math.log10(p.property_gfa_building)}
            onChange={(e) => setP({ ...p, property_gfa_building: Math.round(10 ** Number(e.target.value) / 500) * 500 })} />
        </label>
        <label className="mt-6 block">
          <span className="flex items-baseline justify-between"><span className="label">Year built</span>
            <span className="display text-xl">{p.year_built}<span className="ml-1 font-mono text-[10.5px] text-ink-faint">{age} yrs old</span></span></span>
          <input type="range" className="range mt-1" min="1890" max="2025" value={p.year_built}
            onChange={(e) => setP({ ...p, year_built: Number(e.target.value) })} />
        </label>
        <div className="mt-6 label">Energy supply</div>
        <div className="mt-2 grid grid-cols-2 border-l border-t border-ink/30">
          {FUELS.map((f) => {
            const on = p.has_natural_gas === f.gas && p.has_steam === f.steam;
            return (
              <button key={f.key} onClick={() => setP({ ...p, has_natural_gas: f.gas, has_steam: f.steam })}
                className={`border-b border-r border-ink/30 px-2 py-2 text-left font-mono text-[11px] ${on ? "bg-ink text-paper" : "hover:bg-paper-deep"}`}>
                {f.label}
              </button>
            );
          })}
        </div>
      </aside>

      <section className="min-w-0">
        <SectionHead no="02.1" title="Estimate" right={a && <Stamp status={a.compliance_status} />} />
        <div className="mt-3 space-y-2">
          {err && <Note tone="ember" title="Error">{err}</Note>}
          {res?.out_of_distribution && <Note title="Unusual input">{res.ood_details.map((d) => `${d.field}: ${d.reason}`).join("; ")}</Note>}
        </div>
        {res?.status === "ok" && (
          <div className="mt-6 grid gap-10 md:grid-cols-[210px_1fr]">
            <Tower ghgi={res.estimated_ghgi_kgco2e_per_sf} target={target} />
            <div className="grid content-start grid-cols-2 gap-x-8 gap-y-7">
              <Figure big label="GHGI" value={fmt(res.estimated_ghgi_kgco2e_per_sf, 2)} unit="kg/SF·yr" sub={`± ${res.prediction_uncertainty_band_pct}%`}
                tone={res.estimated_ghgi_kgco2e_per_sf > target ? "ember" : "moss"} />
              <Figure big label="Annual emissions" value={fmt(res.predicted_total_ghg_mtco2e, 0)} unit="tCO2e" />
              <Figure label="2031-35 target" value={fmt(target, 2)} sub={a.beps_activity_type} />
              <Figure label="Size tier" value={res.building_size_tier.replace(" SF", "")} sub={`first target due ${a.first_target_deadline || "n/a"}`} />
            </div>
          </div>
        )}
        {res?.status === "ok" && (
          <div className="mt-10">
            <div className="label mb-1">Compliance horizon</div>
            <Horizon assessment={a} ghgi={res.estimated_ghgi_kgco2e_per_sf} allElectric={res.is_all_electric} />
          </div>
        )}
        <div className="mt-10 grid gap-12 xl:grid-cols-[1.4fr_1fr]">
          <div>
            <div className="label border-b border-ink pb-1 text-ink">Floor area vs. annual emissions</div>
            <p className="mt-2 text-[12.5px] text-ink-faint">The model is constrained so that a larger building never predicts less.</p>
            <AreaCurve points={curve} current={res?.status === "ok" ? { gfa: p.property_gfa_building, total: res.predicted_total_ghg_mtco2e } : null} />
          </div>
          <div>
            <div className="label border-b border-ink pb-1 text-ink">Energy supply vs. GHGI</div>
            <div className="mt-4 space-y-4">
              {fuels.map((f) => {
                const v = f.r.estimated_ghgi_kgco2e_per_sf;
                return (
                  <div key={f.key}>
                    <div className="flex items-baseline justify-between">
                      <span className="font-mono text-[11.5px]">{f.label}</span>
                      <span className="display text-lg">{fmt(v, 2)}</span>
                    </div>
                    <div className="relative mt-1">
                      <Meter value={v} max={fuelMax} tone={target != null && v > target ? "ember" : "moss"} />
                      {target != null && <div className="absolute -top-1.5 h-[19px] w-[2px] bg-ink" style={{ left: `${(target / fuelMax) * 100}%` }} />}
                    </div>
                  </div>
                );
              })}
              {target != null && <p className="font-mono text-[10.5px] text-ink-faint">Black tick: 2031-35 target for {a.beps_activity_type}, {target} kgCO2e/SF·yr</p>}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
