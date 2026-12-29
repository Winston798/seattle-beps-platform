// API client. Requests go to the same origin; Vite (dev) and nginx (Docker) proxy /api and /health.
async function request(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text.slice(0, 300)}`);
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  model: () => request("/api/v1/model"),
  predict: (building) => request("/api/v1/predict", { method: "POST", body: JSON.stringify(building) }),
  qa: (question, k = 5) => request("/api/v1/qa", { method: "POST", body: JSON.stringify({ question, k }) }),
  agent: (message, building_input, session_id) =>
    request("/api/v1/agent", { method: "POST", body: JSON.stringify({ message, building_input, session_id }) }),
  audits: (status) => request(`/api/v1/audits?limit=200${status ? `&status=${status}` : ""}`),
  audit: (id) => request(`/api/v1/audits/${encodeURIComponent(id)}`),
  history: () => request("/api/v1/history?limit=100"),
  exportUrl: (id, format) => `/api/v1/audits/${encodeURIComponent(id)}/export?format=${format}`,
};

export const PROPERTY_TYPES = [
  "Office", "Hotel", "K-12 School", "Multifamily Housing", "Multifamily LR (1-4)", "Multifamily MR (5-9)",
  "Retail Store", "Supermarket/Grocery Store", "Medical Office", "Laboratory", "Senior Living Community",
  "Worship Facility", "Non-Refrigerated Warehouse", "Distribution Center", "Self-Storage Facility",
  "Mixed Use Property", "Other",
];
export const BUILDING_TYPES = ["NonResidential", "Multifamily LR (1-4)", "Multifamily MR (5-9)", "Multifamily HR (10+)",
  "School", "Hospital", "University"];
export const NEIGHBORHOODS = ["BALLARD", "CENTRAL", "DELRIDGE NEIGHBORHOODS", "DOWNTOWN", "EAST", "GREATER DUWAMISH",
  "LAKE UNION", "MAGNOLIA / QUEEN ANNE", "NORTH", "NORTHEAST", "NORTHWEST", "SOUTHEAST", "SOUTHWEST"];

// Case files offered on the assessment desk.
export const PRESETS = [
  {
    id: "old-gas-office",
    label: "1962 downtown office",
    note: "Gas, district steam, 14 floors",
    message: "Assess the BEPS compliance of this 1962 office building and give a staged retrofit roadmap.",
    building: { primary_property_type: "Office", property_gfa_building: 185000, year_built: 1962, has_natural_gas: true,
      has_steam: true, has_electricity: true, number_of_floors: 14, neighborhood: "DOWNTOWN", building_type: "NonResidential" },
  },
  {
    id: "what-if-electrify",
    label: "1985 office, what if electrified?",
    note: "Agent plans its own tool calls",
    message: "If this 1985 gas-heated office were fully electrified (no natural gas), how would its GHGI and BEPS status change? Compare the current building with the electrified one, give staged retrofit advice, and record an audit for the current building.",
    building: { primary_property_type: "Office", property_gfa_building: 250000, year_built: 1985, has_natural_gas: true,
      has_steam: false, has_electricity: true },
  },
  {
    id: "gas-office-1985",
    label: "1985 office, gas heat",
    note: "250,000 SF, no steam",
    message: "How far is this 1985 gas-heated office from its BEPS targets?",
    building: { primary_property_type: "Office", property_gfa_building: 250000, year_built: 1985, has_natural_gas: true,
      has_steam: false, has_electricity: true },
  },
  {
    id: "all-electric-mf",
    label: "2019 all-electric apartments",
    note: "Mid-rise, 80,000 SF",
    message: "Check the BEPS status of this all-electric apartment building built in 2019.",
    building: { primary_property_type: "Multifamily MR (5-9)", property_gfa_building: 80000, year_built: 2019,
      has_natural_gas: false, has_steam: false, has_electricity: true, number_of_floors: 6, building_type: "Multifamily MR (5-9)" },
  },
];

export const REQUIRED_FIELDS = ["primary_property_type", "property_gfa_building", "year_built", "has_natural_gas", "has_steam", "has_electricity"];
export const FIELD_LABELS = {
  primary_property_type: "Primary use",
  property_gfa_building: "Floor area, SF (excl. parking)",
  year_built: "Year built",
  has_natural_gas: "Natural gas",
  has_steam: "District steam",
  has_electricity: "Electricity",
  building_type: "Building type",
  number_of_buildings: "Buildings",
  number_of_floors: "Floors",
  property_gfa_total: "Total property GFA, SF",
  property_gfa_parking: "Parking GFA, SF",
  neighborhood: "Neighborhood",
};

export const STATUS = {
  COMPLIANT: { word: "Compliant", tone: "moss" },
  BORDERLINE_REVIEW: { word: "Borderline", tone: "ochre" },
  NON_COMPLIANT_ACTION_REQUIRED: { word: "Action required", tone: "ember" },
};

export const fmt = (v, digits) => (v == null || Number.isNaN(v) ? "n/a"
  : typeof v === "number" ? v.toLocaleString("en-US", digits != null ? { maximumFractionDigits: digits, minimumFractionDigits: digits } : undefined) : String(v));
