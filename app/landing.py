"""A small self-contained landing page for the API root.

Server-renders the live model metadata (so it works even offline / without a
CDN) and provides a minimal "try a prediction" form that calls ``/predict``.
This gives the service a human-friendly front door alongside the OpenAPI docs.
"""

from __future__ import annotations

from ml_project.artifacts import LoadedArtifacts


def render_landing(bundle: LoadedArtifacts | None) -> str:
    """Return the HTML for ``GET /``."""
    if bundle is None:
        return (
            "<html><body style='font-family:system-ui;padding:2rem'>"
            "<h1>Hospital Readmission Risk API</h1>"
            "<p style='color:#b00'>Model artifacts not loaded. Run "
            "<code>make train</code> first.</p></body></html>"
        )

    m = bundle.metadata
    tm = m.get("test_metrics", {})
    version = m.get("model_version", "unknown")
    prod = m.get("production_model", "unknown")
    thr = bundle.threshold

    def pct(x: float) -> str:
        return f"{x:.1%}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Hospital Readmission Risk API</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --ink:#e2e8f0; --mut:#94a3b8;
           --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,Segoe UI,Roboto,sans-serif;
          background:var(--bg); color:var(--ink); line-height:1.5; }}
  .wrap {{ max-width:880px; margin:0 auto; padding:2rem 1.25rem 3rem; }}
  h1 {{ font-size:1.6rem; margin:0 0 .25rem; }}
  .sub {{ color:var(--mut); margin:0 0 1.25rem; }}
  .badge {{ display:inline-flex; gap:.5rem; align-items:center; background:#052e16;
            color:var(--ok); border:1px solid #14532d; padding:.4rem .7rem;
            border-radius:999px; font-size:.85rem; }}
  .dot {{ width:.6rem; height:.6rem; border-radius:50%; background:var(--ok); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
           gap:.75rem; margin:1.25rem 0; }}
  .card {{ background:var(--card); border:1px solid #334155; border-radius:12px;
           padding:1rem; }}
  .card .k {{ color:var(--mut); font-size:.75rem; text-transform:uppercase;
              letter-spacing:.04em; }}
  .card .v {{ font-size:1.5rem; font-weight:600; margin-top:.25rem; }}
  a {{ color:var(--accent); }}
  .row {{ display:grid; grid-template-columns:1fr 1fr; gap:.6rem; }}
  label {{ font-size:.8rem; color:var(--mut); display:block; margin-bottom:.2rem; }}
  input {{ width:100%; padding:.5rem; border-radius:8px; border:1px solid #334155;
           background:#0b1220; color:var(--ink); }}
  button {{ margin-top:.9rem; background:var(--accent); color:#04293b; border:0;
            padding:.6rem 1.1rem; border-radius:8px; font-weight:700; cursor:pointer; }}
  #out {{ margin-top:1rem; font-size:1.05rem; min-height:1.5rem; }}
  .flag {{ color:var(--warn); font-weight:700; }}
  .noflag {{ color:var(--ok); font-weight:700; }}
  code {{ background:#0b1220; padding:.1rem .35rem; border-radius:6px; }}
  footer {{ color:var(--mut); font-size:.8rem; margin-top:2rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🏥 Hospital Readmission Risk API</h1>
  <p class="sub">Flags discharged diabetic patients at risk of 30-day readmission.</p>
  <span class="badge"><span class="dot"></span> Model loaded — <code>{version}</code>
    &nbsp;·&nbsp; production: <b>{prod}</b></span>

  <div class="grid">
    <div class="card"><div class="k">Test PR-AUC</div><div class="v">{tm.get("pr_auc",0):.3f}</div></div>
    <div class="card"><div class="k">Test ROC-AUC</div><div class="v">{tm.get("roc_auc",0):.3f}</div></div>
    <div class="card"><div class="k">Recall @ threshold</div><div class="v">{pct(tm.get("recall",0))}</div></div>
    <div class="card"><div class="k">Decision threshold</div><div class="v">{thr:.3f}</div></div>
  </div>

  <div class="card">
    <h3 style="margin:.2rem 0 .8rem">Try a prediction</h3>
    <div class="row">
      <div><label>Time in hospital (days)</label><input id="time_in_hospital" type="number" value="8"/></div>
      <div><label>Prior inpatient visits</label><input id="number_inpatient" type="number" value="3"/></div>
      <div><label># Medications</label><input id="num_medications" type="number" value="22"/></div>
      <div><label># Diagnoses</label><input id="number_diagnoses" type="number" value="9"/></div>
      <div><label># Lab procedures</label><input id="num_lab_procedures" type="number" value="55"/></div>
      <div><label>Emergency visits (prior yr)</label><input id="number_emergency" type="number" value="2"/></div>
    </div>
    <button onclick="predict()">Predict readmission risk</button>
    <div id="out"></div>
  </div>

  <p style="margin-top:1.25rem">
    Explore the API: <a href="/docs">/docs (OpenAPI)</a> ·
    <a href="/metrics">/metrics (monitoring)</a> ·
    <a href="/health">/health</a>
  </p>

  <footer>scikit-learn HistGBM (isotonic-calibrated) · cost-based threshold (FN:FP 10:1) ·
    decision uses the calibrated threshold, never 0.5.</footer>
</div>

<script>
async function predict() {{
  const ids = ["time_in_hospital","number_inpatient","num_medications",
               "number_diagnoses","num_lab_procedures","number_emergency"];
  const rec = {{ num_procedures: 1, number_outpatient: 0, insulin: "Up", diag_1: "428" }};
  ids.forEach(id => rec[id] = Number(document.getElementById(id).value));
  const out = document.getElementById("out");
  out.textContent = "Scoring…";
  try {{
    const r = await fetch("/predict", {{
      method: "POST", headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ records: [rec] }})
    }});
    const d = await r.json();
    const p = d.predictions[0];
    const cls = p.decision ? "flag" : "noflag";
    const verb = p.decision ? "FLAG for intervention" : "no intervention";
    out.innerHTML = `Readmission probability <b>${{(p.probability*100).toFixed(1)}}%</b> ` +
      `→ <span class="${{cls}}">${{verb}}</span> (threshold ${{p.threshold.toFixed(3)}})`;
  }} catch (e) {{ out.textContent = "Error: " + e; }}
}}
</script>
</body>
</html>"""
