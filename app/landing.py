"""Self-contained landing page for the API root.

Server-renders the live model metadata (so it works offline / without a CDN)
and provides a guided, plain-language "try a prediction" experience: validated
inputs (never below zero), one-click example patients, a live call to
``/predict``, and a result explained for a non-technical reader.
"""

from __future__ import annotations

from ml_project.artifacts import LoadedArtifacts


def render_landing(bundle: LoadedArtifacts | None) -> str:
    """Return the HTML for ``GET /``."""
    if bundle is None:
        return (
            "<html><body style='font-family:system-ui;padding:2rem'>"
            "<h1>Hospital Readmission Risk</h1>"
            "<p style='color:#b00'>Model artifacts not loaded. Run "
            "<code>python -m ml_project.train</code> first.</p></body></html>"
        )

    m = bundle.metadata
    tm = m.get("test_metrics", {})
    version = m.get("model_version", "unknown")
    prod = m.get("production_model", "unknown")
    thr = bundle.threshold
    thr_pct = f"{thr * 100:.1f}%"
    base = float(m.get("train_base_rate", 0.0))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Hospital Readmission Risk</title>
<style>
  :root {{
    --bg:#0b1120; --panel:#151e2e; --panel2:#1c2740; --ink:#e6edf6; --mut:#9fb0c5;
    --line:#27344b; --accent:#5eb1ff; --ok:#2ecc71; --okbg:#0c2a1a; --okline:#1c5436;
    --warn:#ffb454; --warnbg:#2b1d09; --warnline:#5a3c11; --err:#ff6b6b;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
          font-family:system-ui,"Segoe UI",Roboto,sans-serif; line-height:1.55; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:2rem 1.25rem 4rem; }}
  h1 {{ font-size:1.7rem; margin:0 0 .2rem; }}
  h2 {{ font-size:1.15rem; margin:0 0 .9rem; font-weight:600; }}
  .sub {{ color:var(--mut); margin:0 0 1.2rem; max-width:64ch; }}
  .badge {{ display:inline-flex; gap:.5rem; align-items:center; background:var(--okbg);
            color:var(--ok); border:1px solid var(--okline); padding:.4rem .75rem;
            border-radius:999px; font-size:.82rem; }}
  .dot {{ width:.55rem; height:.55rem; border-radius:50%; background:var(--ok); }}
  .grid {{ display:grid; gap:.75rem; }}
  .stats {{ grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); margin:1.25rem 0; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:1.1rem 1.25rem; }}
  .stat .k {{ color:var(--mut); font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; }}
  .stat .v {{ font-size:1.55rem; font-weight:700; margin-top:.2rem; }}
  .stat .h {{ color:var(--mut); font-size:.72rem; margin-top:.25rem; }}
  .cols {{ display:grid; grid-template-columns:1.4fr 1fr; gap:1rem; align-items:start; }}
  @media (max-width:760px) {{ .cols {{ grid-template-columns:1fr; }} }}
  .field {{ margin-bottom:.7rem; }}
  label {{ font-size:.82rem; color:var(--ink); display:block; margin-bottom:.15rem; font-weight:600; }}
  .hint {{ font-size:.72rem; color:var(--mut); margin-bottom:.3rem; }}
  input {{ width:100%; padding:.55rem .6rem; border-radius:9px; border:1px solid var(--line);
           background:#0a1322; color:var(--ink); font-size:.95rem; }}
  input:focus {{ outline:2px solid var(--accent); outline-offset:0; border-color:var(--accent); }}
  .form-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:.4rem .9rem; }}
  @media (max-width:520px) {{ .form-grid {{ grid-template-columns:1fr; }} }}
  .presets {{ display:flex; gap:.5rem; flex-wrap:wrap; margin:.2rem 0 1rem; }}
  .preset {{ background:var(--panel2); color:var(--ink); border:1px solid var(--line);
             padding:.4rem .7rem; border-radius:999px; font-size:.8rem; cursor:pointer; }}
  .preset:hover {{ border-color:var(--accent); }}
  button.go {{ width:100%; background:var(--accent); color:#04233f; border:0; padding:.7rem 1.1rem;
               border-radius:10px; font-weight:700; font-size:1rem; cursor:pointer; }}
  button.go:disabled {{ opacity:.6; cursor:wait; }}
  .result {{ margin-top:1rem; border-radius:14px; padding:1.1rem 1.25rem; border:1px solid var(--line);
             background:var(--panel2); display:none; }}
  .result.show {{ display:block; }}
  .result.flag {{ background:var(--warnbg); border-color:var(--warnline); }}
  .result.noflag {{ background:var(--okbg); border-color:var(--okline); }}
  .prob {{ font-size:2.4rem; font-weight:800; line-height:1; }}
  .verdict {{ font-weight:700; font-size:1.05rem; margin:.35rem 0 .2rem; }}
  .verdict.flag {{ color:var(--warn); }} .verdict.noflag {{ color:var(--ok); }}
  .explain {{ color:var(--mut); font-size:.9rem; }}
  .err {{ color:var(--err); }}
  .legend dt {{ font-weight:700; margin-top:.6rem; }}
  .legend dd {{ margin:0 0 .1rem; color:var(--mut); font-size:.9rem; }}
  table.ex {{ width:100%; border-collapse:collapse; font-size:.85rem; margin-top:.4rem; }}
  table.ex th, table.ex td {{ text-align:left; padding:.4rem .5rem; border-bottom:1px solid var(--line); }}
  table.ex th {{ color:var(--mut); font-weight:600; }}
  .pill {{ padding:.1rem .5rem; border-radius:999px; font-size:.78rem; font-weight:700; }}
  .pill.flag {{ background:var(--warnbg); color:var(--warn); }}
  .pill.noflag {{ background:var(--okbg); color:var(--ok); }}
  a {{ color:var(--accent); }}
  code {{ background:#0a1322; padding:.08rem .35rem; border-radius:6px; }}
  footer {{ color:var(--mut); font-size:.8rem; margin-top:2rem; border-top:1px solid var(--line); padding-top:1rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Hospital readmission risk</h1>
  <p class="sub">Estimates the chance a discharged diabetic patient is readmitted within
     30&nbsp;days, and recommends whether the care team should follow up. A decision-support
     tool — not a diagnosis.</p>
  <span class="badge"><span class="dot"></span> Model online — <code>{version}</code>
     &nbsp;·&nbsp; {prod}</span>

  <div class="grid stats">
    <div class="card stat"><div class="k">Catches</div><div class="v">{tm.get("recall",0)*100:.0f}%</div>
      <div class="h">of true readmissions (recall)</div></div>
    <div class="card stat"><div class="k">Action cutoff</div><div class="v">{thr_pct}</div>
      <div class="h">flag if risk is above this</div></div>
    <div class="card stat"><div class="k">PR-AUC</div><div class="v">{tm.get("pr_auc",0):.3f}</div>
      <div class="h">vs. {base*100:.0f}% base rate</div></div>
    <div class="card stat"><div class="k">ROC-AUC</div><div class="v">{tm.get("roc_auc",0):.3f}</div>
      <div class="h">ranking quality</div></div>
  </div>

  <div class="cols">
    <div class="card">
      <h2>Try a prediction</h2>
      <div class="presets">
        <span style="color:var(--mut);font-size:.8rem;align-self:center">Examples:</span>
        <button class="preset" data-ex="low">Low-risk patient</button>
        <button class="preset" data-ex="typical">Typical patient</button>
        <button class="preset" data-ex="high">High-risk patient</button>
      </div>
      <div class="form-grid">
        <div class="field"><label>Length of stay</label>
          <div class="hint">days in hospital this visit</div>
          <input id="time_in_hospital" type="number" min="0" step="1" value="8"/></div>
        <div class="field"><label>Prior inpatient visits</label>
          <div class="hint">hospital admissions in the past year (strongest signal)</div>
          <input id="number_inpatient" type="number" min="0" step="1" value="3"/></div>
        <div class="field"><label>Medications</label>
          <div class="hint">distinct medicines given this visit</div>
          <input id="num_medications" type="number" min="0" step="1" value="22"/></div>
        <div class="field"><label>Diagnoses</label>
          <div class="hint">number of conditions recorded</div>
          <input id="number_diagnoses" type="number" min="0" step="1" value="9"/></div>
        <div class="field"><label>Lab procedures</label>
          <div class="hint">lab tests run this visit</div>
          <input id="num_lab_procedures" type="number" min="0" step="1" value="55"/></div>
        <div class="field"><label>Emergency visits</label>
          <div class="hint">ER visits in the past year</div>
          <input id="number_emergency" type="number" min="0" step="1" value="2"/></div>
      </div>
      <button class="go" id="go">Estimate readmission risk</button>
      <div class="result" id="result" role="status" aria-live="polite"></div>
    </div>

    <div class="card legend">
      <h2>How to read the result</h2>
      <dl>
        <dt>Readmission probability</dt>
        <dd>The model's estimated chance (0–100%) this patient returns to the hospital within 30 days of going home.</dd>
        <dt>Action cutoff = {thr_pct}</dt>
        <dd>If the estimated risk is at or above {thr_pct}, the patient is <b>flagged</b>.</dd>
        <dt>“Flag for follow-up”</dt>
        <dd>Risk is above the cutoff → the care team should reach out: a check-in call, medication review, or an early appointment.</dd>
        <dt>“No extra action”</dt>
        <dd>Risk is below the cutoff → routine discharge is fine.</dd>
        <dt>Why {thr_pct} and not 50%?</dt>
        <dd>Missing a patient who comes back is far costlier than an unnecessary phone call, so we use a low cutoff to catch more at-risk patients — and accept some false alarms on purpose.</dd>
      </dl>
    </div>
  </div>

  <div class="card" style="margin-top:1rem">
    <h2>Example patients for reference</h2>
    <table class="ex">
      <tr><th>Patient</th><th>Stay</th><th>Prior inpatient</th><th>Meds</th><th>Typical result</th></tr>
      <tr><td>Low-risk</td><td>1 day</td><td>0</td><td>5</td><td><span class="pill noflag">no action · ~8%</span></td></tr>
      <tr><td>Typical</td><td>5 days</td><td>1</td><td>16</td><td><span class="pill flag">follow-up · ~12%</span></td></tr>
      <tr><td>High-risk</td><td>13 days</td><td>4</td><td>28</td><td><span class="pill flag">follow-up · ~21%</span></td></tr>
    </table>
    <p class="hint" style="margin-top:.6rem">Click an “Examples” button above to load one of these into the form, then estimate.</p>
  </div>

  <p style="margin-top:1rem">
    Developer endpoints: <a href="/docs">/docs (interactive API)</a> ·
    <a href="/metrics">/metrics (monitoring)</a> · <a href="/health">/health</a>
  </p>

  <footer>Gradient-boosted trees (isotonic-calibrated) · cost-based decision cutoff (a missed
    readmission is treated as ~10× costlier than an unnecessary follow-up) · the decision uses
    the calibrated {thr_pct} cutoff, never a naive 50%.</footer>
</div>

<script>
  var EXAMPLES = {{
    low:     {{ time_in_hospital:1,  number_inpatient:0, num_medications:5,  number_diagnoses:3, num_lab_procedures:8,  number_emergency:0 }},
    typical: {{ time_in_hospital:5,  number_inpatient:1, num_medications:16, number_diagnoses:7, num_lab_procedures:44, number_emergency:0 }},
    high:    {{ time_in_hospital:13, number_inpatient:4, num_medications:28, number_diagnoses:9, num_lab_procedures:70, number_emergency:3 }}
  }};
  var FIELDS = ["time_in_hospital","number_inpatient","num_medications",
                "number_diagnoses","num_lab_procedures","number_emergency"];

  function clampInputs() {{
    FIELDS.forEach(function(id) {{
      var el = document.getElementById(id);
      el.addEventListener("input", function() {{
        if (el.value !== "" && Number(el.value) < 0) el.value = 0;
      }});
    }});
  }}
  clampInputs();

  document.querySelectorAll(".preset").forEach(function(b) {{
    b.addEventListener("click", function() {{
      var ex = EXAMPLES[b.getAttribute("data-ex")];
      FIELDS.forEach(function(id) {{ document.getElementById(id).value = ex[id]; }});
    }});
  }});

  function val(id) {{ return Math.max(0, Math.round(Number(document.getElementById(id).value) || 0)); }}

  document.getElementById("go").addEventListener("click", async function() {{
    var btn = this, out = document.getElementById("result");
    var rec = {{ num_procedures:1, number_outpatient:0, insulin:"Up", diag_1:"428" }};
    FIELDS.forEach(function(id) {{ rec[id] = val(id); }});
    btn.disabled = true; btn.textContent = "Estimating…";
    out.className = "result show"; out.innerHTML = "Scoring the patient…";
    try {{
      var r = await fetch("/predict", {{
        method:"POST", headers:{{ "Content-Type":"application/json" }},
        body: JSON.stringify({{ records:[rec] }})
      }});
      if (!r.ok) throw new Error("API returned " + r.status);
      var d = await r.json();
      var p = d.predictions[0];
      var pct = (p.probability * 100).toFixed(1);
      var cut = (p.threshold * 100).toFixed(1);
      if (p.decision) {{
        out.className = "result show flag";
        out.innerHTML = '<div class="prob">' + pct + '%</div>' +
          '<div class="verdict flag">⚑ Flag for follow-up</div>' +
          '<div class="explain">Estimated readmission risk is <b>' + pct +
          '%</b>, above the <b>' + cut + '%</b> cutoff. Recommend a follow-up — ' +
          'a check-in call, medication review, or an early appointment.</div>';
      }} else {{
        out.className = "result show noflag";
        out.innerHTML = '<div class="prob">' + pct + '%</div>' +
          '<div class="verdict noflag">✓ No extra action needed</div>' +
          '<div class="explain">Estimated readmission risk is <b>' + pct +
          '%</b>, below the <b>' + cut + '%</b> cutoff. Routine discharge is fine.</div>';
      }}
    }} catch (e) {{
      out.className = "result show";
      out.innerHTML = '<span class="err">Could not score the patient: ' + e.message + '</span>';
    }} finally {{
      btn.disabled = false; btn.textContent = "Estimate readmission risk";
    }}
  }});
</script>
</body>
</html>"""
