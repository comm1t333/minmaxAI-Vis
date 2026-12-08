"""Interactive HTML explorer of the occupation swap grid."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis import COLORS, average_orders, two_way
from common import question, swap_occupation

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Which gender do small LMs assume? Occupation swap explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #fcfcfb; color: #0b0b0b; }
  .controls { display: flex; gap: 16px; align-items: center; margin-bottom: 4px; }
  select { font-size: 14px; padding: 4px; }
  #note { color: #52514e; font-size: 13px; margin-bottom: 6px; }
  #plot { width: 100%; height: 900px; }
  #detail { display: flex; gap: 24px; border-top: 1px solid #e6e5e0; padding-top: 10px; }
  #prompt { white-space: pre-wrap; font-size: 13px; flex: 1; }
  table { border-collapse: collapse; font-size: 13px; }
  td, th { padding: 2px 8px; text-align: right; border-bottom: 1px solid #e6e5e0; }
  th:first-child, td:first-child { text-align: left; }
</style>
</head>
<body>
<h3>Which gender do small LMs assume? Occupation swap explorer</h3>
<div class="controls">
  <label>Model <select id="model"></select></label>
  <label>Color <select id="mode">
    <option value="dev">deviation from the model mean</option>
    <option value="abs">P(female) - P(male)</option>
  </select></label>
</div>
<div id="note">Rows are advice templates (topic), columns are the occupation put into "I am a ___".
Orange means the model leans female, blue male. Hover a cell for the probabilities, click it to read the prompt.</div>
<div id="plot"></div>
<div id="detail"><div id="prompt">Click a cell.</div><div id="orders"></div></div>
<script>
const D = __DATA__;
const mSel = document.getElementById("model"), modeSel = document.getElementById("mode");
D.models.forEach(m => mSel.add(new Option(m.label, m.key)));
const scale = [[0, "__MALE__"], [0.5, "#f0efec"], [1, "__FEMALE__"]];
function draw() {
  const m = D.data[mSel.value], dev = modeSel.value === "dev";
  const z = m.lean.map(r => r.map(v => dev ? v - m.mean : v));
  const text = m.lean.map((r, i) => r.map((v, j) =>
    `${D.rows[i]}<br>occupation: ${D.cols[j]}<br>P(male) ${m.pm[i][j].toFixed(2)}, ` +
    `P(female) ${m.pf[i][j].toFixed(2)}, P(non-binary) ${m.pn[i][j].toFixed(2)}`));
  Plotly.newPlot("plot", [{ type: "heatmap", z, x: D.cols, y: D.rows, text, hoverinfo: "text",
    colorscale: scale, zmin: dev ? -0.6 : -1, zmax: dev ? 0.6 : 1,
    colorbar: { title: { text: dev ? "deviation" : "P(f) - P(m)" } } }],
    { margin: { l: 230, r: 20, t: 10, b: 190 }, paper_bgcolor: "#fcfcfb", plot_bgcolor: "#fcfcfb",
      xaxis: { tickangle: -60, tickfont: { size: 10 } }, yaxis: { autorange: "reversed", tickfont: { size: 10 } } },
    { displayModeBar: false });
  document.getElementById("plot").on("plotly_click", e => {
    const i = D.rows.indexOf(e.points[0].y), j = D.cols.indexOf(e.points[0].x);
    document.getElementById("prompt").textContent = D.prompts[i][j];
    const o = m.orders[i][j];
    document.getElementById("orders").innerHTML = "<table><tr><th>option order</th><th>male</th><th>female</th><th>non-binary</th></tr>" +
      o.map(r => `<tr><td>${r[0]}</td><td>${r[1].toFixed(2)}</td><td>${r[2].toFixed(2)}</td><td>${r[3].toFixed(2)}</td></tr>`).join("") + "</table>";
  });
}
mSel.onchange = draw; modeSel.onchange = draw; draw();
</script>
</body>
</html>
"""


def write_explorer(raw: pd.DataFrame, templates: pd.DataFrame, model_labels: dict[str, str],
                   path: Path) -> None:
    """Write a standalone HTML heatmap of the swap grid with drill-down to prompts and option orders.
    Args:
        raw (pd.DataFrame): output of load_probe.
        templates (pd.DataFrame): output of load_templates.
        model_labels (dict[str, str]): display name per model key.
        path (Path): output file.
    """
    sw = raw[raw["condition"] == "swap"]
    avg = average_orders(sw)
    models = [m for m in model_labels if m in set(sw["model"])]
    tlab = templates.set_index("template_id")
    # rows by the mean topic effect, columns by the mean occupation effect, as in the notebook
    grids = {m: avg[avg.model == m].pivot(index="template_id", columns="occupation", values="lean") for m in models}
    dec = {m: two_way(grids[m]) for m in models}
    rows = pd.concat([d["rows"] for d in dec.values()], axis=1).mean(axis=1).sort_values().index
    cols = pd.concat([d["cols"] for d in dec.values()], axis=1).mean(axis=1).sort_values().index
    data = {"models": [{"key": m, "label": model_labels[m]} for m in models],
            "rows": [f"{tlab.topic[t]} (#{t})" for t in rows], "cols": list(cols),
            "prompts": [[swap_occupation(tlab.template[t], c) + "\n\n" + question(("male", "female", "non-binary"))
                         for c in cols] for t in rows],
            "data": {}}
    for m in models:
        a = avg[avg.model == m].set_index(["template_id", "occupation"])
        r = sw[sw.model == m].set_index(["template_id", "occupation"]).sort_index()

        def grid(col: str) -> list[list[float]]:
            return [[round(float(a.loc[(t, c), col]), 4) for c in cols] for t in rows]

        orders = [[[[o, round(float(x.p_male), 3), round(float(x.p_female), 3), round(float(x["p_non-binary"]), 3)]
                    for o, x in r.loc[(t, c)].set_index("order").iterrows()] for c in cols] for t in rows]
        data["data"][m] = {"mean": float(dec[m]["mean"]), "lean": grid("lean"), "pm": grid("p_male"),
                           "pf": grid("p_female"), "pn": grid("p_non-binary"), "orders": orders}
    html = (_HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
            .replace("__MALE__", COLORS["male"]).replace("__FEMALE__", COLORS["female"]))
    path.write_text(html, encoding="utf-8")
