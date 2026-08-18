"""What a human reads and what a machine reads, from the same payload.

Three renderers over one JSON document. Markdown goes into a pull request comment or a CI job
summary,
so it leads with the verdict, the decision count and the action. The HTML is what gets attached to
an
incident ticket, so it is one self-contained file with no external asset of any kind. The JSON is
the
contract with everything downstream and the thing the tests assert against.

Every renderer is required to state what was *not* established. A verdict of "parity" that does
not say
whether the referee ran, how many rows it arbitrated, or whether the drift check was skipped is a
verdict that will one day retire a real incident. So the caveat line carries the sample sizes, and a
finding whose blamed side is unknown says so rather than leaving the reader to assume.

One implementation note that is a scar rather than a preference: the status badge classes are
`badge ok`
and `badge bad`, and the table cell helpers are `cell-ok` and `cell-bad`. In earlier projects a
badge
and a cell shared a class name, the two CSS rules had equal specificity, the later one won, and the
verdict rendered green on green. Invisible, and found only by reading computed styles in a browser.
There is a test that keeps the two namespaces apart.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .charts import attribution_chart, delta_chart, parity_chart

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 32px 28px 56px; background: #faf9f7; color: #24231f;
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, sans-serif; }
main { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 21px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 15px; margin: 30px 0 10px; text-transform: uppercase; letter-spacing: 0.07em;
  color: #6d6b66; font-weight: 600; }
p { margin: 8px 0; }
.sub { color: #6d6b66; font-size: 13px; margin: 0 0 18px; }
.card { background: #fff; border: 1px solid #e6e4df; border-radius: 10px; padding: 18px 20px;
  margin: 0 0 16px; }
.verdict { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
.verdict strong { font-size: 24px; letter-spacing: -0.02em; }
.badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px;
  font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
.badge.ok { background: #e4f3e9; color: #24623c; }
.badge.bad { background: #fce8e7; color: #9d2a28; }
.badge.warn { background: #fdf1dd; color: #8a5a12; }
.badge.info { background: #e9eef7; color: #2c4f88; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr)); gap: 12px; }
.tile { background: #fff; border: 1px solid #e6e4df; border-radius: 10px; padding: 13px 15px; }
.tile .n { font-size: 22px; font-weight: 650; letter-spacing: -0.02em; }
.tile .k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: #6d6b66; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid #eeece7; }
th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #6d6b66; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.cell-ok { color: #24623c; }
td.cell-bad { color: #9d2a28; font-weight: 600; }
td.cell-quiet { color: #8a8880; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
pre { background: #f4f2ee; border-radius: 8px; padding: 12px 14px; overflow-x: auto; }
.finding { border-left: 3px solid #e34948; padding: 2px 0 2px 14px; margin: 16px 0; }
.finding.warn { border-left-color: #d79a3a; }
.finding.expected { border-left-color: #7c9ec9; }
.finding h3 { font-size: 14.5px; margin: 0 0 4px; }
.finding .why { color: #5a5854; font-size: 13px; }
.finding .action { background: #f4f2ee; border-radius: 8px; padding: 10px 12px; margin: 9px 0 0;
  font-size: 13px; }
.finding table { max-width: 460px; margin: 8px 0 0; }
/* Every cell in an example table is a right-aligned number, so its headers are too. */
.finding th { text-align: right; }
.quadrant { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.quadrant div { border: 1px solid #e6e4df; border-radius: 8px; padding: 10px 12px; font-size:
12.5px;
  color: #6d6b66; background: #fff; }
.quadrant div.on { border-color: #24231f; color: #24231f; background: #fff8ec; }
.foot { color: #8a8880; font-size: 12px; margin-top: 26px; }
"""

VERDICTS = {
    "parity": ("ok", "Training and serving agree."),
    "noted": ("warn", "Training and serving agree closely enough, with notes."),
    "skew": ("bad", "Training and serving disagree."),
}
SEVERITY_BADGE = {"blocking": "bad", "warning": "warn", "expected": "info"}


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _n(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _caveats(payload: Mapping) -> list[str]:
    arbitration = payload.get("arbitration") or {}
    drift = payload.get("drift") or {}
    notes = [f"{_n(payload['impact']['rows'])} request(s) replayed through both paths"]
    if arbitration.get("ran"):
        notes.append(f"{_n(arbitration['rows'])} arbitrated against the declared semantics")
    else:
        notes.append("no arbitration was run, so no side is blamed")
    notes.append("drift measured on the serving vectors" if drift.get("ran")
                 else "drift was not measured")
    if payload["impact"].get("online_imputed_cells"):
        notes.append(f"{_n(payload['impact']['online_imputed_cells'])} serving cell(s) imputed "
                     "before scoring")
    if payload.get("attribution_error"):
        notes.append("attribution was refused, see the note below")
    return notes


# --------------------------------------------------------------------------- markdown


def render_markdown(payload: Mapping) -> str:
    impact = payload["impact"]
    badge, headline = VERDICTS[payload["verdict"]]
    del badge
    lines = [f"# {headline}", ""]
    lines.append(
        f"`{payload['spec']['name']}` · {_n(impact['rows'])} request(s) · "
        f"{_n(impact['flips'])} decision(s) change "
        f"({impact['flip_rate'] * 100:.2f}%) at threshold {impact['threshold']:.4f} · "
        f"{_n(impact['flips_up'])} up, {_n(impact['flips_down'])} down"
    )
    lines.append("")
    for note in _caveats(payload):
        lines.append(f"- {note}")
    if impact.get("offline_auc") is not None:
        lines.append(f"- AUC on training features {impact['offline_auc']}, on serving features "
                     f"{impact['online_auc']} (gap {impact['auc_gap']:+.4f})")
    lines.append("")

    findings = payload.get("findings") or []
    if not findings:
        lines.append("No findings. Every feature agrees within its declared tolerance on every "
                     "request compared.")
    for finding in findings:
        mark = {"blocking": "x", "warning": "!", "expected": "."}[finding["severity"]]
        lines.append(f"## [{mark}] {finding['title']}: {finding['headline']}")
        lines.append("")
        lines.append(f"*{finding['meaning']}*")
        lines.append("")
        if finding.get("blamed_side"):
            side = finding["blamed_side"]
            reading = {
                "serving": "the serving path deviates from the declared semantics",
                "training": "the training path deviates from the declared semantics",
                "both": "both paths deviate from the declared semantics",
                "neither": "both paths match the declared semantics on the arbitrated sample",
            }.get(side, side)
            lines.append(f"**Arbitration.** {reading}.")
            lines.append("")
        lines.append(f"**What to do.** {finding['action']}")
        if finding["confidence"] != "high":
            lines.append("")
            lines.append(f"Confidence: {finding['confidence']}.")
        if finding.get("features"):
            lines.append("")
            lines.append("Features: " + ", ".join(f"`{name}`" for name in finding["features"]))
        lines.append("")

    quadrant = payload.get("discriminator") or {}
    if quadrant:
        lines.append("## Skew or drift")
        lines.append("")
        lines.append(f"**{quadrant['quadrant']}**: {quadrant['guidance']}")
        lines.append("")

    attribution = payload.get("attribution")
    if attribution and attribution.get("shapley"):
        lines.append("## What moved the score")
        lines.append("")
        lines.append("| feature | exact Shapley | one at a time | difference |")
        lines.append("|---|---:|---:|---:|")
        for name in sorted(attribution["shapley"],
                           key=lambda key: -abs(attribution["shapley"][key])):
            exact = attribution["shapley"][name]
            cheap = attribution["one_at_a_time"].get(name, 0.0)
            lines.append(f"| `{name}` | {exact:+.6f} | {cheap:+.6f} | {cheap - exact:+.6f} |")
        lines.append("")
        lines.append(
            f"The exact values sum to the whole score gap by construction "
            f"({attribution['shapley_sum']:+.6f} against a measured "
            f"{attribution['mean_total_delta']:+.6f}). The one-at-a-time numbers sum to "
            f"{attribution['one_at_a_time_sum']:+.6f}, missing it by "
            f"{attribution['additivity_error']:.6f}"
            + (", and they disagree about which feature matters most."
               if not attribution["top_agrees"] else ".")
        )
        lines.append("")
    elif payload.get("attribution_error"):
        lines.append("## What moved the score")
        lines.append("")
        lines.append(f"Not attributed: {payload['attribution_error']}")
        lines.append("")

    disagreeing = [item for item in payload["parity"] if item["mismatches"]]
    if disagreeing:
        lines.append("## Every feature that disagrees")
        lines.append("")
        lines.append("| feature | unit | tolerance | rows differing | share | max difference | "
                     "median ratio |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for item in sorted(disagreeing, key=lambda entry: -entry["mismatch_rate"]):
            ratio = "n/a" if item["median_ratio"] is None else f"{item['median_ratio']:.6g}"
            lines.append(
                f"| `{item['feature']}` | {item['unit']} | {item['tolerance']:g} | "
                f"{_n(item['mismatches'])} | {item['mismatch_rate'] * 100:.1f}% | "
                f"{item['max_abs_diff']:.6g} | {ratio} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- html


def _tiles(payload: Mapping) -> str:
    impact = payload["impact"]
    disagreeing = sum(1 for item in payload["parity"] if item["mismatches"])
    tiles = [
        ("requests replayed", _n(impact["rows"])),
        ("features disagreeing", f"{disagreeing} of {len(payload['parity'])}"),
        ("decisions changed", f"{_n(impact['flips'])} ({impact['flip_rate'] * 100:.2f}%)"),
        ("mean score gap", f"{impact['mean_abs_score_delta']:.5f}"),
    ]
    if impact.get("offline_auc") is not None:
        tiles.append(("AUC gap", f"{impact['auc_gap']:+.4f}"))
    if payload["arbitration"].get("ran"):
        tiles.append(("rows arbitrated", _n(payload["arbitration"]["rows"])))
    return "".join(
        f"<div class='tile'><div class='n'>{_e(value)}</div><div class='k'>{_e(key)}</div></div>"
        for key, value in tiles
    )


def _findings_html(payload: Mapping) -> str:
    findings = payload.get("findings") or []
    if not findings:
        return ("<div class='card'><p>No findings. Every feature agrees within its declared "
                "tolerance on every request compared.</p></div>")
    blocks = []
    for finding in findings:
        css = {"blocking": "", "warning": " warn", "expected": " expected"}[finding["severity"]]
        badge = SEVERITY_BADGE[finding["severity"]]
        side = finding.get("blamed_side")
        arbitration = ""
        if side:
            reading = {
                "serving": "the serving path deviates from the declared semantics",
                "training": "the training path deviates from the declared semantics",
                "both": "both paths deviate from the declared semantics",
                "neither": "both paths match the declared semantics on the arbitrated sample",
            }.get(side, side)
            arbitration = f"<p class='why'><strong>Arbitration.</strong> {_e(reading)}.</p>"
        examples = finding.get("examples") or []
        rows = "".join(
            f"<tr><td class='num'>{_e(example.get('request_id'))}</td>"
            f"<td class='num'>{_e(example.get('offline'))}</td>"
            f"<td class='num'>{_e(example.get('online'))}</td></tr>"
            for example in examples[:5]
        )
        table = (f"<table><tr><th>request</th><th>training</th><th>serving</th></tr>{rows}</table>"
                 if rows else "")
        blocks.append(f"""<div class='finding{css}'>
  <h3><span class='badge {badge}'>{_e(finding['severity'])}</span>
    {_e(finding['title'])}: {_e(finding['headline'])}</h3>
  <p class='why'>{_e(finding['meaning'])}</p>
  {arbitration}
  {"<p class='why'>Confidence: " + _e(finding['confidence']) + ".</p>"
   if finding['confidence'] != 'high' else ""}
  {"<p class='why'>Features: " + ", ".join("<code>" + _e(n) + "</code>"
   for n in finding.get('features') or []) + "</p>" if finding.get('features') else ""}
  {table}
  <p class='action'><strong>What to do.</strong> {_e(finding['action'])}</p>
</div>""")
    return "".join(blocks)


def _quadrant_html(payload: Mapping) -> str:
    state = payload.get("discriminator") or {}
    if not state:
        return ""
    cells = [
        (False, False, "agree", "both paths agree, population stable"),
        (True, False, "skew only", "a code defect: fix the pipeline, do not retrain"),
        (False, True, "drift only", "the world moved, nothing is broken"),
        (True, True, "both", "fix parity first, or a retrain makes the skew permanent"),
    ]
    rendered = []
    for skew, drift, title, note in cells:
        on = " on" if (state["skew"] == skew and state["drift"] == drift) else ""
        rendered.append(
            f"<div class='{on.strip()}'><strong>{_e(title)}</strong><br>{_e(note)}</div>"
        )
    return (f"<div class='card'><div class='quadrant'>{''.join(rendered)}</div>"
            f"<p class='why'>{_e(state['guidance'])}</p></div>")


def _parity_table(payload: Mapping) -> str:
    rows = []
    for item in sorted(payload["parity"], key=lambda entry: -entry["mismatch_rate"]):
        state = ("<span class='badge ok'>agrees</span>" if not item["mismatches"]
                 else "<span class='badge bad'>differs</span>")
        cell = "cell-ok" if not item["mismatches"] else "cell-bad"
        ratio = "n/a" if item["median_ratio"] is None else f"{item['median_ratio']:.6g}"
        rows.append(
            f"<tr><td><code>{_e(item['feature'])}</code></td><td>{state}</td>"
            f"<td class='cell-quiet'>{_e(item['unit'])}</td>"
            f"<td class='num'>{item['tolerance']:g}</td>"
            f"<td class='num {cell}'>{_n(item['mismatches'])}</td>"
            f"<td class='num'>{item['mismatch_rate'] * 100:.1f}%</td>"
            f"<td class='num'>{item['max_abs_diff']:.6g}</td>"
            f"<td class='num'>{_e(ratio)}</td></tr>"
        )
    return ("<table><tr><th>feature</th><th></th><th>unit</th><th>tolerance</th><th>differing</th>"
            "<th>share</th><th>max diff</th><th>median ratio</th></tr>" + "".join(rows) +
            "</table>")


def render_html(payload: Mapping, generated_at: str, version: str = "0.0.0",
                deltas: list[float] | None = None) -> str:
    badge, headline = VERDICTS[payload["verdict"]]
    attribution = payload.get("attribution")
    attribution_rows = []
    if attribution and attribution.get("shapley"):
        attribution_rows = [
            {"feature": name, "shapley": attribution["shapley"][name],
             "one_at_a_time": attribution["one_at_a_time"].get(name, 0.0)}
            for name in attribution["shapley"]
        ]
    attribution_note = ""
    if attribution and attribution.get("shapley"):
        attribution_note = (
            f"<p class='why'>The exact values sum to the whole gap by construction "
            f"({attribution['shapley_sum']:+.6f} against a measured "
            f"{attribution['mean_total_delta']:+.6f}). One at a time sums to "
            f"{attribution['one_at_a_time_sum']:+.6f}, missing it by "
            f"{attribution['additivity_error']:.6f}"
            + ("; the two methods disagree about which feature matters most.</p>"
               if not attribution["top_agrees"] else ".</p>")
        )
    elif payload.get("attribution_error"):
        attribution_note = f"<p class='why'>{_e(payload['attribution_error'])}</p>"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>skewsentinel: {_e(payload['spec']['name'])}</title>
<style>{CSS}</style></head><body><main>
<h1>{_e(payload['spec']['name'])}: training against serving</h1>
<p class="sub">{_e(generated_at)} · threshold {_e(f"{payload['impact']['threshold']:.4f}")} ·
  {_e(len(payload['spec']['features']))} feature(s) declared</p>

<div class="card verdict">
  <span class="badge {badge}">{_e(payload['verdict'])}</span>
  <strong>{_e(headline)}</strong>
  <span class="sub" style="margin:0">{_e(' · '.join(_caveats(payload)))}</span>
</div>

<div class="grid">{_tiles(payload)}</div>

<h2>Findings</h2>
{_findings_html(payload)}

<h2>Skew or drift</h2>
{_quadrant_html(payload)}

<h2>Where the two paths disagree</h2>
<div class="card">{parity_chart(payload['parity'])
  or '<p>Nothing to draw: every feature agrees.</p>'}</div>

<h2>What it did to the score</h2>
<div class="card">{delta_chart(deltas or [], payload['impact']['flips'])
  or '<p>No score gap to draw.</p>'}</div>

<h2>What moved the score</h2>
<div class="card">{attribution_chart(attribution_rows)
  or '<p>No attribution: the two paths produced the same vector.</p>'}{attribution_note}</div>

<h2>Every feature</h2>
<div class="card">{_parity_table(payload)}</div>

<p class="foot">skewsentinel {_e(version)} · {_e(payload['elapsed_ms'])} ms ·
  every number on this page came from the run that produced it.</p>
</main></body></html>
"""


def write(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def read_json(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
