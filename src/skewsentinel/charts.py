"""Three pictures, drawn as inline SVG with no plotting library.

The report is one self-contained HTML file that has to survive being attached to a ticket, so an
inline
`<svg>` beats an image file, and hand-written SVG keeps the reporting path free of dependencies.

Each chart answers a question the tables answer slowly.

**Parity by feature** puts the mismatch rate of every feature on one axis. The shape is the
diagnosis:
one bar at 100% is a unit or a swap, three bars at the same height are a window, one bar at 2% is a
stale store, and a flat floor of tiny bars is a platform that rounds.

**The score delta** is a histogram with the threshold crossing marked. A wide symmetric spread that
never crosses the line and a narrow spread that sits right on it are the same summary statistic and
completely different incidents.

**Attribution** draws the exact Shapley value next to the cheap one-at-a-time number for each
feature.
When the two bars point in opposite directions, which happens in this repository, the picture
makes the
argument faster than the paragraph does.
"""

from __future__ import annotations

import html

WIDTH = 920
QUIET = "#7c7a75"
GRID = "#e4e3df"
SKEW = "#c9782f"
FLIP = "#e34948"
OK = "#3f8f5f"
EXACT = "#2a78d6"
CHEAP = "#8a6bbf"


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def parity_chart(parities: list[dict], limit: int = 12) -> str:
    """Mismatch rate per feature, worst first."""
    rows = [item for item in parities if item.get("rows")]
    if not rows:
        return ""
    ordered = sorted(rows, key=lambda item: -item["mismatch_rate"])[:limit]
    height = 34 * len(ordered) + 54
    left = 190
    plot = WIDTH - left - 90

    bars = []
    for index, item in enumerate(ordered):
        y = 38 + index * 34
        share = item["mismatch_rate"]
        length = max(1.0, share * plot)
        colour = SKEW if share > 0 else OK
        bars.append(
            f"<text x='{left - 10}' y='{y + 12}' font-size='12' fill='#24231f' "
            f"text-anchor='end'>{_escape(item['feature'])}</text>"
            f"<rect x='{left}' y='{y}' width='{length:.1f}' height='17' fill='{colour}' />"
            f"<text x='{left + length + 8:.1f}' y='{y + 13}' font-size='11' fill='{QUIET}'>"
            f"{share * 100:.1f}%</text>"
        )

    return f"""<svg viewBox="0 0 {WIDTH} {height}" width="100%" role="img"
  aria-label="Share of requests on which each feature disagrees">
  <text x="{left - 10}" y="20" font-size="11" fill="#52514e" text-anchor="end">feature</text>
  <text x="{left}" y="20" font-size="11" fill="#52514e">share of requests where the two paths
    disagree</text>
  <line x1="{left}" y1="30" x2="{left + plot}" y2="30" stroke="{GRID}" />
  {''.join(bars)}
</svg>"""


def delta_chart(deltas: list[float], threshold_crossings: int, bins: int = 41) -> str:
    """Histogram of the serving score minus the training score."""
    if not deltas:
        return ""
    low, high = min(deltas), max(deltas)
    if low == high:
        low, high = low - 1e-6, high + 1e-6
    span = high - low
    counts = [0] * bins
    for value in deltas:
        index = min(bins - 1, int((value - low) / span * bins))
        counts[index] += 1
    peak = max(counts) or 1

    height = 230
    left, right_pad, top, bottom = 54, 16, 30, 46
    plot_width = WIDTH - left - right_pad
    plot_height = height - top - bottom
    baseline = top + plot_height
    step = plot_width / bins

    bars = []
    for index, count in enumerate(counts):
        bar = (count / peak) * plot_height
        x = left + index * step
        centre = low + (index + 0.5) * span / bins
        colour = FLIP if abs(centre) > 0 else OK
        bars.append(
            f"<rect x='{x:.1f}' y='{baseline - bar:.1f}' width='{max(1.0, step - 1.2):.1f}' "
            f"height='{bar:.1f}' fill='{colour}' opacity='0.85' />"
        )
    zero_x = left + (0 - low) / span * plot_width

    return f"""<svg viewBox="0 0 {WIDTH} {height}" width="100%" role="img"
  aria-label="Distribution of the serving score minus the training score">
  <text x="{left}" y="18" font-size="11" fill="#52514e">serving score minus training score,
    {len(deltas)} request(s); {threshold_crossings} cross the decision threshold</text>
  <line x1="{left}" y1="{baseline}" x2="{left + plot_width}" y2="{baseline}" stroke="{GRID}" />
  <line x1="{zero_x:.1f}" y1="{top}" x2="{zero_x:.1f}" y2="{baseline}" stroke="#24231f"
    stroke-dasharray="3 3" opacity="0.5" />
  {''.join(bars)}
  <text x="{left}" y="{height - 24}" font-size="10.5" fill="{QUIET}">{low:+.4f}</text>
  <text x="{zero_x:.1f}" y="{height - 24}" font-size="10.5" fill="{QUIET}"
    text-anchor="middle">0</text>
  <text x="{left + plot_width}" y="{height - 24}" font-size="10.5" fill="{QUIET}"
    text-anchor="end">{high:+.4f}</text>
  <text x="{left}" y="{height - 8}" font-size="10.5" fill="{QUIET}">a wide spread that never crosses
    the line and a narrow one sitting on it are different incidents</text>
</svg>"""


def attribution_chart(rows: list[dict]) -> str:
    """Exact Shapley beside the cheap one-at-a-time number, per feature."""
    if not rows:
        return ""
    ordered = sorted(rows, key=lambda item: -abs(item["shapley"]))[:10]
    widest = max(max(abs(item["shapley"]), abs(item["one_at_a_time"])) for item in ordered) or 1e-9
    left = 210
    plot = WIDTH - left - 120
    centre = left + plot / 2
    height = 40 * len(ordered) + 60

    bars = []
    for index, item in enumerate(ordered):
        y = 44 + index * 40
        for offset, key, colour in ((0, "shapley", EXACT), (17, "one_at_a_time", CHEAP)):
            value = item[key]
            length = abs(value) / widest * (plot / 2)
            x = centre if value >= 0 else centre - length
            bars.append(
                f"<rect x='{x:.1f}' y='{y + offset}' width='{max(1.0, length):.1f}' height='15' "
                f"fill='{colour}' />"
            )
        bars.append(
            f"<text x='{left - 10}' y='{y + 22}' font-size='12' fill='#24231f' "
            f"text-anchor='end'>{_escape(item['feature'])}</text>"
            f"<text x='{left + plot + 10}' y='{y + 14}' font-size='10.5' fill='{EXACT}'>"
            f"{item['shapley']:+.4f}</text>"
            f"<text x='{left + plot + 10}' y='{y + 31}' font-size='10.5' fill='{CHEAP}'>"
            f"{item['one_at_a_time']:+.4f}</text>"
        )

    return f"""<svg viewBox="0 0 {WIDTH} {height}" width="100%" role="img"
  aria-label="Exact Shapley attribution against one-at-a-time attribution, per feature">
  <text x="{left}" y="20" font-size="11" fill="#52514e">contribution to the score gap:
    <tspan fill="{EXACT}">exact Shapley</tspan> against
    <tspan fill="{CHEAP}">one at a time</tspan></text>
  <line x1="{centre:.1f}" y1="30" x2="{centre:.1f}" y2="{height - 18}" stroke="{GRID}" />
  {''.join(bars)}
</svg>"""
