"""Draws docs/figures/probe_by_layer.svg from the logged step 1 result.

    python scripts/figure_probe.py
"""

import json

from jlsql.config import ROOT

W, H, LEFT, RIGHT, TOP, BOTTOM = 720, 380, 52, 24, 78, 48
LOW, HIGH = -1.0, 4.0  # points


def main() -> None:
    result = json.loads((ROOT / "runs/20261228_probe_step1/run.json").read_text(encoding="utf-8"))["results"]
    more = result["not_part_of_the_decision"]
    gain = {int(k): 100 * v for k, v in more["best_gain_by_layer"].items()}
    luck, bar = 100 * max(more["best_gain_with_right_and_wrong_swapped_at_random"]), 100 * result["bar"]
    x = lambda layer: LEFT + (layer - 1) / (max(gain) - 1) * (W - LEFT - RIGHT)
    y = lambda points: TOP + (HIGH - points) / (HIGH - LOW) * (H - TOP - BOTTOM)
    text = lambda px, py, s, more="": f'<text x="{px:.1f}" y="{py:.1f}" {more}>{s}</text>'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           'font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="#666666">',
           "<title>Best probe gain at each layer, in points over the free signals</title>",
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           text(16, 28, "The probe's gain appears in the later layers but stays under the bar", 'font-size="16" font-weight="600" fill="#191919"'),
           text(16, 48, "Points gained over the free signals, best of four settings at each layer. 457 queries.")]
    for tick in range(int(LOW), int(HIGH) + 1):
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{"#9c9c9c" if tick == 0 else "#e6e6e6"}"/>')
        out.append(text(LEFT - 8, y(tick) + 4, f"{tick:+d}" if tick else "0", 'text-anchor="end"'))
    for level, name in ((bar, f"Bar, set in advance: {bar:.0f} points"), (luck, f"Best of 10 tries with scrambled labels: {luck:.1f}")):
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(level):.1f}" y2="{y(level):.1f}" stroke="#666666" stroke-width="1.5" stroke-dasharray="6 4"/>')
        out.append(text(LEFT + 6, y(level) + (-7 if level == bar else 16), name))
    points = " ".join(f"{x(k):.1f},{y(v):.1f}" for k, v in gain.items())
    out.append(f'<polyline points="{points}" fill="none" stroke="#257de0" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    best = max(gain, key=gain.get)
    out.append(f'<circle cx="{x(best):.1f}" cy="{y(gain[best]):.1f}" r="5" fill="#257de0" stroke="#ffffff" stroke-width="2"/>')
    out.append(text(x(best), y(gain[best]) - 12, f"Layer {best}: +{gain[best]:.1f}", 'text-anchor="middle" font-weight="600" fill="#191919"'))
    for layer in (1, 5, 10, 15, 20, max(gain)):
        out.append(text(x(layer), H - BOTTOM + 20, layer, 'text-anchor="middle"'))
    out.append(text((LEFT + W - RIGHT) / 2, H - 8, "Layer the probe reads", 'text-anchor="middle"'))
    path = ROOT / "docs/figures/probe_by_layer.svg"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join([*out, "</svg>"]) + "\n", encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    main()
