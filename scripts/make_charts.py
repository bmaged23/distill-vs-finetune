"""Draw the final test results as SVG charts for the README. Needs only Python.

python3 scripts/make_charts.py [results/comparison_test_seed1.json] [results/charts]
"""

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
METHODS = [("B", "Fine-tuning"), ("C-text", "Text distillation"), ("C-logit", "Logit distillation"),
           ("C-combined", "Combined distillation")]  # fmt: skip
PANELS = [("intent_accuracy", "Intent correct"), ("exact_match", "Full answer correct (intent and all details)")]
WIDTH, LEFT, RIGHT = 720, 180, 64
PLOT = WIDTH - LEFT - RIGHT
STYLE = """
  .surface { fill: #0f1419; }
  .title { fill: #f0f3f6; font-size: 17px; font-weight: 600; }
  .panel { fill: #f0f3f6; font-size: 13px; font-weight: 600; }
  .label, .value { fill: #f0f3f6; font-size: 12px; }
  .note, .tick { fill: #9aa7b4; font-size: 11px; }
  .grid { stroke: #222c38; stroke-width: 1; }
  .axis { stroke: #3a4757; stroke-width: 1; }
  .first { fill: #338ced; }
  .second { fill: #e76624; }
  .muted { fill: #566273; }
  .bar { transform-origin: 180px 0; animation: grow 1.1s cubic-bezier(0.2, 0.7, 0.2, 1) both; }
  .shown { animation: appear 0.4s ease-out both; }
  .sweep { animation: sweep 3.6s ease-in-out infinite backwards; }
  .lead { animation: grow 1.1s ease-out both, glow 2.8s ease-in-out 1.6s infinite; }
  @keyframes glow { 50% { opacity: 0.65; } }
  .whisker { stroke: #f0f3f6; stroke-width: 1.5; fill: none; }
  @keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
  @keyframes appear { from { opacity: 0; } to { opacity: 1; } }
  @keyframes sweep { 0% { transform: translateX(0); } 60%, 100% { transform: translateX(620px); } }
  @media (prefers-reduced-motion: reduce) { .bar, .shown, .lead { animation: none; } .sweep { display: none; } }
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
"""


def text(x, y, content, css, anchor="start"):
    return f'<text x="{x:g}" y="{y:g}" class="{css}" text-anchor="{anchor}">{escape(content)}</text>'


def bar(y, height, value, css, tooltip, delay=0.0, full=1.0):
    """A bar from the baseline with a rounded data end. `full` is the value at the right end of the axis."""
    end, radius = LEFT + PLOT * value / full, 4
    path = (f"M{LEFT},{y:g} H{end - radius:.1f} Q{end:.1f},{y:g} {end:.1f},{y + radius:g} "
            f"V{y + height - radius:g} Q{end:.1f},{y + height:g} {end - radius:.1f},{y + height:g} H{LEFT} Z")  # fmt: skip  # noqa: E501
    clip = f"c{y:g}"
    return (f'<g class="bar" style="animation-delay:{delay:.2f}s"><path d="{path}" class="{css}">'
            f"<title>{escape(tooltip)}</title></path>"
            f'<clipPath id="{clip}"><path d="{path}"/></clipPath><g clip-path="url(#{clip})" pointer-events="none">'
            f'<rect x="{LEFT - 70}" y="{y:g}" width="60" height="{height}" fill="url(#shine)" class="sweep" '
            f'style="animation-delay:{delay + 1.2:.2f}s"/></g></g>'
            f'<g class="shown" style="animation-delay:{delay + 0.8:.2f}s">'
            + text(end + 6, y + height / 2 + 4, f"{value:.1%}", "value") + "</g>")  # fmt: skip


def grid(top, bottom):
    parts = []
    for step in range(0, 101, 25):
        x = LEFT + PLOT * step / 100
        parts.append(
            f'<line x1="{x:g}" y1="{top}" x2="{x:g}" y2="{bottom}" class="{"axis" if step == 0 else "grid"}"/>'
        )
        parts.append(text(x, bottom + 14, f"{step}%", "tick", "middle"))
    return "".join(parts)


def chart(title, description, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
        f'role="img" aria-labelledby="t d"><title id="t">{escape(title)}</title><desc id="d">{escape(description)}'
        f'</desc><style>{STYLE}</style><defs><linearGradient id="shine"><stop offset="0" stop-color="#fff" '
        f'stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".4"/><stop offset="1" stop-color="#fff" '
        f'stop-opacity="0"/></linearGradient></defs><rect width="{WIDTH}" height="{height}" rx="14" class="surface"/>'
        + text(16, 28, title, "title")
        + body
        + "</svg>\n"
    )


def describe(runs, keys):
    return " ".join(
        f"{name}: " + ", ".join(f"{label.split(' (')[0].lower()} {runs[run]['all_rows'][lang][key]:.1%}{extra}"
                                for key, label, lang, extra in keys) + "."
        for run, name in METHODS
    )  # fmt: skip


def scores_chart(result):
    runs, parts, y = result["runs"], [], 52
    for key, label in PANELS:
        parts.append(text(16, y + 4, label, "panel"))
        top = y + 14
        parts.append(grid(top, top + 4 * 28 + 4))
        for index, (run, name) in enumerate(METHODS):
            row = top + 6 + index * 28
            value = runs[run]["all_rows"]["overall"][key]
            parts.append(text(LEFT - 10, row + 13, name, "label", "end"))
            parts.append(bar(row, 18, value, "first" if run == "B" else "muted", f"{name}: {value:.1%}", index * 0.15))
        y = top + 4 * 28 + 48
    note = f"MASSIVE test split, {result['rows']:,} English and Arabic sentences, one training run per method."
    parts.append(text(16, y - 2, note, "note"))
    keys = [(key, label, "overall", "") for key, label in PANELS]
    return chart("Fine-tuning beats distillation on the test set", describe(runs, keys), y + 12, "".join(parts))


def languages_chart(result):
    runs, parts, y = result["runs"], [], 76
    for x, css, name in ((16, "first", "English"), (100, "second", "Arabic")):
        parts.append(
            f'<rect x="{x}" y="42" width="12" height="12" rx="3" class="{css}"/>' + text(x + 18, 52, name, "label")
        )
    for key, label in PANELS:
        parts.append(text(16, y + 4, label, "panel"))
        top = y + 14
        parts.append(grid(top, top + 4 * 44 + 4))
        for index, (run, name) in enumerate(METHODS):
            row = top + 6 + index * 44
            parts.append(text(LEFT - 10, row + 21, name, "label", "end"))
            for offset, css, lang, language in ((0, "first", "en-US", "English"), (18, "second", "ar-SA", "Arabic")):
                value = runs[run]["all_rows"][lang][key]
                parts.append(bar(row + offset, 16, value, css, f"{name}, {language}: {value:.1%}", index * 0.15))
        y = top + 4 * 44 + 48
    parts.append(text(16, y - 2, "Arabic is harder than English for every method.", "note"))
    keys = [(key, label, lang, f" in {language}") for key, label in PANELS
            for lang, language in (("en-US", "English"), ("ar-SA", "Arabic"))]  # fmt: skip
    return chart("Test results by language", describe(runs, keys), y + 12, "".join(parts))


METHOD_NAMES = {
    "C-hard": "Chosen class",
    "C-soft": "Probabilities",
    "C-combined": "Both combined",
    "H-70": "70/30 hybrid",
}


def leads_chart(result, hybrid=None):
    """Distillation's lead over fine-tuning in accuracy points, with 95% intervals, for both image runs."""
    low_end, high_end = -0.5, 1.5

    def x(points):
        return LEFT + PLOT * (points - low_end) / (high_end - low_end)

    parts, summary = [], []
    for position, css, name in ((16, "muted", "First run"), (110, "first", "Mixed images")):
        parts.append(f'<rect x="{position}" y="42" width="12" height="12" rx="3" class="{css}"/>')
        parts.append(text(position + 18, 52, name, "label"))
    rows = ["C-hard", "C-soft", "C-combined"] + (["H-70"] if hybrid else [])
    top, step = 72, 50
    bottom = top + len(rows) * step
    for tick in (-0.5, 0.0, 0.5, 1.0, 1.5):
        css = "axis" if tick == 0 else "grid"
        parts.append(f'<line x1="{x(tick):g}" y1="{top}" x2="{x(tick):g}" y2="{bottom}" class="{css}"/>')
        parts.append(text(x(tick), bottom + 14, "0" if tick == 0 else f"{tick:+.1f}", "tick", "middle"))
    differences = result["differences_from_fine_tuning"]
    if hybrid:  # the hybrid was trained in the mixed-image setting only
        differences = {**differences, "mixed/H-70 minus mixed/B": hybrid["test_difference_from"]["B"]}
    for index, run in enumerate(rows):
        row = top + 6 + index * step
        parts.append(text(LEFT - 10, row + 22, METHOD_NAMES[run], "label", "end"))
        for offset, css, experiment, label in (
            (0, "muted", "first", "first run"),
            (20, "first", "mixed", "mixed images"),
        ):
            entry = differences.get(f"{experiment}/{run} minus {experiment}/B")
            if entry is None:  # say so: an empty space could be read as no lead
                parts.append(text(x(0) + 8, row + offset + 13, f"{label}: not run", "note"))
                summary.append(f"{run}, {label}: not run.")
                continue
            value, (low, high) = entry["points"], entry["interval_95"]
            y, delay = row + offset, index * 0.15 + offset / 100
            tip = f"{run}, {label}: {value:+.2f} points, 95% interval {low:+.2f} to {high:+.2f}"
            summary.append(tip + ".")
            left, width = min(x(0), x(value)), abs(x(value) - x(0))
            parts.append(
                f'<g class="lead" style="animation-delay:{delay:.2f}s;transform-origin:{x(0):g}px 0">'
                f'<rect x="{left:.1f}" y="{y}" width="{width:.1f}" height="18" rx="3" class="{css}">'
                f"<title>{escape(tip)}</title></rect></g>"
                f'<g class="shown" style="animation-delay:{delay + 0.8:.2f}s">'
                f'<path d="M{x(low):.1f},{y + 9} H{x(high):.1f} M{x(low):.1f},{y + 4} v10 M{x(high):.1f},{y + 4} v10" '
                f'class="whisker"/>' + text(x(high) + 8, y + 13, f"{value:+.2f}", "value") + "</g>"
            )
    note = (
        "Points of test accuracy above fine-tuning in the same setting. Lines: 95% intervals. One training per model."
    )
    parts.append(text(16, bottom + 36, note, "note"))
    title = "CIFAR-10: lead over fine-tuning on the test set"
    return chart(title, " ".join(summary), bottom + 50, "".join(parts))


def speech_chart(result):
    """Word error rates on the speech dev set; shorter bars are better."""
    full = 0.20
    rows = [
        ("Fine-tuning only", result["runs"]["B"]["best"]["word_error_rate"], "first"),
        ("70/30 hybrid", result["runs"]["H-70"]["best"]["word_error_rate"], "second"),
        ("Teacher (medium.en)", result["teacher_dev_word_error_rate"], "muted"),
    ]
    top, step = 52, 30
    bottom = top + len(rows) * step + 4
    parts = []
    for tick in range(0, 21, 5):
        x = LEFT + PLOT * tick / 100 / full
        css = "axis" if tick == 0 else "grid"
        parts.append(f'<line x1="{x:g}" y1="{top}" x2="{x:g}" y2="{bottom}" class="{css}"/>')
        parts.append(text(x, bottom + 14, f"{tick}%", "tick", "middle"))
    for index, (name, value, css) in enumerate(rows):
        y = top + 6 + index * step
        parts.append(text(LEFT - 10, y + 13, name, "label", "end"))
        parts.append(bar(y, 18, value, css, f"{name}: {value:.2%} word errors", index * 0.15, full))
    note = f"AMI meeting speech, {result['utterances']:,} dev utterances, one training each. Shorter is better."
    parts.append(text(16, bottom + 36, note, "note"))
    description = " ".join(f"{name}: {value:.2%} word error rate." for name, value, _ in rows)
    return chart("Speech to text: word errors (lower is better)", description, bottom + 50, "".join(parts))


def draw_speech(result_path, out_dir):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "speech_dev.svg").write_text(speech_chart(result), encoding="utf-8")
    return "speech_dev.svg"


def draw_leads(result_path, out_dir):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    hybrid_path = Path(result_path).with_name("results_hybrid.json")
    hybrid = json.loads(hybrid_path.read_text(encoding="utf-8")) if hybrid_path.exists() else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cifar_test_leads.svg").write_text(leads_chart(result, hybrid), encoding="utf-8")
    return "cifar_test_leads.svg"


def draw(result_path, out_dir):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    charts = {"test_scores.svg": scores_chart(result), "test_languages.svg": languages_chart(result)}
    for name, svg in charts.items():
        (out / name).write_text(svg, encoding="utf-8")
    return sorted(charts)


if __name__ == "__main__":
    args = sys.argv[1:]
    source = args[0] if args else ROOT / "results" / "comparison_test_seed1.json"
    target = args[1] if len(args) > 1 else ROOT / "results" / "charts"
    names = draw(source, target)
    if not args:
        names.append(draw_leads(ROOT / "cifar10-distillation" / "results_test.json", target))
        names.append(draw_speech(ROOT / "stt-distillation" / "results_dev.json", target))
    print("wrote", ", ".join(names))
