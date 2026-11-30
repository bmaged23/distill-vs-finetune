"""Draw the animated flow diagrams of the README into docs/assets/. Needs only Python.

    python3 scripts/make_diagrams.py [OUT_DIR]

The SVGs are self-contained, play on GitHub, and stand still when the reader prefers reduced motion.
"""

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BG, PANEL, LINE, TEXT, MUTED = "#0f1419", "#171f29", "#2b3645", "#f0f3f6", "#9aa7b4"
BLUE, AQUA, ORANGE, VIOLET = "#338ced", "#00a888", "#e76624", "#9887ef"


def svg(width, height, label, body):
    css = f"""
text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }}
.flow {{ stroke-dasharray: 6 8; animation: flow 1.2s linear infinite; }}
@keyframes flow {{ to {{ stroke-dashoffset: -28; }} }}
.step rect {{ animation: step 6s ease-in-out infinite; animation-delay: inherit; }}
@keyframes step {{ 0%, 30%, 100% {{ stroke-width: 1.5; fill: {PANEL}; }} 12% {{ stroke-width: 3.5; fill: #223044; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; }} .dot {{ display: none; }} }}
"""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(label)}"><title>{escape(label)}</title><style>{css}</style>'
        f'<rect width="{width}" height="{height}" rx="14" fill="{BG}"/>{body}</svg>\n'
    )


def text(x, y, content, size=14, fill=TEXT, weight=400, anchor="middle"):
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
        f'text-anchor="{anchor}">{escape(content)}</text>'
    )


def box(x, y, width, height, title, note="", color=LINE, delay=0.0):
    """A box that lights up in its turn."""
    middle = x + width / 2
    inner = text(middle, y + (height / 2 - 3 if note else height / 2 + 5), title, 15, TEXT, 600)
    if note:
        inner += text(middle, y + height / 2 + 16, note, 12, MUTED)
    return (
        f'<g class="step" style="animation-delay:{delay:.1f}s"><rect x="{x}" y="{y}" width="{width}" '
        f'height="{height}" rx="10" fill="{PANEL}" stroke="{color}" stroke-width="1.5"/>{inner}</g>'
    )


def wire(start, end, color, delay=0.0, seconds=1.8):
    """A curved connector with flowing dashes and a dot travelling along it."""
    (x1, y1), (x2, y2) = start, end
    middle = (x1 + x2) / 2
    path = f"M{x1} {y1} C{middle:g} {y1} {middle:g} {y2} {x2} {y2}"
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.8" class="flow" opacity="0.8"/>'
        f'<circle r="4.5" fill="{color}" class="dot" opacity="0"><set attributeName="opacity" to="1" '
        f'begin="{delay}s"/><animateMotion dur="{seconds}s" begin="{delay}s" repeatCount="indefinite" '
        f'path="{path}"/></circle>'
    )


def training():
    body = text(32, 38, "Training: one student, two ways to learn", 19, TEXT, 700, "start")
    body += box(32, 196, 150, 70, "MASSIVE", "English + Arabic", BLUE)
    body += box(228, 196, 166, 70, "3,945 sentences", "same for all methods", BLUE, 0.6)
    body += wire((182, 231), (228, 231), BLUE, 0.0, 1.2)
    body += text(668, 66, "FINE-TUNING", 12, BLUE, 700, "start")
    body += box(444, 80, 180, 62, "Human labels", "written by people", BLUE, 1.2)
    body += box(668, 80, 260, 62, "Fine-tuned student", "learns the human answers", BLUE, 2.4)
    body += wire((394, 218), (444, 111), BLUE, 0.4)
    body += wire((624, 111), (668, 111), BLUE, 1.0, 1.2)
    body += text(668, 190, "DISTILLATION", 12, ORANGE, 700, "start")
    body += box(444, 268, 180, 76, "Teacher", "Qwen3.5-9B", ORANGE, 1.2)
    body += wire((394, 246), (444, 306), ORANGE, 0.4)
    students = [
        (204, "Text distillation", "learns the teacher's answers", ORANGE),
        (276, "Logit distillation", "learns its token probabilities", VIOLET),
        (348, "Combined distillation", "half probabilities, half answers", AQUA),
    ]
    for index, (y, title, note, color) in enumerate(students):
        body += box(668, y, 260, 62, title, note, color, 2.4 + index * 0.5)
        body += wire((624, 306), (668, y + 31), color, 1.0 + index * 0.4, 1.5)
    footer = "Every student is Qwen3.5-0.8B with the same LoRA settings and steps. Only the training target changes."
    body += text(32, 440, footer, 13, MUTED, 400, "start")
    label = (
        "Training flow. The same 3,945 sentences go two ways: fine-tuning learns from human labels; text, logit and "
        "combined distillation learn from the Qwen3.5-9B teacher."
    )
    return svg(960, 462, label, body)


def evaluation():
    body = text(32, 38, "Evaluation: the same tests for every method", 19, TEXT, 700, "start")
    models = [("Fine-tuned", BLUE), ("Text distilled", ORANGE), ("Logit distilled", VIOLET), ("Combined", AQUA)]
    for index, (name, color) in enumerate(models):
        y = 66 + index * 58
        body += box(32, y, 160, 44, name, "", color)
        body += wire((192, y + 22), (244, 175), color, index * 0.3, 1.6)
    stages = [
        (244, 156, "Dev set", "4,066 sentences", BLUE),
        (440, 168, "vLLM check", "repeats dev scores", VIOLET),
        (648, 140, "Test set", "5,948 sentences", AQUA),
        (828, 104, "Publish", "the winner", ORANGE),
    ]
    for index, (x, width, title, note, color) in enumerate(stages):
        body += box(x, 135, width, 80, title, note, color, 1.2 + index * 1.0)
        if index:
            previous = stages[index - 1]
            body += wire((previous[0] + previous[1], 175), (x, 175), color, 0.8 + index * 0.5, 1.1)
    footer = "Human labels are the reference. The test set is used only for the final score."
    body += text(32, 318, footer, 13, MUTED, 400, "start")
    label = (
        "Evaluation flow. Four trained students are scored on the dev set, checked again with vLLM, scored once on "
        "the test set, and the winner is published."
    )
    return svg(960, 340, label, body)


def pipeline():
    body = text(32, 38, "Every change is checked. Only version tags create a release.", 19, TEXT, 700, "start")
    body += box(32, 100, 190, 70, "Push or pull request", "or a version tag", BLUE)
    body += box(342, 62, 230, 60, "Lint and tests", "Ruff and pytest", AQUA, 1.2)
    body += box(342, 148, 230, 60, "Secret scan", "Gitleaks, full history", VIOLET, 1.2)
    body += box(692, 100, 236, 70, "GitHub release", "version tags only", ORANGE, 2.8)
    body += wire((222, 135), (342, 92), AQUA, 0.0) + wire((222, 135), (342, 178), VIOLET, 0.3)
    body += wire((572, 92), (692, 135), AQUA, 1.4) + wire((572, 178), (692, 135), VIOLET, 1.7)
    label = "CI/CD flow: lint, tests and a secret scan run on every change; a version tag then creates a release."
    return svg(960, 236, label, body)


def draw(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    diagrams = {"training-flow.svg": training(), "evaluation-flow.svg": evaluation(), "ci-cd-flow.svg": pipeline()}
    for name, content in diagrams.items():
        (out / name).write_text(content, encoding="utf-8")
    return sorted(diagrams)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "assets"
    print("wrote", ", ".join(draw(target)))
