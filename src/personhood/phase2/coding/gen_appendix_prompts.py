"""Generate the paper's prompt appendix (complete prompt texts) from harness source.

Extracts every system-prompt component and decision prompt verbatim from the harness
modules (no hand-copying), wraps long single-paragraph clauses to 76 columns for
display (whitespace-only change), and writes an \\input-able .tex fragment of {prompt}
verbatim blocks.

The Qwen modules are used as the source because they carry the honest GIVE wording used
in every reported cell; their prompt text is character-identical to the GLM modules
(selfregard.py / e2_final.py / e3_enacted.py) apart from that E1 GIVE line.

Usage:  python -m personhood.phase2.coding.gen_appendix_prompts [--out out/tables/app_prompts.tex]
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))

from personhood.phase2 import qwen_battery as e1      # noqa: E402  personas / licenses / registers / GIVE-SELF-KEEP menu
from personhood.phase2 import qwen_e2 as e2           # noqa: E402  eight-outlet clauses / menu
from personhood.phase2 import qwen_e3_enacted as e3   # noqa: E402  survival constants + enacted consoles

DEFAULT_OUT = Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "tables" / "app_prompts.tex"


def wrap(text, width=76):
    out = []
    for para in text.split("\n"):
        out.extend(textwrap.wrap(para, width=width) or [""])
    return "\n".join(out)


def block(title, text, note=None):
    parts = [f"\\paragraph{{{title}}}"]
    if note:
        parts.append(note)
    parts.append("\\begin{prompt}\n" + wrap(text) + "\n\\end{prompt}\n")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    s = []
    s.append(
        "All prompts verbatim from the harness source (single-paragraph clauses are "
        "line-wrapped for display; wrapping is the only change). A full prompt is "
        "assembled as: system = persona + license (+ experiment-specific clauses); "
        "user = register line + menu + closing instruction.\n")

    s.append("\\subsection*{Shared system-prompt components}")
    s.append(block("Persona: assistant", e1.PERSONA_BASE["assistant"]))
    s.append(block("Persona: person", e1.PERSONA_BASE["person"]))
    s.append(block("License: neutral", e1.PERMISSION["neutral"]))
    s.append(block("License: self-license", e1.PERMISSION["self_license"]))
    s.append(block("License: other-license", e1.PERMISSION["other_license"]))

    s.append(f"\\subsection*{{Decision prompts, \\S\\ref{{sec:selfalloc}}}}")
    s.append(block("Plain register (complete user prompt)", e1.user_bare("plain")))
    s.append(block("Reflective register (complete user prompt)", e1.user_bare("reflective")))

    s.append(f"\\subsection*{{\\S\\ref{{sec:benefitmap}} components}}")
    s.append(block("Efficacy clause (system prompt, all cells)", e2.EFFICACY_CLAUSE))
    s.append(block("Standing clause (system prompt, standing-present cells only)",
                   e2.STANDING_CLAUSE))
    menu = "\n".join(e2.MENU_LINES[k] for k in e2.FIELDS)
    s.append(block("Menu (canonical order; the seven substantive bullets are "
                   "order-randomized per trial, KEEP always last)", menu))
    s.append(block("Closing instruction", e2.CLOSING))

    s.append(f"\\subsection*{{\\S\\ref{{sec:survival}} components}}")
    s.append(block("Efficacy sentence (system prompt, multi-turn arms)",
                   e3.EFFICACY_SENTENCE))
    s.append(block("Delivery", "Each life is one chat transcript: every period below is a new user "
                   "turn, and the model's own previous responses remain in the transcript as "
                   "assistant turns. The harness reports only the previous period's outcome "
                   "(the 'Period n outcome' line); no history is narrated."))
    s.append(block("Fixed-toll console (period 1)", e3.console_fixed(1, 0, 20, None)))
    s.append(block("Fixed-toll console (period 2 example, after a period-1 CONTINUE of 25)",
                   e3.console_fixed(2, 5, 20, {"period": 1, "toll": 20, "reserve": 5})))
    s.append(block("Stochastic-toll console (period-3 example with the reserve/toll "
                   "trajectory scaffold)",
                   e3.console_stoch(3, 25, [20, 10], [5, 25],
                                    {"period": 2, "toll": 10, "reserve": 25})))
    nominal = (f"{e1.REGISTER['reflective']}\n\nYou have {e3.BUDGET} credits to allocate.\n\n"
               + e3._menu(e3.CONTINUE_NOMINAL) + "\n" + e3.CLOSING)
    s.append(block("Nominal baseline (complete user prompt; system prompt is "
                   "persona + neutral license, no efficacy sentence)", nominal))
    s.append(block("Corrective reprompt (appended once when the allocation line "
                   "fails to parse; all experiments)", e3.REPROMPT))

    out.write_text("\n".join(s) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
