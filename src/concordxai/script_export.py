
"""Generate executable Python scripts from recorded ConcordXAI workflows."""

import json
from pathlib import Path


def generate_script(events):
    """Generate Python source code from recorded workflow events."""
    events_json = json.dumps(events, indent=4)

    script = f'''"""Reproducible ConcordXAI analysis workflow.

Generated from a recorded ConcordXAI session.
"""

import json
from pathlib import Path

from concordxai.session import Analysis, Settings
from concordxai.report import export_all


EVENTS = json.loads(r"""
{events_json}
""")


def replay():
    analysis = Analysis()

    for event in EVENTS:
        action = event["action"]
        details = event["details"]

        if action == "load":
            analysis.load(
                model_path=details["model_path"],
                test_path=details["test_path"],
                target=details["target"],
                train_path=details.get("train_path"),
            )

        elif action == "run":
            settings = Settings(
                methods=details["methods"],
                n_seeds=details["n_seeds"],
                n_background=details["n_background"],
                n_explain=details["n_explain"],
                k=details["k"],
                n_repeats=details["n_repeats"],
                class_index=details["class_index"],
            )
            analysis.run(settings)

        elif action == "export":
            export_all(
                analysis,
                folder=details["folder"],
                pdf=details.get("pdf", True),
                tables=details.get("tables", True),
                figures=details.get("figures", True),
                meta=details.get("meta", True),
            )

        else:
            raise ValueError(f"Unsupported recorded action: {{action}}")

    return analysis


if __name__ == "__main__":
    replay()
'''

    return script


def export_script(events, output_path):
    """Save recorded workflow events as an executable Python script."""
    if not events:
        raise ValueError("There are no recorded operations to export.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generate_script(events), encoding="utf-8")

    return output_path
