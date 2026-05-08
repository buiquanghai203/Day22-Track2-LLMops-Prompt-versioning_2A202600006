import argparse
import subprocess
import sys


STEPS = {
    "1": {
        "name": "LangSmith RAG Pipeline",
        "command": ["01_langsmith_rag_pipeline.py"],
    },
    "2": {
        "name": "Prompt Hub A/B Routing",
        "command": ["02_prompt_hub_ab_routing.py"],
    },
    "3": {
        "name": "RAGAS Evaluation",
        "command": ["03_ragas_evaluation.py"],
    },
    "4": {
        "name": "Guardrails Validators",
        "command": ["04_guardrails_validator.py"],
    },
}


def run_step(step_id: str) -> None:
    step = STEPS[step_id]

    print("=" * 70)
    print(f"Running Step {step_id}: {step['name']}")
    print("=" * 70)

    result = subprocess.run(
        [sys.executable, *step["command"]],
        check=False,
    )

    if result.returncode != 0:
        raise SystemExit(f"Step {step_id} failed with exit code {result.returncode}")


def main():
    parser = argparse.ArgumentParser(description="Run Day 22 lab steps.")
    parser.add_argument(
        "--step",
        choices=STEPS.keys(),
        help="Run a single step only.",
    )

    args = parser.parse_args()

    if args.step:
        run_step(args.step)
        return

    for step_id in STEPS:
        run_step(step_id)


if __name__ == "__main__":
    main()
