"""LLM-as-judge for retention email quality, validated against human labels.

Workflow:
  1. python evaluation/judge_emails.py export
       -> evaluation/eval_results/email_labels.csv with every email from the eval suite.
          Fill the human_* columns (1-5) for at least ~30 rows yourself.
  2. python evaluation/judge_emails.py judge
       -> LLM scores every email on the same rubric (email_judge_scores.json).
  3. python evaluation/judge_emails.py agreement
       -> Spearman correlation and within-1-point agreement between judge and human labels.

A judge is only worth reporting once its agreement with humans is known: report the judge
score together with the agreement figure, never alone.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from pydantic import BaseModel, Field
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RESULTS_DIR = ROOT_DIR / "evaluation" / "eval_results"
LABELS_CSV = RESULTS_DIR / "email_labels.csv"
JUDGE_JSON = RESULTS_DIR / "email_judge_scores.json"
CRITERIA = ("empathy", "clarity", "accuracy")

RUBRIC = """Score the customer retention email from 1 (poor) to 5 (excellent) on:
- empathy: acknowledges the customer's specific problem in a human, non-generic way
- clarity: the offer/next step is concrete and easy to understand; concise
- accuracy: describes ONLY the approved action below; no invented promises, numbers,
  links, phone numbers or conditions
Be strict: 3 is acceptable, 5 is rare."""


class EmailJudgement(BaseModel):
    empathy: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    accuracy: int = Field(ge=1, le=5)
    rationale: str = Field(description="One or two sentences justifying the scores.")


def _load_emails(config: str) -> list[dict]:
    path = RESULTS_DIR / f"{config}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("email")]


def export(config: str) -> None:
    rows = _load_emails(config)
    with LABELS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "proposed_action", "email"] + [f"human_{c}" for c in CRITERIA])
        for r in rows:
            writer.writerow([r["id"], r["proposed_action"], r["email"], "", "", ""])
    print(f"Wrote {len(rows)} emails to {LABELS_CSV}. Fill the human_* columns (1-5).")


def judge(config: str) -> None:
    from agents.nodes import _invoke_structured  # imported late: needs API keys from .env

    scores = {}
    for r in _load_emails(config):
        prompt = (
            f"{RUBRIC}\n\nApproved action: {r['proposed_action']} "
            f"(discount {r['discount_pct']:.0%} for {r['promo_months']} month(s), "
            f"engineering escalation: {r['escalate_engineering']})\n\nEMAIL:\n{r['email']}"
        )
        result: EmailJudgement = _invoke_structured(EmailJudgement, prompt, temperature=0.0)
        scores[r["id"]] = result.model_dump()
        print(r["id"], {c: scores[r["id"]][c] for c in CRITERIA}, flush=True)
    JUDGE_JSON.write_text(json.dumps(scores, indent=2), encoding="utf-8")


def agreement() -> None:
    judge_scores = json.loads(JUDGE_JSON.read_text(encoding="utf-8"))
    with LABELS_CSV.open(encoding="utf-8") as fh:
        labeled = [r for r in csv.DictReader(fh) if all(r[f"human_{c}"].strip() for c in CRITERIA)]
    labeled = [r for r in labeled if r["id"] in judge_scores]
    if len(labeled) < 10:
        print(f"Only {len(labeled)} labeled emails; label at least ~30 for a meaningful estimate.")
        if not labeled:
            return
    report = {"n_labeled": len(labeled)}
    for c in CRITERIA:
        human = [int(r[f"human_{c}"]) for r in labeled]
        llm = [int(judge_scores[r["id"]][c]) for r in labeled]
        report[c] = {
            "spearman": round(float(spearmanr(human, llm).statistic), 3),
            "within_1_point_pct": round(100.0 * sum(abs(h - j) <= 1 for h, j in zip(human, llm)) / len(human), 1),
            "mean_human": round(sum(human) / len(human), 2),
            "mean_judge": round(sum(llm) / len(llm), 2),
        }
    (RESULTS_DIR / "email_judge_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "judge", "agreement"])
    parser.add_argument("--config", default="production-fallback", help="eval_results/<config>.jsonl to use")
    args = parser.parse_args()
    {"export": lambda: export(args.config), "judge": lambda: judge(args.config), "agreement": agreement}[args.step]()


if __name__ == "__main__":
    main()
