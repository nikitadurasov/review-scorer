#!/usr/bin/env python3
"""
Download ICLR submissions + reviews from OpenReview and build an SFT dataset.

Usage:
  python scripts/download_reviews.py \
      --username you@email.com --password secret \
      --venue ICLR.cc/2026/Conference \
      --output notebooks/iclr_2026.json \
      --workers 8 \
      --limit 500          # omit to download all
"""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openreview
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download OpenReview data and build SFT dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--username", required=True, help="OpenReview account email")
    p.add_argument("--password", required=True, help="OpenReview account password")
    p.add_argument("--baseurl", default="https://api2.openreview.net")
    p.add_argument("--venue", default="ICLR.cc/2026/Conference",
                   help="OpenReview venue ID")
    p.add_argument("--output", default="notebooks/iclr_2026.json",
                   help="Output JSON file (relative to project root or absolute)")
    p.add_argument("--workers", type=int, default=8,
                   help="Number of parallel download threads")
    p.add_argument("--limit", type=int, default=None,
                   help="Cap number of submissions to process (None = all)")
    p.add_argument("--ratings_file", default="data/ratings_desciption/iclr_2026.json")
    p.add_argument("--confidence_file", default="data/confidence_description/iclr_2026.json")
    return p


# ---------------------------------------------------------------------------
# Per-submission processing
# ---------------------------------------------------------------------------

def process_submission(client: openreview.api.OpenReviewClient, sample) -> dict:
    forum_id = sample.id
    all_notes = client.get_all_notes(forum=forum_id)

    # Reviews
    reviews = [n for n in all_notes if any("Official_Review" in inv for inv in n.invitations)]
    extracted_reviews = []
    for r in reviews:
        current_review = {}
        for field in ["summary", "strengths", "weaknesses", "questions", "rating", "confidence"]:
            current_review[field] = r.content.get(field, {}).get("value", "")
        extracted_reviews.append(current_review)

    # Decision
    decisions = [n for n in all_notes if any("Decision" in inv for inv in n.invitations)]
    decision = None
    for d in decisions:
        decision = d.content.get("decision", {}).get("value")

    # Meta-review
    meta_reviews = [n for n in all_notes if any("Meta_Review" in inv for inv in n.invitations)]
    decision_reasoning = None
    for m in meta_reviews:
        c = m.content
        parts = [
            c.get("summary", {}).get("value", ""),
            c.get("reviewer_concerns", {}).get("value", ""),
            c.get("reviewer_scores", {}).get("value", ""),
        ]
        decision_reasoning = "\n\n".join(p for p in parts if p)

    return {
        "id": forum_id,
        "reviews": extracted_reviews,
        "decision": decision,
        "decision_reasoning": decision_reasoning,
    }


# ---------------------------------------------------------------------------
# Dataset formatting
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an experienced Area Chair (AC) at a top-tier machine learning venue "
    "(e.g., NeurIPS, ICLR, ICML). Your task is to read a set of peer reviews for a "
    "submitted paper and make a meta-review decision, mimicking the judgment of a real AC.\n\n"
    "Respond ONLY with a valid JSON object in exactly this format, with no preamble, "
    "explanation, or markdown:\n"
    '{\n'
    '  "decision_reasoning": "<your reasoning as AC>",\n'
    '  "decision": <true if accept, false if reject>\n'
    '}'
)


def format_sample(sample: dict, rating_json: dict, confidence_json: dict) -> dict | None:
    if not sample["decision"]:
        return None

    final_input = ""
    for i, review in enumerate(sample["reviews"]):
        final_input += f"REVIEW #{i}\n"
        final_input += "#" * 30 + "\n"
        final_input += f"Paper Summary: {review['summary']}\n\n"
        final_input += f"Paper Strengths: {review['strengths']}\n\n"
        final_input += f"Paper Weaknesses: {review['weaknesses']}\n\n"
        final_input += f"Paper Questions: {review['questions']}\n\n"

        rating = str(review["rating"])
        final_input += f"Rating: {rating}, {rating_json.get(rating, rating)}\n\n"

        conf = str(review["confidence"])
        final_input += f"Confidence: {conf}, {confidence_json.get(conf, conf)}\n\n"

    final_output = json.dumps({
        "decision_reasoning": sample["decision_reasoning"],
        "decision": "accept" in sample["decision"].lower(),
    })

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": final_input},
        ],
        "completion": [
            {"role": "assistant", "content": final_output},
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_parser().parse_args()

    # Resolve paths relative to project root (one level up from scripts/)
    root = Path(__file__).parent.parent

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else root / path

    ratings_path = resolve(args.ratings_file)
    confidence_path = resolve(args.confidence_file)
    output_path = resolve(args.output)

    with open(ratings_path) as f:
        rating_json = json.load(f)
    with open(confidence_path) as f:
        confidence_json = json.load(f)

    logger.info(f"Connecting to {args.baseurl}")
    client = openreview.api.OpenReviewClient(
        baseurl=args.baseurl,
        username=args.username,
        password=args.password,
    )

    invitation = f"{args.venue}/-/Submission"
    logger.info(f"Fetching submissions for {invitation}")
    submissions = client.get_all_notes(invitation=invitation)

    if args.limit is not None:
        submissions = submissions[: args.limit]
    logger.info(f"Processing {len(submissions)} submissions with {args.workers} workers")

    raw_samples = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_submission, client, s): s for s in submissions}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            sub = futures[future]
            try:
                raw_samples.append(future.result())
            except Exception as e:
                tqdm.write(f"Failed {sub.id}: {e}")

    final_samples = []
    skipped = 0
    for raw in raw_samples:
        formatted = format_sample(raw, rating_json, confidence_json)
        if formatted is None:
            skipped += 1
        else:
            final_samples.append(formatted)

    logger.info(f"Formatted {len(final_samples)} samples ({skipped} skipped — no decision)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(final_samples, f, indent=2)
    logger.info(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
