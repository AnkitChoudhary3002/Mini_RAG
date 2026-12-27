"""Run the 5-Q/A gold-set evaluation against a running MiniRAG FastAPI server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    here = Path(__file__).parent
    doc_text = (here / "sample_doc.md").read_text(encoding="utf-8")
    gold_set = json.loads((here / "gold_set.json").read_text(encoding="utf-8"))

    with httpx.Client(timeout=90.0) as client:
        ing = client.post(
            f"{base}/ingest",
            json={"text": doc_text, "source": "sample_doc.md", "title": "MiniRAG Reference Handbook"},
        )
        ing.raise_for_status()
        print(f"Ingested: {ing.json()['upserted']} chunk(s) in {ing.json()['timing_ms']} ms\n")

        passed = 0
        for item in gold_set:
            resp = client.post(f"{base}/query", json={"query": item["question"]})
            resp.raise_for_status()
            data = resp.json()
            answer_lower = data["answer"].lower()

            if item["expect_no_answer"]:
                ok = data["no_answer"] is True and len(data["citations"]) == 0
                detail = f"no_answer={data['no_answer']}"
            else:
                hits = [kw for kw in item["expected_keywords"] if kw.lower() in answer_lower]
                recall = len(hits) / max(1, len(item["expected_keywords"]))
                has_cit = len(data["citations"]) > 0
                ok = (not data["no_answer"]) and has_cit and recall >= 0.66
                detail = f"kw_recall={recall:.2f} ({len(hits)}/{len(item['expected_keywords'])}), citations={len(data['citations'])}"

            if ok:
                passed += 1
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {item['id']}: {detail} | {data['timing']['total_ms']:.0f} ms")

        print(f"\nGold set score: {passed}/{len(gold_set)} ({(passed / len(gold_set)) * 100:.0f}%)")


if __name__ == "__main__":
    main()
