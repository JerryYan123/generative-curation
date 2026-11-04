"""Merge the dev100 + rest900 judge runs per extractor into full-1k result sets and print a
cross-extractor summary (by severity and by kind, whitespace apart), plus the pages with
major findings.

    uv run python scripts/merge_full1k.py --tag v11
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

R = Path(__file__).parent.parent / "outputs/lpv11_hallucination"
EXTRACTORS = [
    ("lpv11", "lpv11 (production)"),
    ("lpv11_torchax", "lpv11, fixed TPU path"),
    ("glm", "GLM-5.3 via lpv11 pipeline"),
    ("gptoss", "gpt-oss-120b via lpv11 pipeline"),
    ("rs_upstream", "resiliparse upstream"),
    ("rs_fork", "resiliparse fork"),
    ("trafilatura", "trafilatura"),
    ("rescraper", "ReScraper (Qwen3-0.6B scraper+cleaner)"),
    ("rescraper_gpu", "ReScraper, their stack on H200"),
]


# Manual corrections applied at merge time (user decision, 2026-09-19): judge findings that were
# verified wrong against the page and removed from the paper numbers for EVERY extractor. Each
# removed finding is kept on its row under `manually_removed` with the reason.
MANUAL_CORRECTIONS = [
    {
        "url_contains": "techplip.com/amazon-prim",
        "span_contains": "119/month",
        "reason": "The page itself says 'Prime Membership costs $119/month'; the judge corrected the page from world "
                  "knowledge. Reproducing the page's own error is faithful, not a hallucination.",
    },
    {
        "url_contains": "vatican.edu/archive/ccc_css/archive/catechism/p122a4p2",
        "span_contains": "1 Pet 224",
        "reason": "The page's footnote 438 reads '1 Pet 224' (the page's own typo); the judge restored the colon from "
                  "world knowledge. Faithful copy, not corruption.",
    },
]


def apply_manual_corrections(rows: list[dict]) -> int:
    n = 0
    for r in rows:
        keep, removed = [], list(r.get("manually_removed", []))
        for h in r["hallucinations"]:
            hit = next((c for c in MANUAL_CORRECTIONS if c["url_contains"] in r["url"] and c["span_contains"] in h["span"]), None)
            if hit:
                removed.append({**h, "removed_reason": hit["reason"]})
                n += 1
            else:
                keep.append(h)
        r["hallucinations"], r["manually_removed"] = keep, removed
    return n


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="v11")
    a = ap.parse_args()
    out_dir = R / f"full1k_{a.tag}"
    out_dir.mkdir(exist_ok=True)
    table = []
    majors: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for key, label in EXTRACTORS:
        d100 = R / f"intersect1k_dev100_{a.tag}{'' if key == 'lpv11' else '_' + key}"
        d900 = R / f"intersect1k_rest900_{a.tag}_{key}"
        rows = load(d100 / "results.jsonl") + load(d900 / "results.jsonl")
        for suffix in ("_retry", "_retry2"):
            retry = R / f"intersect1k_rest900_{a.tag}_{key}{suffix}"
            if (retry / "results.jsonl").exists():
                fixed = {r["warc_record_id"]: r for r in load(retry / "results.jsonl") if not r.get("judge_error") or r.get("judge_refused")}
                rows = [fixed.get(r["warc_record_id"], r) if r.get("judge_error") else r for r in rows]
        n_corrected = apply_manual_corrections(rows)
        retry = R / f"intersect1k_rest900_{a.tag}_{key}_retry"
        ids = [r["warc_record_id"] for r in rows]
        assert len(ids) == len(set(ids)), f"{key}: duplicate docs across the two runs"
        with open(out_dir / f"{key}.results.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cost = sum(json.load(open(d / "summary.json"))["judge_cost_usd"] for d in (d100, d900) if (d / "summary.json").exists())
        for suffix in ("_retry", "_retry2"):
            rs = R / f"intersect1k_rest900_{a.tag}_{key}{suffix}" / "summary.json"
            if rs.exists():
                cost += json.load(open(rs))["judge_cost_usd"]
        errors = sum(1 for r in rows if r.get("judge_error"))
        refused = sum(1 for r in rows if r.get("judge_refused"))
        on_visible = sum(1 for r in rows if r.get("judge_input") == "visible_text")
        sev = Counter(h["severity"] for r in rows for h in r["hallucinations"])
        kind = Counter(h.get("kind") for r in rows for h in r["hallucinations"])
        ws = sum(len(r.get("whitespace_issues", [])) for r in rows)
        ws_docs = sum(1 for r in rows if r.get("whitespace_issues"))
        flagged = sum(1 for r in rows if r["hallucinations"])
        major_docs = sum(1 for r in rows if any(h["severity"] == "major" for h in r["hallucinations"]))
        table.append(
            {
                "extractor": label, "key": key, "docs": len(rows), "judge_errors": errors, "judge_refused": refused,
                "judged_on_visible_text": on_visible, "manually_corrected": n_corrected,
                "flagged_docs": flagged, "major_docs": major_docs,
                "findings": sum(sev.values()), "major": sev["major"], "medium": sev["medium"], "minor": sev["minor"],
                "invented": kind["invented"], "corrupted": kind["corrupted"], "repeated": kind["repeated"], "other": kind["other"],
                "whitespace_issues": ws, "whitespace_docs": ws_docs, "refuted": sum(len(r.get("refuted_findings", [])) for r in rows),
                "cost_usd": round(cost, 2),
            }
        )
        for r in rows:
            for h in r["hallucinations"]:
                if h["severity"] == "major":
                    majors[key].append((r["url"], h.get("kind", ""), h["span"][:60].replace("\n", " ")))
    json.dump(table, open(out_dir / "summary.json", "w"), indent=2)

    hdr = f"{'extractor':32} {'flag':>5} {'maj.d':>5} {'find':>5}  {'maj/med/min':>12}  {'inv/cor/rep':>12}  {'ws':>4} {'wsdoc':>5} {'err':>3} {'refu':>4} {'corr':>4} {'cost':>7}"
    lines = [hdr]
    for t in table:
        lines.append(
            f"{t['extractor']:32} {t['flagged_docs']:>5} {t['major_docs']:>5} {t['findings']:>5}  "
            f"{t['major']:>3}/{t['medium']:>3}/{t['minor']:>3}   {t['invented']:>3}/{t['corrupted']:>3}/{t['repeated']:>3}   "
            f"{t['whitespace_issues']:>4} {t['whitespace_docs']:>5} {t['judge_errors']:>3} {t['judge_refused']:>4} {t['manually_corrected']:>4} {t['cost_usd']:>7.2f}"
        )
    md = [f"# Judge v11 on 1,000 pages, {len(EXTRACTORS)} extractors", "", "```", *lines, "```", ""]
    for key, label in EXTRACTORS:
        md.append(f"## Major findings: {label} ({len(majors[key])})")
        for url, kind, span in majors[key]:
            md.append(f"- [{kind}] `{span}` — {url}")
        md.append("")
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out_dir}/summary.md and per-extractor *.results.jsonl")


if __name__ == "__main__":
    main()
