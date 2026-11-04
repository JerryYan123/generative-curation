"""Score a WebMainBench prediction file with the Dripper paper's metric: mean ROUGE-5 (jieba tokens) vs
convert_main_content, exactly as MinerU-HTML's eval_baselines does (missing predictions score as empty).

usage: score_wmb_rouge5.py --preds <jsonl.gz> [--subset en_test|all] [--compare <other jsonl.gz>] [--json out]
Needs `jieba` and `rouge-score` (the ROUGE helper is MinerU-HTML's eval_baselines/utils.py, vendored below).
"""
import argparse
import gzip
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import jieba
from rouge_score.rouge_scorer import _create_ngrams, _score_ngrams

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "static/webmainbench/webmainbench.jsonl"
EN_TEST_IDS = ROOT / "outputs/webmainbench/final_table_en_test/en_test_ids.json"
jieba.setLogLevel(jieba.logging.INFO)


def calc_rouge_n_score(target: str, prediction: str, n: int = 5) -> dict:
    if len(target.strip()) == 0 and len(prediction.strip()) == 0:
        return {"prec": 1.0, "rec": 1.0, "f1": 1.0}
    s = _score_ngrams(_create_ngrams(jieba.lcut(target), n), _create_ngrams(jieba.lcut(prediction), n))
    return {"prec": s.precision, "rec": s.recall, "f1": s.fmeasure}


def load_preds(path: str) -> dict[str, str]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            m = d.get("metadata") or {}
            out[str(m.get("track_id") or m.get("record_index") or d.get("id"))] = d.get("text") or ""
    return out


def tok_f1(a: str, b: str) -> float:
    x, y = a.split(), b.split()
    if not x and not y:
        return 1.0
    from collections import Counter

    common = sum((Counter(x) & Counter(y)).values())
    if common == 0:
        return 0.0
    p, r = common / len(y), common / len(x)
    return 2 * p * r / (p + r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--subset", default="all", choices=["all", "en_test"])
    ap.add_argument("--compare", default=None, help="another run: page-level agreement stats")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    gold = [json.loads(l) for l in open(GOLD, encoding="utf-8")]
    if a.subset == "en_test":
        ids = set(json.load(open(EN_TEST_IDS)))
        gold = [g for g in gold if g["track_id"] in ids]
    preds = load_preds(a.preds)
    scores = [calc_rouge_n_score(g["convert_main_content"] or "", preds.get(g["track_id"], "")) for g in gold]
    res = {
        "preds_file": a.preds,
        "subset": a.subset,
        "n": len(gold),
        "missing": sum(1 for g in gold if g["track_id"] not in preds),
        "empty": sum(1 for g in gold if not preds.get(g["track_id"], "").strip()),
        "f1": st.mean(s["f1"] for s in scores),
        "prec": st.mean(s["prec"] for s in scores),
        "rec": st.mean(s["rec"] for s in scores),
        "mean_chars": st.mean(len(preds.get(g["track_id"], "")) for g in gold),
    }
    by_level = defaultdict(list)
    for g, s in zip(gold, scores, strict=True):
        by_level[(g.get("meta") or {}).get("level", "?")].append(s["f1"])
    res["f1_by_level"] = {str(k): st.mean(v) for k, v in sorted(by_level.items(), key=lambda kv: str(kv[0]))}
    if a.compare:
        other = load_preds(a.compare)
        pairs = [(preds.get(g["track_id"], ""), other.get(g["track_id"], "")) for g in gold]
        res["compare"] = {
            "file": a.compare,
            "identical_text": sum(1 for p, o in pairs if p.strip() == o.strip()) / len(pairs),
            "mean_tok_f1": st.mean(tok_f1(p, o) for p, o in pairs),
            "both_empty": sum(1 for p, o in pairs if not p.strip() and not o.strip()),
            "only_this_empty": sum(1 for p, o in pairs if not p.strip() and o.strip()),
            "only_other_empty": sum(1 for p, o in pairs if p.strip() and not o.strip()),
        }
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
