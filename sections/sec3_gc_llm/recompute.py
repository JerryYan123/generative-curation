# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for two Section 3 claims: LLM calls per kept document (C16) and the distillation data's token counts (C50).

**C16** ("a kept document takes ... an average of 3.05" calls). The lpv11 (``llm_pipeline_v1_1``) run wrote a
timing sidecar per batch of 250 documents (``batch_NNNN.timing.json``: kept, extraction chunks, guard-flagged
chunks) and a per-document token sidecar (``batch_NNNN.tokens.gz``). A WARC's batches are spread over the regional
buckets (work stealing). Per kept document the pipeline makes one filter call, one extraction call per chunk and
one guard reroll per flagged chunk; the claim's ratio is over a random sample of 499 completed WARCs. The paper's
sample (seed, WARC list) is lost, so this draws a fresh one with a recorded seed:

    # one Iris CPU job per region holding sidecars (in-region reads; the sample is recomputed and checked by digest)
    python sections/sec3_gc_llm/recompute.py c16-job --region us-east5 --sample-sha256 SHA --dest gs://marin-us-east5/tmp/...
    # locally, with every region's batches_<region>.jsonl.gz in JOB_DIR
    python sections/sec3_gc_llm/recompute.py c16-calls --job-dir JOB_DIR

**C50** ("16 million reasoning tokens and 10 million extraction tokens"). Counts the Qwen3 tokens of the
assistant turn of ``MichaelR207/rephraser_small_check_0213`` (train), split the way the SFT chat template splits it
(``<think>`` reasoning vs the answer after ``</think>``), over all rows and over the rows the SFT kept (at least 64
assistant tokens within the first 32,768 tokens of the chat-templated sequence):

    python sections/sec3_gc_llm/recompute.py c50-job --dest gs://marin-us-central2/tmp/...   # Iris CPU job
    python sections/sec3_gc_llm/recompute.py c50-tokens --counts c50_counts.json             # locally

Both comparisons are written with ``generative_curation.recompute.parity``.
"""

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from generative_curation.recompute.parity import FamilyResult, close, exact, write_result

HERE = Path(__file__).parent
DEFAULT_OUT = HERE.parents[1] / ".cache" / "recompute" / "results"

# ------------------------------------------------------------------------------------------------ C16
PIPELINE_PREFIX = "documents/baseline_llm_extraction/llm_pipeline_v1_1/"
REGISTRY_BUCKET = "marin-us-central1"
# Regional buckets that hold lpv11 data dirs (marin-us-central2 and marin-us-west1 hold none).
SIDECAR_REGIONS = ("us-central1", "us-east5", "us-east1", "us-west4", "eu-west4")
COMPLETED_CUTOFF = "2026-09-25T00:00:00"  # the paper's measurement day; every registry entry predates it
C16_SEED = 20260925
C16_SAMPLE_SIZE = 499
BOOT_REPS = 2000
BOOT_SEED = 0
BATCH_RE = re.compile(r"/batch_(\d{4})\.(jsonl\.gz|timing\.json|tokens\.gz)$")
LIST_THREADS = 16
# 2026-09-25 measurement (memory note project_lpv11_llm_calls_per_kept_doc): 1 + 1.341 + 0.705 = 3.046.
PRINTED_CALLS = 3.05
MEMORY_CHUNKS = 1.341
MEMORY_REROLLS = 0.705
C16_TOLERANCE = 0.01
C16_REASON = "the 2026-09-25 sample's WARC list and seed are lost; a fresh random 499-WARC sample"


@dataclass(frozen=True)
class BatchCounts:
    """One batch's sidecars, reduced to the counts the claim needs."""

    warc: str
    batch: int
    region: str
    written: str  # timeCreated of batch_NNNN.jsonl.gz
    n_docs: int
    kept: int
    errored: int
    n_chunks: int
    flagged: int
    rerolled: int
    summarization_rescued: int
    keep_docs: int  # status "keep" rows of tokens.gz
    keep_chunks: int  # their num_chunks
    keep_one_chunk: int
    keep_two_chunks: int


def batch_counts(warc: str, batch: int, region: str, written: str, timing: dict, tokens: list[dict]) -> BatchCounts:
    """Reduce one batch's ``timing.json`` and ``tokens.gz`` rows."""
    keep = [t["num_chunks"] for t in tokens if t["status"] == "keep"]
    guard = timing.get("loop_guard", {})
    return BatchCounts(
        warc=warc,
        batch=batch,
        region=region,
        written=written,
        n_docs=timing["n_docs"],
        kept=timing["kept"],
        errored=timing["errored"],
        n_chunks=timing["n_chunks"],
        flagged=guard.get("flagged", 0),
        rerolled=guard.get("rerolled", 0),
        summarization_rescued=timing.get("summarization_rescued", 0),
        keep_docs=len(keep),
        keep_chunks=sum(keep),
        keep_one_chunk=sum(n == 1 for n in keep),
        keep_two_chunks=sum(n == 2 for n in keep),
    )


def sample_warcs(completed: list[str], seed: int, size: int) -> list[str]:
    return sorted(random.Random(seed).sample(sorted(completed), size))


def sample_digest(warcs: list[str]) -> str:
    return hashlib.sha256("\n".join(warcs).encode()).hexdigest()


def completed_warcs(client) -> list[str]:
    """WARC hashes in the run's completed registry (empty marker objects ``_completed/data-<hash>``)."""
    blobs = client.list_blobs(REGISTRY_BUCKET, prefix=PIPELINE_PREFIX + "_completed/")
    return sorted(
        b.name.rsplit("/", 1)[-1].removeprefix("data-")
        for b in blobs
        if b.time_created.strftime("%Y-%m-%dT%H:%M:%S") <= COMPLETED_CUTOFF
    )


def region_batches(client, region: str, warc: str) -> tuple[list[BatchCounts], int]:
    """Every completed batch of ``warc`` in one regional bucket (complete = its jsonl.gz exists), and how many
    completed batches lack a sidecar."""
    files: dict[int, dict[str, object]] = {}
    for blob in client.list_blobs(f"marin-{region}", prefix=f"{PIPELINE_PREFIX}data-{warc}/batch_"):
        m = BATCH_RE.search(blob.name)
        if m:
            files.setdefault(int(m.group(1)), {})[m.group(2)] = blob
    rows, missing = [], 0
    for idx, kinds in sorted(files.items()):
        if "jsonl.gz" not in kinds:
            continue
        if "timing.json" not in kinds or "tokens.gz" not in kinds:
            missing += 1
            continue
        timing = json.loads(kinds["timing.json"].download_as_bytes())
        tokens = [json.loads(line) for line in gzip.decompress(kinds["tokens.gz"].download_as_bytes()).splitlines()]
        written = kinds["jsonl.gz"].time_created.strftime("%Y-%m-%dT%H:%M:%S.%f")
        rows.append(batch_counts(warc, idx, region, written, timing, tokens))
    return rows, missing


def c16_job(region: str, expected_digest: str, dest: str) -> None:
    """Iris side: this region's batch counts for the sampled WARCs, written to ``dest``."""
    from google.cloud import storage  # noqa: PLC0415 - only the job and the local metadata steps need GCS

    client = storage.Client()
    warcs = sample_warcs(completed_warcs(client), C16_SEED, C16_SAMPLE_SIZE)
    digest = sample_digest(warcs)
    if digest != expected_digest:
        raise ValueError(f"sample digest {digest} != expected {expected_digest}")
    with ThreadPoolExecutor(LIST_THREADS) as pool:
        per_warc = list(pool.map(lambda w: region_batches(client, region, w), warcs))
    rows = [r for rs, _ in per_warc for r in rs]
    missing = [m for _, m in per_warc]
    body = gzip.compress("".join(json.dumps(r.__dict__, sort_keys=True) + "\n" for r in rows).encode(), mtime=0)
    meta = {
        "region": region,
        "seed": C16_SEED,
        "sample_size": len(warcs),
        "sample_sha256": digest,
        "batches": len(rows),
        "batches_without_sidecars": sum(missing),
    }
    bucket_name, _, prefix = dest.removeprefix("gs://").rstrip("/").partition("/")
    bucket = client.bucket(bucket_name)
    bucket.blob(f"{prefix}/batches_{region}.jsonl.gz").upload_from_string(body)
    bucket.blob(f"{prefix}/meta_{region}.json").upload_from_string(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


def dedupe_batches(rows: list[BatchCounts]) -> tuple[list[BatchCounts], int]:
    """One row per (WARC, batch): a batch re-run in a second region counts once, its first-written copy."""
    best: dict[tuple[str, int], BatchCounts] = {}
    for r in sorted(rows, key=lambda r: r.written):
        best.setdefault((r.warc, r.batch), r)
    return sorted(best.values(), key=lambda r: (r.warc, r.batch)), len(rows) - len(best)


@dataclass(frozen=True)
class CallsPerKept:
    filter: float
    chunks: float
    rerolls: float

    @property
    def total(self) -> float:
        return self.filter + self.chunks + self.rerolls


def calls_per_kept(kept: np.ndarray, chunks: np.ndarray, flagged: np.ndarray) -> CallsPerKept:
    """Ratio-of-sums calls per kept document: one filter call, one call per chunk, one per flagged chunk."""
    k = kept.sum()
    return CallsPerKept(1.0, float(chunks.sum() / k), float(flagged.sum() / k))


def warc_bootstrap(per_warc: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Total calls per kept doc over WARC resamples; ``per_warc`` columns are (kept, chunks, flagged)."""
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    n = len(per_warc)
    for i in range(reps):
        pick = per_warc[rng.integers(0, n, n)]
        out[i] = 1.0 + (pick[:, 1].sum() + pick[:, 2].sum()) / pick[:, 0].sum()
    return out


def read_batches(job_dir: Path) -> tuple[list[BatchCounts], list[dict]]:
    rows, metas = [], []
    for region in SIDECAR_REGIONS:
        metas.append(json.loads((job_dir / f"meta_{region}.json").read_text()))
        with gzip.open(job_dir / f"batches_{region}.jsonl.gz", "rt") as fh:
            rows += [BatchCounts(**json.loads(line)) for line in fh]
    return rows, metas


def c16_calls(job_dir: Path, out: Path) -> FamilyResult:
    rows, metas = read_batches(job_dir)
    digests = {m["sample_sha256"] for m in metas}
    if len(digests) != 1:
        raise ValueError(f"regions used different samples: {digests}")
    batches, duplicates = dedupe_batches(rows)
    warcs = sorted({b.warc for b in batches})
    index = {w: i for i, w in enumerate(warcs)}
    per_warc = np.zeros((len(warcs), 3))
    for b in batches:
        per_warc[index[b.warc]] += (b.kept, b.n_chunks, b.flagged)
    point = calls_per_kept(per_warc[:, 0], per_warc[:, 1], per_warc[:, 2])
    boot = warc_bootstrap(per_warc, BOOT_REPS, BOOT_SEED)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    kept = sum(b.kept for b in batches)
    keep_docs = sum(b.keep_docs for b in batches)
    stats = {
        "seed": C16_SEED,
        "sample_sha256": digests.pop(),
        "warcs_sampled": metas[0]["sample_size"],
        "warcs_with_batches": len(warcs),
        "batches": len(batches),
        "duplicate_batches_dropped": duplicates,
        "batches_without_sidecars": sum(m["batches_without_sidecars"] for m in metas),
        "docs": sum(b.n_docs for b in batches),
        "kept": kept,
        "errored": sum(b.errored for b in batches),
        "extraction_chunks": sum(b.n_chunks for b in batches),
        "flagged_chunks": sum(b.flagged for b in batches),
        "accepted_rerolls": sum(b.rerolled for b in batches),
        "summarization_rescued": sum(b.summarization_rescued for b in batches),
        "calls_per_kept": {
            "filter": point.filter,
            "chunks": point.chunks,
            "rerolls": point.rerolls,
            "total": point.total,
        },
        "bootstrap_95ci": [float(lo), float(hi)],
        "kept_share": kept / sum(b.n_docs for b in batches),
        "tokens_sidecar": {
            "keep_docs": keep_docs,
            "chunks_per_kept_doc": sum(b.keep_chunks for b in batches) / keep_docs,
            "one_chunk_share": sum(b.keep_one_chunk for b in batches) / keep_docs,
            "two_chunk_share": sum(b.keep_two_chunks for b in batches) / keep_docs,
        },
        "flagged_per_chunk": sum(b.flagged for b in batches) / sum(b.n_chunks for b in batches),
        "accepted_per_flagged": sum(b.rerolled for b in batches) / sum(b.flagged for b in batches),
        "batches_by_region": dict(Counter(b.region for b in batches)),
    }
    (job_dir / "c16_stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    result = FamilyResult(
        family="c16_calls",
        labels=["C16"],
        inputs={f"batches_{r}.jsonl.gz": str(job_dir / f"batches_{r}.jsonl.gz") for r in SIDECAR_REGIONS},
        notes=f"fresh sample: random.Random({C16_SEED}).sample(sorted completed WARCs, {C16_SAMPLE_SIZE}); "
        f"{len(batches)} batches; WARC-cluster bootstrap 95% CI {lo:.4f}-{hi:.4f} ({BOOT_REPS} reps, seed "
        f"{BOOT_SEED}); per kept doc = 1 filter + extraction chunks + guard rerolls (flagged chunks), ratio of sums",
    )
    result.checks += [
        close("calls per kept doc vs printed 3.05", point.total, PRINTED_CALLS, C16_TOLERANCE, C16_REASON),
        exact("filter calls per kept doc", point.filter, 1.0),
        close("extraction chunks per kept doc vs 1.341", point.chunks, MEMORY_CHUNKS, C16_TOLERANCE, C16_REASON),
        close("guard rerolls per kept doc vs 0.705", point.rerolls, MEMORY_REROLLS, C16_TOLERANCE, C16_REASON),
    ]
    write_result(result, out)
    return result


# ------------------------------------------------------------------------------------------------ C50
SFT_REPO = "MichaelR207/rephraser_small_check_0213"
SFT_REVISION = "5f9bbe2154cbb1603e1b56a6ec5ea4f402e18a14"
TOKENIZER = "Qwen/Qwen3-8B"  # tokenizer.json identical (sha256 aeb13307...) to the SFT filter's Qwen/Qwen3-0.6B
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SEQ_LEN = 32_768
MIN_COMPLETION_TOKENS = 64
TEXT_FIELD = re.compile(r"\[\[ ## text ## \]\]\n?(.*?)\n*\[\[ ## completed ## \]\]", re.S)
PRINTED_REASONING = 16e6
PRINTED_EXTRACTION = 10e6
C50_TOLERANCE = 0.5e6
C50_REASON = "printed to the nearest million"
# Cache ledgers of the SFT training cache (sec3_gc_llm/cache/appB/sft_caches/...filtered_32k-f0b036/train/).
LEDGER_ROWS = 68_379
LEDGER_TOKENS = 850_761_583
WORKERS = 6
# Marin's QWEN_3_CHAT_TEMPLATE (experiments/chat_templates/qwen3_chat_template.py at bcf51c20ff, the commit of the
# SFT config). The job reads it from a file and checks this sha256 of its UTF-8 text.
CHAT_TEMPLATE_SOURCE = "marin@bcf51c20ff:experiments/chat_templates/qwen3_chat_template.py::QWEN_3_CHAT_TEMPLATE"
CHAT_TEMPLATE_SHA256 = "a3821aba59c2a43aa0fc230c192da32ccb5e94ef37cc28c3bd3119a47bdf9f00"


def split_assistant(content: str) -> tuple[str, str]:
    """(reasoning, answer) exactly as the SFT chat template renders them (``<think>\\n{r}\\n</think>\\n\\n{a}``)."""
    if "</think>" not in content:
        return "", content
    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
    answer = content.split("</think>")[-1].lstrip("\n")
    return reasoning.strip("\n"), answer


def extracted_text(answer: str) -> str:
    """The DSPy ``text`` field of the answer (between ``[[ ## text ## ]]`` and ``[[ ## completed ## ]]``)."""
    m = TEXT_FIELD.search(answer)
    return m.group(1) if m else answer


_TOKENIZER = None
_TEMPLATE = None


def _init_worker(template: str) -> None:
    global _TOKENIZER, _TEMPLATE
    from transformers import AutoTokenizer  # noqa: PLC0415 - job-only dependency

    _TOKENIZER = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    _TEMPLATE = template


def count_row(messages: list[dict]) -> tuple[int, ...]:
    """Token counts of one example: reasoning, answer, extracted text, raw assistant content, templated
    sequence, assistant-masked tokens, assistant-masked tokens within the first ``SEQ_LEN``."""
    content = messages[-1]["content"]
    reasoning, answer = split_assistant(content)

    def n(s: str) -> int:
        return len(_TOKENIZER(s, add_special_tokens=False)["input_ids"])

    templated = _TOKENIZER.apply_chat_template(
        messages, chat_template=_TEMPLATE, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
    )
    mask = templated["assistant_masks"]
    return (
        n(reasoning),
        n(answer),
        n(extracted_text(answer)),
        n(content),
        len(templated["input_ids"]),
        sum(mask),
        sum(mask[:SEQ_LEN]),
    )


COUNT_FIELDS = (
    "reasoning",
    "answer",
    "extracted_text",
    "assistant_raw",
    "sequence",
    "assistant_mask",
    "assistant_mask_32k",
)


def c50_job(template_uri: str, dest: str, workdir: Path) -> None:
    """Iris side: download the parquet files at their pinned revision and count every row's tokens."""
    import pyarrow.parquet as pq  # noqa: PLC0415 - job-only dependency
    from google.cloud import storage  # noqa: PLC0415 - job-only dependency
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - job-only dependency

    client = storage.Client()
    bucket_name, _, name = template_uri.removeprefix("gs://").partition("/")
    template = client.bucket(bucket_name).blob(name).download_as_bytes().decode()
    if hashlib.sha256(template.encode()).hexdigest() != CHAT_TEMPLATE_SHA256:
        raise ValueError(f"{template_uri} is not {CHAT_TEMPLATE_SOURCE}")
    local = Path(
        snapshot_download(
            SFT_REPO,
            repo_type="dataset",
            revision=SFT_REVISION,
            allow_patterns=["data/*.parquet"],
            local_dir=workdir / "hf",
        )
    )
    splits = {}
    with Pool(WORKERS, initializer=_init_worker, initargs=(template,)) as pool:
        for split in ("validation", "train"):
            counts = []
            for path in sorted((local / "data").glob(f"{split}-*.parquet")):
                messages = pq.read_table(path, columns=["messages"]).column("messages").to_pylist()
                counts += pool.map(count_row, messages, chunksize=16)
                print(f"{path.name}: {len(counts)} rows", flush=True)
            splits[split] = np.array(counts, dtype=np.int64)
    out = {
        "repo": SFT_REPO,
        "revision": SFT_REVISION,
        "tokenizer": f"{TOKENIZER}@{TOKENIZER_REVISION}",
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "fields": COUNT_FIELDS,
    }
    for split, arr in splits.items():
        kept = arr[:, COUNT_FIELDS.index("assistant_mask_32k")] >= MIN_COMPLETION_TOKENS
        out[split] = {
            "rows": len(arr),
            "all": dict(zip(COUNT_FIELDS, map(int, arr.sum(axis=0)), strict=True)),
            "kept_32k_rows": int(kept.sum()),
            "kept_32k": dict(zip(COUNT_FIELDS, map(int, arr[kept].sum(axis=0)), strict=True)),
            "rows_without_think": int((arr[:, 0] == 0).sum()),
        }
    np.save(workdir / "c50_row_counts_train.npy", splits["train"])
    body = json.dumps(out, indent=1, sort_keys=True) + "\n"
    bucket_name, _, prefix = dest.removeprefix("gs://").rstrip("/").partition("/")
    bucket = client.bucket(bucket_name)
    bucket.blob(f"{prefix}/c50_counts.json").upload_from_string(body)
    bucket.blob(f"{prefix}/c50_row_counts_train.npy").upload_from_filename(workdir / "c50_row_counts_train.npy")
    print(body)


def c50_tokens(counts_file: Path, out: Path) -> FamilyResult:
    counts = json.loads(counts_file.read_text())
    train = counts["train"]
    result = FamilyResult(
        family="c50_tokens",
        labels=["C50", "appendix:distillation"],
        inputs={
            "counts": f"{counts_file} sha256 {hashlib.sha256(counts_file.read_bytes()).hexdigest()}",
            "dataset": f"{SFT_REPO}@{SFT_REVISION}",
            "tokenizer": counts["tokenizer"],
        },
        notes="Qwen3 tokens of the assistant turn split as the SFT chat template splits it: reasoning = inside "
        "<think>...</think>, answer = after </think> (DSPy [[ ## text ## ]] ... [[ ## completed ## ]] markers "
        "included; extracted_text = the text field only); 'kept_32k' = the rows the SFT filter kept",
    )
    result.checks += [
        exact("train rows", train["rows"], 84_389),
        exact("rows kept by the 32k filter vs the cache ledger", train["kept_32k_rows"], LEDGER_ROWS),
        exact(
            "templated tokens of the kept rows vs the cache .stats.json", train["kept_32k"]["sequence"], LEDGER_TOKENS
        ),
    ]
    for subset in ("all", "kept_32k"):
        c = train[subset]
        result.checks.append(
            close(f"reasoning tokens ({subset}) vs 16M", c["reasoning"], PRINTED_REASONING, C50_TOLERANCE, C50_REASON)
        )
        for field in ("answer", "extracted_text"):
            result.checks.append(
                close(f"{field} tokens ({subset}) vs 10M", c[field], PRINTED_EXTRACTION, C50_TOLERANCE, C50_REASON)
            )
    write_result(result, out)
    return result


# ------------------------------------------------------------------------------------------------ CLI
def report(result: FamilyResult) -> None:
    print(f"{result.family}: {result.match.value} {result.counts()}")
    for c in result.checks:
        print(f"  {c.match.value:9s} {c.name}: computed {c.computed} vs {c.cached}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("c16-sample", help="print the sample digest (GCS metadata only)")
    s = sub.add_parser("c16-job")
    s.add_argument("--region", required=True, choices=SIDECAR_REGIONS)
    s.add_argument("--sample-sha256", required=True)
    s.add_argument("--dest", required=True)
    s = sub.add_parser("c16-calls")
    s.add_argument("--job-dir", type=Path, required=True)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT)
    s = sub.add_parser("c50-job")
    s.add_argument("--chat-template", required=True, help=f"gs:// URI of {CHAT_TEMPLATE_SOURCE}")
    s.add_argument("--dest", required=True)
    s.add_argument("--workdir", type=Path, default=Path("c50_work"))
    s = sub.add_parser("c50-tokens")
    s.add_argument("--counts", type=Path, required=True)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "c16-sample":
        from google.cloud import storage  # noqa: PLC0415

        warcs = sample_warcs(completed_warcs(storage.Client()), C16_SEED, C16_SAMPLE_SIZE)
        print(len(warcs), sample_digest(warcs))
        return
    if args.command == "c16-job":
        c16_job(args.region, args.sample_sha256, args.dest)
        return
    if args.command == "c50-job":
        c50_job(args.chat_template, args.dest, args.workdir)
        return
    result = c16_calls(args.job_dir, args.out) if args.command == "c16-calls" else c50_tokens(args.counts, args.out)
    report(result)
    sys.exit(1 if result.match.value == "diff" else 0)


if __name__ == "__main__":
    main()
