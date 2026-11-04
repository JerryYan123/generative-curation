# Table 4 (paper format) with ReScraper: share of 1,000 Common Crawl pages with hallucinations and spacing issues, by extraction method, judged by gemini-3-flash-preview (judge v11)

| Method | Major ↓ | Med ↓ | Minor ↓ | Spacing Errors |
|---|---:|---:|---:|---:|
| **Rule-Based Extraction** | | | | |
| Trafilatura | 0.0% | 1.3% | 0.7% | 11.5% |
| Resiliparse | 0.0% | 1.9% | 1.9% | 13.6% |
| GC Cascade | 0.1% | 3.1% | 1.7% | 17.8% |
| **LLM-Based Extraction** | | | | |
| Qwen3-8B Distill (production corpus, JAX-path TPU run) | 1.6% | 5.4% | 8.5% | 4.0% |
| Qwen3-8B Distill (fixed TPU path, rerun) | 1.1% | 5.7% | 7.5% | 4.4% |
| Qwen3-8B Distill (fixed TPU path), corpus pages only (n=975) | 1.1% | 5.8% | 7.7% | 4.5% |
| GPT-OSS-120B | 2.0% | 7.1% | 7.3% | 5.4% |
| GLM-5.3 | 0.3% | 2.9% | 2.2% | 1.9% |
| **LLM-Based Scraping and Cleaning** | | | | |
| ReScraper (Qwen3-0.6B) | 2.4% | 4.3% | 3.7% | 5.2% |
| ReScraper, corpus pages only (n=908) | 2.6% | 4.7% | 4.1% | 5.7% |

**ReScraper row = the authors' own code and stack** (`step1_dripper_inference.py` -> `infer_pool.py` at commit fb23198, vLLM 0.11.1, torch 2.9 cu128, dripper 1.0.0, released post-filter) run on one H200 over the same 1,000 pages, the settings of the released corpus (T=1.0, top-p 1.0, 3,072 new tokens). It keeps 908 of the 1,000 pages ([('<extract>', 532), ('<refine>', 342), ('<rewrite>', 34)]); empty outputs cannot be flagged, so the second row rescales to the pages that enter its corpus.
An earlier run of the same model through our vllm-tpu port on v6e (identical rendered inputs and prompt tokens on all 968 paired pages) gave 10.7% / 12.7% / 10.3% / 5.0%: it rewrote 117 pages instead of 34, deleted 176 instead of 84, and produced 2.6x longer, often degenerate generations (3.4% hit the token cap vs 0.2%). Per-page tag agreement with the GPU run was 65%. That run is a property of the TPU inference stack (the fp8 KV-cache default on v6e is the leading suspect), not of ReScraper, and is not reported.
Where the remaining findings come from on their stack: 21 of the 34 `<rewrite>` pages carry a major finding (32 of 34 are flagged); the 532 verbatim `<extract>` pages have one page with majors (a forum thread whose author names are shifted by one post); the 314 operation-applied `<refine>` pages have none.

**Qwen3-8B Distill, fixed TPU path (added 2026-10-13).** The production lpv11 corpus was extracted through tpu-inference's JAX Qwen3 port, which under transformers 5 applies Llama-3 RoPE scaling to Qwen3 (our fork pin lacks upstream fix #2838). The same 1,000 pages were re-extracted with the identical pipeline on the torchax path (`MODEL_IMPL_TYPE=vllm`, `--real-filter`): the real filter now drops 25 pages, 626 of the 975 kept pages are byte-identical to the production text and the rest have median similarity 0.994 (62 pages below 0.9). On the 626 identical pages the judge flags 51 vs 52 docs (2 vs 2 major), i.e. the judge's own noise; the drop in majors (16 -> 11 docs) comes from the 349 pages whose text changed (14 -> 9) and the 25 dropped pages. The 8B extractor is far less sensitive to the bug than ReScraper's 0.6B model.
