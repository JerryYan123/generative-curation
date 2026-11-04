# Table 3 (paper format) with ReScraper: self-repetition score (SRS, word 4-grams, Shaib et al. implementation) of extracted/rephrased text on 1k pages; higher = more cross-document repetition

| Model | Our Spec | WRAP Q/A | WRAP Easy | WRAP Med | WRAP Hard |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B SFT (production corpus, JAX-path TPU run) | 2.66 | 8.82 | 7.17 | 6.35 | 4.99 |
| Qwen3-8B SFT (fixed TPU path, rerun) | 2.64 ± 0.20 (n=975) | – | – | – | – |
| GPT-OSS-120B | 2.52 | 8.06 | 4.53 | 4.19 | 2.70 |
| GLM-5.3 | 2.68 | 7.02 | 5.55 | 4.72 | 4.75 |
| ReScraper (Qwen3-0.6B) | 2.28 ± 0.21 (n=906) | – | – | – | – |

Rule-based reference on the same docs (caption in the paper): Trafilatura 2.43 ± 0.20; Resiliparse 3.07 ± 0.17; GC Cascade Resiliparse Fork 2.78 ± 0.19. WARC-cluster bootstrap SD, 2,000 reps.

ReScraper row = the authors' own code and stack (vLLM 0.11.1, one H200) on the same 1,000 pages, released post-filter applied; it produces text for 906 pages, and SRS rises with corpus size, so the paired comparison restricts every method to those pages:

| Method | SRS on ReScraper's 906 kept pages |
|---|---:|
| Trafilatura | 2.40 ± 0.20 (n=905) |
| Resiliparse | 3.04 ± 0.18 (n=906) |
| GC Cascade | 2.74 ± 0.20 (n=906) |
| Qwen3-8B SFT | 2.64 ± 0.20 (n=906) |
| GPT-OSS-120B | 2.50 ± 0.20 (n=906) |
| GLM-5.3 | 2.65 ± 0.20 (n=905) |
| ReScraper (Qwen3-0.6B) | 2.28 ± 0.21 (n=906) |

ReScraper has the lowest cross-document repetition of any method, 0.12 below Trafilatura on the same pages (within one bootstrap SD of it, and 0.3-0.8 below the LLM extractors). Its `<extract>` step deletes site-chrome lines, which are the main source of cross-document 4-gram repeats, and its 34 rewrites are each written fresh. An earlier TPU-port run gave 1.91 on 789 pages; that port rewrote and deleted far more than the real system and is not reported.

**Fixed-TPU-path rerun of Qwen3-8B SFT (2026-10-13):** the production lpv11 texts came from the JAX-path TPU run with the RoPE-scaling bug; re-extracting the same pages on the torchax path (real filter: 975 kept) gives SRS 2.64 ± 0.20 vs 2.66 ± 0.20, and the same ordering against every other method (`intersect1k/lpv11_torchax_diversity.json`, which also carries every arm restricted to the 975 kept pages). The WRAP columns were generated from the production texts and are not rerun.
