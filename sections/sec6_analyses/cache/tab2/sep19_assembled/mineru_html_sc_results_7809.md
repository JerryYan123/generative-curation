# WebMainBench 7,809, Dripper reproduced on SC (2026-09-19), paper harness ROUGE-5 F1
| run | all | simple | mid | hard | table | code | equation | conv | zero pages | published |
|---|---|---|---|---|---|---|---|---|---|---|
| v1.1 Hunyuan-0.5B (compact prompt) | 0.8997 | 0.9365 | 0.9005 | 0.8617 | 0.8798 | 0.9219 | 0.9469 | 0.9052 | 18 | README 0.9001 |
| v1.0 Qwen3-0.6B, 40,960-token window (prompt v2, json) | 0.8553 | 0.9069 | 0.8613 | 0.7952 | 0.8094 | 0.8734 | 0.9267 | 0.8739 | 218 (137 over-length) | paper 0.8779 |
| v1.0 excluding its 218 zero pages | 0.8799 | | | | | | | | | |
| v1.1 + emulated trafilatura fallback on its 5 empty pages | 0.9000 | 0.9365 | 0.9005 | 0.8623 | 0.8803 | 0.9219 | 0.9469 | 0.9052 | | README 0.9001 |
| v1.0 (40k) + emulated trafilatura fallback on its 175 empty pages | 0.8637 | 0.9132 | 0.8673 | 0.8091 | 0.8236 | 0.8823 | 0.9267 | 0.8772 | 43 non-empty zeros remain | paper fallback 0.8925 |
Fallback variants (mineru_html_fallback-html-md) scored IDENTICALLY to the plain runs for both versions: the package's fallback fires on exceptions, not on empty/over-length outputs, so the paper's 0.8925 "Dripper_fallback" (trafilatura on oversized/empty) must be emulated post hoc.
Pending: v1.0long = same checkpoint at 131,072 tokens with YaRN (jobs submitted 2026-09-19).
