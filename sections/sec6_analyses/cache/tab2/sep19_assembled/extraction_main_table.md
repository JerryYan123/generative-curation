| | WebMainBench (7,809) | | | Our Devset (412) | | | | | | |
|---|---|---|---|---|---|---|---|---|---|---|
| System | F1 | P | R | F1 | P | R | ATTR | CODE | MATH | TABLE |
| *Rule-based extraction* | | | | | | | | | | |
| trafilatura | 0.609 | **0.695** | 0.590 | 0.753 | **0.847** | 0.735 | 0.398 | 0.793 | <u>0.440</u> | 0.766 |
| resiliparse | <u>0.628</u> | 0.602 | <u>0.725</u> | <u>0.817</u> | 0.787 | <u>0.880</u> | <u>0.836</u> | <u>0.933</u> | **0.823** | <u>0.895</u> |
| GC Cascade (ours) | **0.696** | <u>0.663</u> | **0.795** | **0.828** | <u>0.797</u> | **0.889** | **0.918** | **0.942** | **0.823** | **0.972** |
| *Model-based extraction* | | | | | | | | | | |
| MinerU-HTML | **0.900** | **0.893** | **0.945** | <u>0.815</u> | <u>0.812</u> | 0.845 | 0.362 | 0.908 | 0.823 | <u>0.966</u> |
| Qwen3-8B distilled | 0.646 | 0.614 | 0.753 | 0.805 | 0.784 | <u>0.845</u> | <u>0.973</u> | <u>0.924</u> | <u>0.859</u> | 0.949 |
| gpt-oss-120b | 0.658 | 0.642 | 0.726 | 0.755 | 0.753 | 0.783 | 0.908 | 0.845 | 0.855 | 0.864 |
| GLM-5.3 | <u>0.708</u> | <u>0.693</u> | <u>0.769</u> | **0.895** | **0.887** | **0.917** | **0.984** | **0.942** | **0.900** | **0.988** |

Bold = best and underline = second best within each section. WebMainBench: full 7,809-page set, ROUGE-5 F1/P/R with the Dripper paper harness against its html2text gold; library defaults for every system. Our Devset: 412 pages, markdown gold, ROUGE-5 F1/P/R plus recall of attributions (ATTR, 47 pages), code lines (41), math (10) and table cells (14). MinerU-HTML = v1.1 checkpoint through the paper pipeline. Qwen3-8B distilled, gpt-oss-120b and GLM-5.3 run the same two-stage extraction prompt; the Qwen3-8B model was tuned on Our Devset and 200 WebMainBench pages.
