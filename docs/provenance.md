# Provenance

Which code produced the paper's numbers, and how this repository carries it: the as-run Marin history under
hidden refs, two submodules pinned to it for Tier 1 TPU and Tier 2 jobs, and byte copies of every as-paper script
that Tier 0 runs.

## As-run Marin under hidden refs

The paper's corpora, training runs and evaluations ran from a fork of Marin. Its history is stored in this
repository under `refs/marin/*`, which a default clone does not fetch:

| Ref | What |
|---|---|
| `refs/marin/tags/lpv11-8m-as-run` | `d3ebceb6bc`, the as-run tree that most vendored files and run configs name |
| `refs/marin/heads/multi-spec-extraction` | the fork's working branch, which contains the tag |
| `refs/marin/heads/preserve-provenance-dedup` | the dedup branch that carries provenance columns through LLM-extraction dedup |
| `refs/marin/heads/gencur/paper-asrun` | `bfbdf1a6a1`: the tag plus three compatibility commits; the pin of `third_party/marin` |
| `refs/marin/heads/gencur/rerun-asrun-20261201` | `54891ca34f`: the as-run tree of the c075 corpora, the reproduced baselines and every run trained on them; the pin of `third_party/marin-rerun` |

```bash
git fetch origin 'refs/marin/*:refs/marin/*'
git log --oneline refs/marin/tags/lpv11-8m-as-run..refs/marin/heads/gencur/paper-asrun
```

This fetches the full fork history of those refs. The older commits that the docs name by hash, such as the SFT
configs at `bcf51c20ff` and `c4183f10e5` or the dedup drivers at `38da2431d2`, are ancestors of the tag; read a
file from one with `git show <commit>:<path>`.

### The rerun snapshot

The c075 corpora (GC-Cascade, GC-LLM and Resiliparse with the dedup and decontamination Atlantic-CC shipped), the
reproduced baselines (DCLM, Nemotron-CC full and organic, FineWeb, FineWeb-Edu) and their natural sweeps, swarms,
fits, mixture arms and evaluations ran between 2026-11-04 and 2026-11-30 from the fork's working tree: commit
`eef2f94f0d` plus uncommitted changes. `54891ca34f` records that tree as it stood on 2026-12-01. It is one commit
on top of `eef2f94f0d` (592 files changed, 9,362 files in the tree), built from a temporary index so that the Marin
checkout, its index and its refs were not touched, with the checkout's `.gitignore` applied. It includes the
reproduction code (`experiments/{dclm,fineweb,nemotron}_repro/`), the c075 drivers and figure scripts that lived
outside the repository (`.cache/gc_rerun/*.py`, `*.sh`) and `scratch/natural_mix_ablation/plot_natural.py`. The tree
was secret-scanned before it was pushed here. Some laptop helpers the runs used were not in the working tree and are
not in the snapshot; the families that needed them say so in their blocker.

```bash
git fetch origin refs/marin/heads/gencur/rerun-asrun-20261201:refs/marin/heads/gencur/rerun-asrun-20261201
git show refs/marin/heads/gencur/rerun-asrun-20261201:experiments/dclm_repro/bff.py
```

## The submodules

Two submodules point at this repository itself (URL `../generative-curation.git`), each pinned to one hidden ref:

| Path | Pin | Used by |
|---|---|---|
| `third_party/marin` | `refs/marin/heads/gencur/paper-asrun` (`bfbdf1a6a1`) | families with `marin: paper-asrun`: the paper's original corpora and runs (Single-Spec, the released-data baselines, the ablations, Sections 3, 4 and 6, Appendices K and L) |
| `third_party/marin-rerun` | `refs/marin/heads/gencur/rerun-asrun-20261201` (`54891ca34f`) | families with `marin: rerun-asrun-20261201`: the c075 corpora, the reproduced baselines and their runs |

Only Tier 1 TPU and Tier 2 jobs use them: the bridge submits each job from inside the checkout its family names
(`marin` in `configs/<family>.yaml`, mapped to a path by `src/generative_curation/bridge/site.yaml`), so the job
bundle is that pinned tree. Tier 0 and the Tier 1 CPU commands need neither. Fetch them over SSH (the first takes
about 17 s and 48 MB):

```bash
git submodule update --init --depth 1 --filter=blob:none third_party/marin third_party/marin-rerun
```

`54891ca34f` is the as-run tree itself, with no compatibility commits: it is recent enough for today's Iris
client. Its job bundle has not been measured; with the site's excludes its files total about 88 MB uncompressed,
against 58 MB for `d3ebceb6bc`, whose bundle was 12.9 MB.

`paper-asrun` is `d3ebceb6bc` plus three commits, the smallest change that lets the paper's entry points run with
today's Iris:

| Commit | Change |
|---|---|
| `5901a2933` | Restores the executor API (`ExecutorStep`, `InputName`, `versioned`, `executor_main`, ...) as one shim file, `lib/marin/src/marin/execution/executor.py`, on top of the tag's step runner, for the paper's executor-era scripts. Versioning follows the fork's as-run executor. A remote step inherits the coordinator's Iris region and refuses `gs://marin-*` paths of other regions. It also fixes two imports in `experiments/defaults.py` and lets `tokenize` accept `InputName` again. |
| `c84f048c4` | `launch_adaptive` polls child state with `client.job_state()` and counts an unschedulable child as failed, so the adaptive extraction coordinator no longer sees every child as pending. |
| `bfbdf1a6a` | Adds the paper's dedup drivers, `experiments/paper_dedup/{dedup_extracted,dedup_resiliparse_warc_scaling,dedup}.py`, byte-copied from `38da2431d2`. The dedup library is unchanged between that commit and the tag. |

With the shim, dry runs recompute the as-run version and output path of three paper caches exactly, compared with
their GCS `.executor_info`. Some entry points still fail at the pin on fork modules that later diverged; their
families carry a blocker (`corpus-baselines`, `sft-distill`).

## Vendored byte copies

As-paper plotting and analysis scripts, and the as-printed text blocks that Tier 0 compares with, ship byte for
byte in `vendored/` directories and are never edited or reformatted (`ruff` excludes them). A thin, non-vendored
wrapper runs each one the way `python script.py ARGS` would (`generative_curation.provenance.run_script`), after
installing stand-ins for imports the repository does not carry.

- **Artifacts.** Each registry entry lists its vendored files with their sha256 and origin. `gencur verify` and
  `gencur figure|table|text` check every one before rendering; a file that differs from its pin makes the
  artifact a `DIFF`.
- **Claims.** As-run Marin files that claims read constants from are parsed, never imported, from
  `src/generative_curation/claims/vendored/d3ebceb6bc/`. Its `SHA256SUMS` pins each file with its Marin path, and the
  test suite checks them.

| Directory | Holds |
|---|---|
| `src/generative_curation/curator/vendored/` | the GC-LLM curator: Marin's `experiments/baseline_collection/pipelines/`, its prompts and `extraction_specs.py` at `d3ebceb6bc` |
| `src/generative_curation/judges/vendored/` | the three DSPy judges and the hallucination pre-filter (small-rephraser) |
| `src/generative_curation/benchmarks/vendored/` | the analyzers that score the two benchmark subsets of `tab:extraction-benchmark` (small-rephraser) |
| `src/generative_curation/metrics/vendored/` | the Section 6 scorers and merge scripts (small-rephraser) |
| `src/generative_curation/pretraining/vendored/<source>/` | the Section 5 plotting scripts, one directory per source: `d3ebceb6bc`, `rerun_20261201` (Marin `54891ca34f`), a transcript replay at a render time, an inferred final state, or a dated working tree |
| `src/generative_curation/natural_alt/vendored/rerun_20261201/` | the natural-mix and alt-baselines drivers and plotting scripts (Marin `54891ca34f`) |
| `src/generative_curation/scaling_law/vendored/<commit>/` | the App L fit and law code |
| `src/generative_curation/claims/vendored/{d3ebceb6bc,rerun_20261201}/` | the files claims read constants from |
| `sections/<section>/vendored/` | section-specific scripts and as-printed text (`rerun_20261201/` from Marin `54891ca34f`) |
| `sections/app_ablations/cache/scripts/` | the ablations' generators and record dump, frozen with their records |
| `tests/fixtures/*/vendored/` | the scripts of the three render fixtures |

An origin names one of:

- a commit (`marin@d3ebceb6bc`, `Marin 54891ca34f (rerun as-run snapshot)`, `small-rephraser@<commit>`) and the
  file's path there;
- a working tree, uncommitted, with the time it drew the paper's file;
- the export of the paper's source, for as-printed text;
- the author's local folder, for a script that was never committed;
- a transcript replay, which rebuilds a script as it stood at a render time from the recorded session edits, or
  that replay plus edits inferred from the prompt history.

## Source aliases

`BUNDLE.json` names the sources that `MANIFEST.tsv` rows cite as `<alias>:path` ([data.md](data.md)):

| Alias | Source |
|---|---|
| `nov3-export` | the export of the paper's source, snapshot 2026-11-03T12:47-08:00 |
| `marin` | the Marin fork; `lpv11-8m-as-run` = `d3ebceb6bc`, and the rerun snapshot `54891ca34f` (the refs above) |
| `small-rephraser` | the small-rephraser repository (private origin) |
| `chatnoir-resiliparse` | the extractor fork, as-run build `850891b` |
| `downloads` | the author's local working files (private backup) |
