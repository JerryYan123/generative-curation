# Provenance

Which code produced the paper's numbers, and how this repository carries it: the as-run Marin history under
hidden refs, a submodule pinned to it for Tier 1 TPU and Tier 2 jobs, and byte copies of every as-paper script
that Tier 0 runs.

## As-run Marin under hidden refs

The paper's corpora, training runs and evaluations ran from a fork of Marin. Its history is stored in this
repository under `refs/marin/*`, which a default clone does not fetch:

| Ref | What |
|---|---|
| `refs/marin/tags/lpv11-8m-as-run` | `d3ebceb6bc`, the as-run tree that most vendored files and run configs name |
| `refs/marin/heads/multi-spec-extraction` | the fork's working branch, which contains the tag |
| `refs/marin/heads/preserve-provenance-dedup` | the dedup branch that carries provenance columns through LLM-extraction dedup |
| `refs/marin/heads/gencur/paper-asrun` | `bfbdf1a6a1`: the tag plus three compatibility commits; the submodule's pin |

```bash
git fetch origin 'refs/marin/*:refs/marin/*'
git log --oneline refs/marin/tags/lpv11-8m-as-run..refs/marin/heads/gencur/paper-asrun
```

This fetches the full fork history of those refs. The older commits that the docs name by hash, such as the SFT
configs at `bcf51c20ff` and `c4183f10e5` or the dedup drivers at `38da2431d2`, are ancestors of the tag; read a
file from one with `git show <commit>:<path>`.

## The submodule

`third_party/marin` is a submodule whose URL, `../generative-curation.git`, is this repository itself, pinned to
`refs/marin/heads/gencur/paper-asrun`. Only Tier 1 TPU and Tier 2 jobs use it: the bridge submits each job from
inside it, so the job bundle is the pinned tree. Tier 0 and the Tier 1 CPU commands do not need it. Fetch it over
SSH (about 17 s and 48 MB):

```bash
git submodule update --init --depth 1 --filter=blob:none third_party/marin
```

The pin is `d3ebceb6bc` plus three commits, the smallest change that lets the paper's entry points run with today's
Iris:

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
| `src/generative_curation/pretraining/vendored/<source>/` | the Section 5 plotting scripts, one directory per source: `d3ebceb6bc`, a transcript replay at a render time, an inferred final state, or a dated working tree |
| `src/generative_curation/scaling_law/vendored/<commit>/` | the App L fit and law code |
| `src/generative_curation/claims/vendored/d3ebceb6bc/` | the files claims read constants from |
| `sections/<section>/vendored/` | section-specific scripts and as-printed text |
| `sections/app_filter_vs_extraction/cache/scripts/` | the App I generators, frozen with its records |
| `tests/fixtures/*/vendored/` | the scripts of the three render fixtures |

An origin names one of:

- a commit (`marin@d3ebceb6bc`, `small-rephraser@<commit>`) and the file's path there;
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
| `marin` | the Marin fork; `lpv11-8m-as-run` = `d3ebceb6bc` (the refs above) |
| `small-rephraser` | the small-rephraser repository (private origin) |
| `chatnoir-resiliparse` | the extractor fork, as-run build `850891b` |
| `downloads` | the author's local working files (private backup) |
