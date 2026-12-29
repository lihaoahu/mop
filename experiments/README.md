# Experiments

Every number in the paper comes from this directory. One command regenerates
all of them; each stage writes one artifact under `results/` and is named after
what it produces, so a reader who wants the numbers behind one table runs one
stage.

```bash
python experiments/run_all.py --list                 # the stages
python experiments/run_all.py                        # everything, about 30 minutes
python experiments/run_all.py --only holdout         # one table
python experiments/run_all.py --quick                # smoke test; numbers differ
```

The run needs the environment of `pyproject.toml` (`uv sync`). Stages are
independent and write only their own artifact, so a stage can be rerun on its
own without disturbing the rest.

## What the paper reports, and where it comes from

Main text.

| In the paper | Stage | Artifact |
|---|---|---|
| Table 1 recovery, four conditions | `validation/recovery.py` | `results/recovery.json` |
| Figure 1 cost of pinning the dispersion | `validation/separability.py` | `results/separability.json` |
| Table 2 four-component mixture, BIC 21,596.2 | `case_study/fits.py` | `results/tables.json` (`overall`) |
| Table 3 responsibility by dimension | `case_study/responsibility.py` | `results/responsibility.json` |
| yearly fits, 2025 and 2026 | `case_study/fits.py` | `results/tables.json` (`years`) |
| BIC 282.3 below three and 44.7 below five | `case_study/bic_curve.py` | `results/bic_curve.json` |
| bootstrap: K=4 in 94.5%, first choice 88.5%, full order 79.0% | `case_study/bootstrap.py` | `results/bootstrap.json` |

Online supplement.

| In the supplement | Stage | Artifact |
|---|---|---|
| holdout, log score and CRPS, retained gain | `case_study/holdout.py` | `results/holdout.json` |
| fits within each dimension | `case_study/dim_curves.py` | `results/dim_curves.json` |
| the binomial protocol | `validation/binomial.py` | `results/binomial.json` |
| the design result and its proof | `validation/design.py` | `results/design.json` |
| dispersion recovery ratio | `validation/dispersion.py` | `results/dispersion.json` |

Figure 1, Figure 3 and the supplement's Figure S1 are minted by
`figures/separability.py`, `figures/composition.py` and `figures/wordclouds.py`
(the latter with `figures/lexicon.py` for the citation segmentation) from
`results/separability.json`, `results/responsibility.json` and the corpus
quotations; they write PDFs to `figures/out/`. Figure 2 is a pipeline flowchart
drawn in PowerPoint and is excluded from the reproducibility workflow.

## Layout

```
config/       the hyperparameters, the corpus paths, the energy-type mapping
common/       paths, parameters, the reference EM, the P=1 model, metrics,
              synthetic data, selection, replicate-level parallelism
validation/   Section 3.1: recovery, separability, dispersion, binomial, design
case_study/   Section 3.2: corpus, estimator, selection, tables, bootstrap,
              holdout, responsibility, diagnostics
figures/      Figure 1, Figure 3 and supplement Figure S1, minted from the
              JSON artifacts and the corpus quotations into figures/out/
results/      one JSON per stage, and the numbers the paper reports
```

Three rules the code follows:

* **One estimator.** Every case-study number goes through `case_study/estimator.py`
  with the priors of `config/mop_params.json`. The count is chosen by
  `case_study/selection.py`: an anchor count is fitted once, its positive-weight
  components form a pool, and each smaller count starts from the most
  representative and separated subset of that pool.
* **Replicates are seeded individually**, `base + 1000003 * r`, so `--jobs 1` and
  `--jobs 14` produce the same artifact and a referee can rerun replicates 100–140.
* **Artifacts carry no wall-clock time.** Fits are timed and printed, never stored,
  so two runs of a stage give identical files.

## When a number changes

Change it in the artifact's stage and rerun that stage. The other stages read
the corpus and their own configuration only, so the edit does not propagate
into an artifact that was not rerun.

## Not in this package

The corpus starts at `case_study/energy_pairs.jsonl`: 7,732 cross-energy-type
judgments with their dimension labels, extracted from 1,468 items (6,198
comparisons after splitting generic new-energy comparisons into three types). A
line holds the item's `article_id`, `url`, `title`, `page_type` and
`publish_time`, and under `comparison_pairs` the judgments read from it: the two
alternatives, their energy types, the judged probability, the dimension, the
explicit/implicit basis, and the verbatim quotations. The crawled text and the
comments are not redistributed. The two stages that produce it — the crawler and
the classifier-plus-LLM extractor — are separate projects with their own
dependencies and are not imported by anything here. `config/case_study.json`
records their configuration and the paper's online supplement reproduces the
prompts, so the extraction is documented even where it is not rerun.

## Cost

About half an hour on fourteen cores. `bootstrap` (200 article-level resamples)
and `holdout` (five-fold, per dimension) dominate it; every other stage is under
a minute except `recovery` and `separability`.
