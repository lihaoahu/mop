# Mixture of Preferences

Code for *Separating intrinsic variability from structural inconsistency: a Bayesian mixture of preferences for pairwise judgments*.

<https://github.com/lihaoahu/mop>

The model estimates, from pairwise comparisons, how many preference states a population
occupies, what each one ranks, and how inconsistently each is executed. Each component
is a preference state with its own utility vector, weight and structural inconsistency
level. The dispersion is identified only where the variance function leaves it free,
which is why the same code fits ratio judgments, subjective probability judgments and
repeated choices under one selection criterion.

## Layout

```
src/mop/                   the model
    pairwise_comparison.py     judgments, design matrix
    mixture_of_priorities.py   components, expected utility
    inference.py               closed-form EM, Gaussian variants
    winloss.py                 binomial family
    general_fit.py             direct MAP, any observation family
    criteria.py                BIC and the profiled variant
    initialization.py          K-Ridge start
    laplace.py                 analytic curvature, Newton polish

experiments/               one stage per artifact; see experiments/README.md
    validation/                simulation studies (Section 3.1)
    case_study/                the application (Section 3.2)
    common/                    shared fitting, selection, metrics, parallelism
    results/                   the JSON each stage writes
```

## Install

```bash
git clone https://github.com/lihaoahu/mop
cd mop
uv sync                      # or: pip install -e .
```

Python 3.11 or newer; numpy, scipy and scikit-learn drive the estimation, and
matplotlib, wordcloud and jieba (pinned in `uv.lock`) drive the figure stages
in `experiments/figures/`.

## Reproduce

```bash
python experiments/run_all.py --list         # the stages
python experiments/run_all.py                # all of them, about 30 minutes
python experiments/run_all.py --only fits    # one stage
python experiments/run_all.py --quick        # smoke test, numbers differ
python experiments/figures/separability.py   # Figure 1
python experiments/figures/composition.py    # Figure 3
python experiments/figures/wordclouds.py     # supplement Figure S1
```

Each stage writes one JSON under `experiments/results/`. Those files are what the paper
reports from: every table cell and every number in the text is read off one of them.
Replicates draw their own seeds, so the results do not depend on the number of workers.

## Data

`experiments/case_study/energy_pairs.jsonl` holds the corpus: 1,468 items (1,361 articles
and 107 video transcripts) from which 6,198 pairwise comparisons were extracted. Generic
new-energy comparisons are split into their battery-electric, plug-in and range-extended
type pairs in the file, which gives the 7,732 cross-energy-type judgments on four vehicle
energy types that the paper fits (5,402 explicit and 2,330 implicit). Each line records one
item's identity and, under `comparison_pairs`, the judgments drawn from it: the two
alternatives, their energy types, the judged probability, the preferred side, the
evaluation dimension, whether the comparison is explicit or implicit, a condition when
the direction depends on one, and the verbatim quotations. The crawled page text and the
comments are not redistributed. Extraction was run with DeepSeek-V4.1-Flash (classifier
with thinking disabled, extractor with high reasoning); the prompts are reproduced in the
paper's online supplement, and the extraction itself calls the LLM API and is not part
of this package. A hand-coded sample of 100 items checks the pipeline: the classifier
agrees with the coder on 86 of 100 items, the extractor returns a matching judgment for
123 of the 152 coded type-pair-dimension judgments, and directions agree in 102 of the
105 matched judgments that code a single direction.

## Licence

MIT, see `LICENSE`.
