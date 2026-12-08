# hERG Cardiotoxicity Prediction
A screening tool that flags likely hERG blockers

🔗 Live demo: herg-toxicity.streamlit.app

## Results

Evaluated once on a held-out test set of 1,024 compounds, split by Murcko
scaffold — the model had never seen these chemical series.

| Metric      | Value |
| ----------- | ----- |
| ROC-AUC     | 0.819 |
| PR-AUC      | 0.878 |
| MCC         | 0.427 |
| Accuracy    | 0.735 |
| Sensitivity | 0.873 |
| Specificity | 0.520 |

Confusion matrix at the operating threshold: TN 208 · FP 192 · FN 79 · TP 545.

**PR-AUC is not comparable to the validation figure.** The test set is 61%
positive against 45% in validation, and PR-AUC scales with the base rate: the
lift over a random classifier is +0.27 here versus +0.38 on validation. The
number went up; the performance went down.

### Decision threshold

The default 0.5 is an sklearn convention, not a design choice. The threshold
was selected on the validation set by scanning 0.05–0.95 and measuring what
each step costs.

Between 0.50 and 0.45, every additional toxic compound caught costs two false
alarms. Below 0.45 the price nearly doubles, to four. The 90% sensitivity
target falls at threshold 0.40, where specificity drops to 0.50 — an instrument
that flags every second safe molecule stops being informative.

**0.45 was chosen as the knee of that curve.**

Note that MCC peaks at 0.55, not 0.45. The model operates deliberately to the
left of its overall optimum: a missed cardiotoxic compound is more expensive
than a false alarm in early screening. A group with a different cost structure
should move the threshold.

## The problem
40% of drug candidates fail clinical trials due to toxicity, and one-third of these are cardiotoxic, with hERG blockade as the main culprit.

- Terfenadine (Seldane) – withdrawn after 125 deaths, Pfizer lost $2B+
- Cisapride (Propulsid) – withdrawn after 80 deaths, J&J lost $3.5B
- Other drugs like Astemizole and Grepafloxacin also caused multi-million-dollar losses

*Figures above are taken from the task brief.*

The earlier we detect it, the more we save: AI prediction can flag dangerous compounds and allow researchers to focus on developing safer drugs

## Data

The `training_data_contaminated_2584.csv` dataset, 20,498 rows. Option 2 — with artefacts deliberately added.

| Cleaning step                            | Before | After   | Loss   |
| --- | --- | --- | --- |
| Initial (null, empty, unparsable SMILES) | 20,498 | 19,352  | −1,146 |
| Broken valence (radicals)                | 19,352 | 19,105  | −247   |
| Conflicting labels (66 structures)       | 19,105 | 18,691  | −414   |
| Duplicates without stereochemistry       | 18,691 | 10,236  | −8,455 |

**Half of the dataset turned out to be duplicates and artefacts.**

### Types of artefacts

#### Salts and multi-fragment entries — 1,963 molecules (10 per cent)
Removed using `LargestFragmentChooser`. Some of the duplicates appeared specifically after desalting: X and X·HCl became a single molecule.

#### Charged compounds — 387 (before deduplication)
Distribution: +1 → 326, +2 → 60, +3 → 1. No negative charges, i.e. no zwitterions. `Uncharger` did not alter **any** of them — and this turned out to be the correct behaviour.

#### Broken valence — 137 molecules (after deduplication)
The main finding. In the SMILES string for nitrogen, `[N+]` was specified **without hydrogen**, which caused RDKit to add radical electrons. The structures are formally valid but chemically impossible. That is precisely why `Uncharger` remained silent: it neutralises by removing a proton, but there is no proton there.

Distribution via crosstab (out of 12,285 before final deduplication):

| Group               | How many | What is it                                              |
| --- | --- | --- |
| `RadEl=0, charge=0` | 12,049   | Normal                                                  |
| `RadEl=0, charge>0` | 99       | True quaternary amines — remaining                      |
| `RadEl>0, charge>0` | 129      | Broken valence                                          |
| `RadEl>0, charge=0` | 8        | Broken nitrogen + carboxylate/thiolate, net charge zero |

The last group is important: the charge filter **does not detect** it, because the −1 from the carboxylate cancels out the +1 from the broken nitrogen. Therefore, the detector is based **on radicals, not on charge**.

#### Stereoisomers — 1,854 molecules (15 per cent)
The biggest hidden problem. `MolToSmiles` includes stereochemistry by default, so enantiomers remained as separate rows. Morgan fingerprints, however, **ignore** stereochemistry — consequently, the model received identical feature vectors as separate examples.

After switching to deduplication without stereochemistry, the number of conflicting labels rose **from 7 to 66**.

## Method

### Decisions taken

| Decision                           | Justification                                                                              |
| --- | --- |
| Retain quaternary amines (99)      | Real compounds; cationic nitrogen is part of the hERG pharmacophore                        |
| Exclude broken valence (137)       | Chemically impossible structures. In the web section → user warning                        |
| Dedup **without** stereochemistry  | Dedup must operate at the same granularity as features                                     |
| Remove conflicting labels entirely | Simpler and fairer than majority voting; 414 rows, 2%                                      |
| Scaffold split instead of random   | Random splitting scatters analogues from the same series between train and test → leakage  |
| Do not balance classes             | Selecting a split for better balance = tuning for the test                                 |
| Keep HBD/HBA despite zero effect   | Required for Lipinski’s rules in Track C                                                   |
| Working model — RandomForest       | Given equal quality to boosting, the simpler option was chosen, without tuned parameters   |

### Scaffold split

Murcko scaffolds, `includeChirality=False`. Groups are sorted by size, split entirely, proportions 80/10/10.

- Sizes: **8,188 / 1,024 / 1,024**
- Overlaps between scaffold sets: **0** (verified)
- Unique scaffolds: **5,273** out of 10,236 molecules
- Largest group: 99 molecules (1% of the data)
- Molecules without rings: 9

The dataset is diverse — fewer than two molecules per scaffold on average.

Class balance: train 0.519, valid 0.450, test 0.609. Stratification is not possible with a scaffold split. Consequently, accuracy and PR-AUC are not comparable across datasets; the primary metrics are ROC-AUC and MCC.

## Limitations

**Specificity is 0.52.** At the operating threshold the model flags roughly every
second non-toxic compound as a hERG blocker. This is a triage filter, not a
verdict: useful for ranking a series or deciding what to assay first, not as
evidence that a particular compound is safe.

**The model cannot distinguish stereoisomers.** Morgan fingerprints ignore
chirality, and deduplication was deliberately performed at the same granularity —
keeping enantiomers as separate rows with identical feature vectors would leak
between splits. The consequence is that (R)- and (S)-forms of the same compound
always receive the same prediction, even where their hERG activity differs.

**The applicability domain is shown, not enforced.** The chemical-space plot
places the query molecule against the training distribution, so a user can see
when a compound falls outside it — acetic acid, for instance, lands well clear of
the cloud. The app does not warn automatically, so that judgement is left to the
reader. Anything outside the drug-like range the model was trained on is
extrapolation.

**Label provenance is undocumented.** The provided dataset gives a binary
ACTIVITY column without the IC50 cutoff used to binarise it, the assay type
(patch clamp versus radioligand displacement), or whether records were pooled
from several sources. Different hERG assays disagree on the same compounds, and
the binarisation cutoff determines what the model has actually learned. This
limits how directly these numbers compare to published hERG models.

**One split, no confidence intervals.** Results come from a single scaffold split
evaluated once. With 1,024 test compounds the standard error is around 0.015, so
differences below roughly 0.03 are not meaningful. Repeated splits would give
error bars; they were not run.

## Quick start

Requires Python 3.14 — the serialised model is tied to the scikit-learn version
pinned in `requirements.txt`.

```bash
git clone https://github.com/olegbend2406-create/herg-toxicity.git
cd herg-toxicity

python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

The app runs on the committed model and needs no training data.

To retrain, place `training_data_contaminated_2584.csv` in `data/` and run:

```bash
python train.py
```

The training set is not committed. `train.py` rewrites `models/herg_rf.joblib`,
`models/pca.joblib` and `models/table_pca.csv`; the pipeline is deterministic
(`random_state=42`, scaffold split by sorted group size), so a rerun on the same
data reproduces the published files byte for byte.

## Project structure

```
chem.py        Single-molecule work: parsing, desalting, neutralisation,
               radical-electron check, Lipinski descriptors. Shared by
               training and the app.
features.py    Feature generation: 1024-bit Morgan fingerprints (radius 2)
               plus six RDKit descriptors.
config.py      Project decisions that both sides must agree on — currently
               the decision threshold.
data.py        Dataset-level work: cleaning over a column, deduplication,
               conflicting-label removal, scaffold split.
train.py       Training, evaluation, threshold scan, PCA chemical space.
               Run as a script.
app.py         Streamlit interface: structure editor, prediction, Lipinski
               panel, chemical-space plot.

models/        Trained pipeline, PCA pipeline, and the projected coordinates
               of the training set.
data/          Training CSV — not committed.
```

`chem.py`, `features.py` and `config.py` are the shared foundation; `train.py`
and `app.py` are two independent consumers of it and do not import each other.
