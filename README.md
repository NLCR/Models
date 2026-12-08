# Author Guesser Models

Trained authorship-attribution models for Czech literary texts, and the delexicalized passage corpus they were fit on. This repository stores the passage corpus and the notes on the models. It does not contain the training code. The model files themselves stay on disk under `models/` and are listed in `.gitignore`, so they are not part of the git history.

Passages are not raw prose. They use the `r-08` delexicalization: a mix of lemmas and part-of-speech placeholders such as `POS_NOUN`. A model expects the same representation it was trained on.

## Layout

| Path | What it is |
| --- | --- |
| `AuthorGuesserData/DatasetMap.json` | Author ids, and a map from document UUIDs to author, book, and title. |
| `AuthorGuesserData/XML_DATA.zip` | Delexicalized passages, one XML file per book or derived segmentation. Stored with Git LFS (about 536 MB). |
| `models/*.zip` | Self-contained scikit-learn exports: estimator, vectorizer, metrics, and a small loader. Present locally, not committed. |
| `models/*.joblib` | Earlier classifiers pickled on their own, with a different label scheme. Present locally, not committed. |
| `Database.webloc` | Bookmark to the experiment spreadsheet. |

## Data

`DatasetMap.json` has three objects:

- `author_to_id` and `id_to_author` cover **590** authors. Names are stored without diacritics (`Hasek Jaroslav`) and ids look like `a-0002`.
- `uuid_mapper` has **3974** documents. Each UUID points to `{a, b, title}`, where `a` is the author id and `b` is the book id.

`XML_DATA.zip` is a Git LFS file. Cloning the repository needs [Git LFS](https://git-lfs.com/) installed, otherwise that path stays a small pointer instead of the archive. The zip holds **7038** XML files under `XML_DATA/`:

- **3962** book files segmented to about 1000 tokens (`s-1000`), covering **580** authors.
- **3076** derived files under `XML_DATA/_derived/s-500/`, the same books cut to about 500 tokens.
- **68** of the `s-1000` files are empty.

A file is named `{uuid}.a-{author}.b-{book}.r-08.s-{length}.xml`. Inside, each `<passage>` has a `type` of `train`, `devel`, or `test`, and sentences of `<token>` elements. The first passage in the non-empty files splits as 4686 train, 1163 test, and 1121 devel.

Packaged full-corpus models use **579** of those authors. The map has more names than the XML, and the XML has one author the full-corpus fits did not use.

## Packaged models

There are **94** zip archives in `models/`. Each name records the fit:

```text
{Estimator}[.a-{authors}][.loo-fold-{k}|.ui].s-{length}.{TF-IDF|COUNT}[.n-{min},{max}].mf-{max_features}.{id}.zip
```

| Token | Meaning, taken from `metadata.json` inside the archive |
| --- | --- |
| `LinearSVC`, `SGDClassifier`, `MultinomialNB`, `LogisticRegression` | scikit-learn estimator. |
| `a-150` | Number of authors in that fit. Omitted on the full-corpus grid (579 authors). |
| `loo-fold-3` | One round of a five-fold run. The stored primary score is on `test`. |
| `ui` | Export used by the UI, not part of the full-corpus grid. |
| `s-1000` | Target passage length (segmentation). |
| `TF-IDF` or `COUNT` | Vectorizer. |
| `n-1,2` | Word n-gram range. Some `loo-fold` names omit this token; their metadata still has `ngram_max: 2`. |
| `mf-20000` | `max_features`. |
| `57e3c54ca04c` | First 12 hex digits of the training-run id. The same settings sometimes appear twice under different ids. |

Three groups:

- **79 full-corpus fits** on 579 authors. Vectorizer is TF-IDF or counts, n-grams are 1–2, segmentation is 100, 200, 500, or 1000, and `max_features` is 10000 or 20000. The reported score is development accuracy and macro F1. Across these archives that accuracy runs from about 0.19 to 0.93, and macro F1 from about 0.03 to 0.83. The strongest stored development result is `LinearSVC.s-1000.TF-IDF.n-1,2.mf-20000.57e3c54ca04c.zip` (accuracy 0.926, macro F1 0.834). The test split is unused for this grid.
- **10 five-fold LinearSVC fits**, `a-150` and `a-200`, five folds each, TF-IDF, segmentation 1000, 20000 features. Each archive is one fold. Metadata points at a spreadsheet sheet named `LOO souhrny` for the five-fold summary.
- **5 UI exports.** Two are a two-author check (`a-2`) and are outside the corpus benchmark. Three are 530-author models (`a-530`) with character-style notes `LinearSVC_v01`, `NaiveBayes_v01`, and `NaiveBayes_v02`.

Every archive contains `metadata.json` (config, author count, train/devel or test metrics, library versions), `manifest.json` (sha256 of the members), `requirements-model.txt`, `LOAD_MODEL.py`, the estimator `.joblib`, a matching `vectorizer_*.joblib`, and `author_signatures.json` (highest and lowest feature weights per author; the file itself says these weights are not evidence of style). Full-corpus archives also include `dataset_snapshot.json` and `source/metadata.json`. Fold archives include per-author and per-book scores, predictions, and a confusion matrix.

### Loading a packaged model

Unzip one archive and run its `LOAD_MODEL.py`, or load the two joblibs yourself. Prediction expects texts already delexicalized the same way as training (`r-08`), not raw Czech.

```python
from pathlib import Path
import joblib

root = Path("path/to/unzipped-model")
model = joblib.load(next(root.glob("LinearSVC*.joblib")))
vectorizer = joblib.load(next(root.glob("vectorizer_*.joblib")))

predicted_ids = model.predict(vectorizer.transform(delexicalized_passages))
```

Predicted labels are author ids such as `a-0002`. Resolve them with `id_to_author` in `DatasetMap.json`.

Most archives were exported with Python 3.13.1, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.4, and SciPy 1.18.1. Two archives record Python 3.12.3. Use the `requirements-model.txt` inside the archive you open. A version mismatch with scikit-learn will fail or silently change predictions.

## Loose joblib models

`models/` also contains **648** standalone `.joblib` files (about 17 GB). They are a separate series from the zip exports: no vectorizer, no `metadata.json`, and class labels of the form `Breska, Alfons_Q2644343` (name plus a Wikidata Q id) instead of `a-NNNN`.

The file name is a full grid of these fields, 216 files in each of `t8`, `i10`, and `i11`:

```text
{t8|i10|i11}_{100|200}_{1|3|None}_{1|2|3}_{linsvc|nb|rf|svc}_{1000|2000|5000}.joblib
```

What the pickle actually stores:

| Name token | Object under the `model` key |
| --- | --- |
| `linsvc` | `sklearn.svm.LinearSVC` |
| `nb` | `sklearn.naive_bayes.GaussianNB` |
| `rf` | `sklearn.ensemble.RandomForestClassifier` |
| `svc` | `sklearn.svm.SVC` with a linear kernel |

```python
import joblib

bundle = joblib.load("models/i10_200_None_1_linsvc_1000.joblib")
model = bundle["model"]
```

The other numeric fields are not documented anywhere in this repository. The last number is not a reliable feature count: a `*_1000` LinearSVC in this set has `n_features_in_ == 808`, and a `*_5000` GaussianNB has `5155`. At least one random forest was pickled with scikit-learn 1.6.0, which is older than the zip exports, so load that series with a matching scikit-learn.

## Experiment spreadsheet

`Database.webloc` opens the Google Sheet that tracks these runs:

https://docs.google.com/spreadsheets/d/1ItOX_c4Fl9ogZFFttPdF4qPvSObjproBlc9iG-j9T2E/edit

## Acknowledgements

*National Library of the Czech Republic*

Realized with the support of the institutional research of the National Library of the Czech Republic, funded by the Ministry of Culture of the Czech Republic as part of the long-term conceptual development of the research organization.
