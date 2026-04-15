# ML Approach — Ticket Classifier

## Summary

A K-Nearest Neighbors classifier (k=1) using Azure OpenAI `text-embedding-3-large` embeddings (3072 dimensions) to predict ticket type from raw text.

---

## Why KNN

With only **10 training examples** across **6 classes**, the options are severely limited:

| Approach | Why unsuitable |
|----------|---------------|
| Fine-tuning LLM | Requires hundreds-thousands of examples |
| Neural network | Overfits with <2 examples per class |
| SVM / Random Forest | Need feature engineering; 10 samples is too few for reliable decision boundaries |
| **KNN** | ✅ Leverages pre-trained embedding quality. No training needed. Works with 1 example per class |

## Why k=1

| k | Problem with higher k |
|---|----------------------|
| 1 | ✅ Each class has 1-2 examples. k=1 allows singleton classes to be correctly predicted |
| 3 | ❌ Classes with 1 example (`temperature_exception`, `legal_sensitive`) would always be outvoted by neighbours from other classes |

Validated via Leave-One-Out cross-validation (deterministic, 10 folds).

## Why `text-embedding-3-large` over `text-embedding-3-small`

| Model | Dimensions | Price (per 1M tokens) |
|-------|-----------|----------------------:|
| `text-embedding-3-small` | 1536 | $0.02 |
| `text-embedding-3-large` | 3072 | $0.13 |

With only **10 training examples**, the quality of the embedding space is the single most critical factor for classifier performance. A richer representation compensates for the extreme data scarcity — `text-embedding-3-large` provides a more discriminative geometry that separates classes even when each class has only 1–2 samples. The cost difference is modest: training embeddings are computed once and saved as artefacts, and each ticket query requires a single embedding call (~$0.13 per 1M tokens) to compute the cosine similarity against the training set.

## Why cosine distance

- Embeddings live in a 3072-dimensional space.
- Cosine distance measures angular similarity, which is the natural distance metric for normalised text embeddings.
- It's what the embedding model was optimised for.

## Confidence score

```
confidence = 1.0 - cosine_distance_to_nearest_neighbour
```

Interpretation:
- `1.0`: Identical to a training example (perfect match)
- `0.90+`: Very similar to a known case type
- `0.70-0.90`: Recognisable but with some divergence
- `<0.70`: Uncertain classification

## Training data

| Class | Count | Nature |
|-------|-------|--------|
| `tracking_request` | 2 | "Where is shipment?", "Has cargo departed?" |
| `shipment_exception` | 2 | Customs delays, perishable delays |
| `pricing_dispute` | 2 | Invoice mismatch with quote |
| `document_request` | 2 | Invoice copy, packing list |
| `temperature_exception` | 1 | Reefer temperature deviation |
| `legal_sensitive` | 1 | Contract liability questions |

## Artifacts

The classifier requires two artifact files (gitignored — binary/derived files are not committed):

- `models/classifier/train_embeddings.npy` — 10×3072 NumPy array (gitignored)
- `data/training/train_labels.json` — 10 label strings (derived from JSONL)

Source data lives alongside in `data/training/tickets_train.jsonl`.

**Generation**: If the artifact files are missing at startup, the classifier auto-generates them by calling Azure OpenAI embeddings on `tickets_train.jsonl`. They can also be generated manually:

```bash
uv run python scripts/generate_classifier_artifacts.py
```

**Why not save the sklearn model**: KNN is lazy (stores all training data). Saving embeddings + labels is more portable, version-agnostic, and transparent.

## Scope boundary — why only `label_type`

The training data contains three labels per ticket: `label_type`, `label_priority`, and `label_human_escalation`. The classifier predicts **only** `label_type` and a `confidence` score. This is a deliberate choice driven by two independent reasons:

### 1. Data scarcity prevents reliable multi-label classification

With 10 examples, the secondary label distributions are too collapsed:
- `label_priority`: low (4), high (4), medium (2) — 3 classes with at most 4 samples each.
- `label_human_escalation`: no (4), yes (6) — binary with marginal imbalance.

A KNN with k=1 would memorise individual label combinations rather than learn generalisable rules. Data augmentation (paraphrasing, SMOTE) is not viable: paraphrased examples cluster around the same embedding vectors, and SMOTE is undefined for such sparse categorical co-occurrences. Any augmentation would overfit to the augmentation model's biases.

### 2. Priority and escalation are business rules, not statistical patterns

The policy documents (`escalation_policy.md`, `sla_matrix.md`, shipping policies) explicitly define the mapping from conditions to priority levels and escalation decisions. These are **deterministic business rules** that change when documents change. Training a model to predict them would require relabelling and retraining with every policy update — whereas the LLM reads the current documents and adapts automatically.

### The hybrid advantage

ML answers *"what kind of ticket is this?"* (type — a semantic similarity task), while the LLM answers *"what should we do about it?"* (priority, escalation — reasoning over business rules). This plays to the strengths of each component and ensures policy changes propagate instantly without retraining.

See `decisions.md` → Decision #4 for the full justification.

## Experimental procedure

Full experimental procedure documented in `py-lab/notebooks/00-ticket_classifier.ipynb`, including:
- Data exploration
- Embedding generation
- LOO cross-validation for k selection
- PCA visualisation of embedding space
- Confusion matrix analysis
- Artifact export for production use
