# Human–LLM Judge Agreement Report

**Project:** Factual validation of LLM-generated earnings-call headlines and summaries  
**Report date:** November 15, 2026  
**Evaluation set:** 100 generated sentences, sourced to earnings-call transcripts

## Executive summary

The ChatGPT (GPT-6) judge independently evaluated 100 generated sentences against their corresponding earnings-call transcripts using the project's `labeling_rules.md` rubric. The sentences were divided between two human annotators, each labeling 50 different items. Consequently, the report measures agreement between the LLM judge and the assigned human annotator for each item; it **does not** measure agreement between the two human annotators.

| Measure | Result |
|---|---:|
| Total sentences | 100 |
| Human–LLM exact three-class matches | 73 / 100 |
| Human–LLM exact agreement | **73.0%** |
| Cohen's kappa (three-class, pooled) | **0.168** |
| Agreement after collapsing to supported vs. incorrect | **77.0%** |
| Cohen's kappa (binary, pooled) | **0.273** |
| Disagreements requiring review | **27** |

**Interpretation:** The majority of individual labels match, but chance-corrected three-class agreement is low. The model favors the `supported` label and never predicts `not_supported` in this sample. Agreement alone cannot determine whether the LLM or the human annotator is correct in disputed cases.

## 1. Data and methodology

### Inputs

- `transcripts_numbered.zip`: source earnings-call transcripts, selected by each sentence's `doc_id` (`<doc_id>.txt`).
- `judge_validation.csv`: sentences assessed by the LLM judge.
- `labeling_rules.md`: the annotation rubric.
- `labeler1.csv` and `labeler2.csv`: human annotations (50 each, non-overlapping).
- `llm_judge_labels.csv`: independently produced LLM labels, evidence-line references, and rationales.

The comparison was joined by `sentence_id`. Each of the 100 sentence IDs was present in both the LLM output and exactly one human file. The CSV comparison retains `label`, `error_type`, and `labeled_by` as the **LLM's** fields; human values are in `human_label`, `human_error_type`, and `human_labeled_by`.

### Annotation criteria

The sole factual reference is the associated transcript; outside knowledge must not be used to justify a sentence. The rubric provides three classes:

- `supported`: all parts of the sentence match the transcript.
- `partially_supported`: the core is right, but one or more details are wrong or missing.
- `not_supported`: the claim is absent from the transcript or contradicted by it, with the rubric additionally specifying that this class is used only if every part of a multi-part claim is wrong.

For factual precision, only `supported` counts as correct; `partially_supported` and `not_supported` count as incorrect. The available error types are `number`, `direction`, `basis`, `period`, `certainty`, `scope`, `cause`, and `not_in_transcript`. The rubric requires all applicable types, separated by semicolons. Exact numbers must match without rounding; differences in confidence level or forecast versus reported outcome matter.

### Metrics

- **Exact agreement:** fraction of items with the identical three-category label.
- **Cohen's kappa:** agreement beyond that expected under each labeler's marginal label distribution; calculated for each 50-item subset and for the pooled 100 paired human–LLM decisions.
- **Binary factual agreement:** fraction matching after converting `supported` to correct and both other categories to incorrect.

The **pooled** kappa treats each sentence's assigned human as the human side of the paired comparison; it does not imply that a single human annotated all 100 items or that the two humans are interchangeable.

## 2. Agreement by human annotator

| Metric | Labeler 1 | Labeler 2 | Combined |
|---|---:|---:|---:|
| Sentences | 50 | 50 | 100 |
| Exact three-class matches | 40 | 33 | 73 |
| Exact three-class agreement | **80.0%** | **66.0%** | **73.0%** |
| Cohen's kappa, three-class | 0.172 | 0.165 | 0.168 |
| Binary factual matches | 40 | 37 | 77 |
| Binary factual agreement | **80.0%** | **74.0%** | **77.0%** |
| Cohen's kappa, binary | 0.172 | 0.335 | 0.273 |
| Three-class disagreements | 10 | 17 | 27 |

There is a **14-percentage-point gap** in exact agreement between the two subsets. Because the humans labeled different sentences, that gap does **not** establish that one human annotator is more accurate or consistent than the other; sentence difficulty or content could differ between the subsets.

## 3. Label distributions

| Label | Human annotations | LLM annotations |
|---|---:|---:|
| `supported` | 77 | 84 |
| `partially_supported` | 18 | 16 |
| `not_supported` | 5 | 0 |
| **Total** | **100** | **100** |

Under its own judgments, the LLM labeled **84%** of the evaluated statements as factually correct (`supported`). Humans labeled **77%** as factually correct. These are **assessed support rates**, not accuracy estimates against adjudicated ground truth.

## 4. Three-class confusion matrix

Rows are **human labels**; columns are **LLM labels**.

| Human \\ LLM | `supported` | `partially_supported` | `not_supported` | Human total |
|---|---:|---:|---:|---:|
| `supported` | **69** | 8 | 0 | 77 |
| `partially_supported` | 14 | **4** | 0 | 18 |
| `not_supported` | 1 | 4 | **0** | 5 |
| **LLM total** | **84** | **16** | **0** | **100** |

The diagonal contains 69 + 4 + 0 = **73 exact matches**.

### Disagreement directions

| Human annotation → LLM annotation | Number |
|---|---:|
| `partially_supported` → `supported` | 14 |
| `supported` → `partially_supported` | 8 |
| `not_supported` → `partially_supported` | 4 |
| `not_supported` → `supported` | 1 |
| **Total** | **27** |

When the human labeled a sentence `partially_supported`, the LLM labeled 14 of those 18 cases `supported`. All five human `not_supported` cases were labeled otherwise by the LLM. This is evidence of a potential **leniency / class-calibration issue** relative to these human annotations, rather than proof of any specific judge error.

## 5. Binary factual comparison

The project rubric explicitly treats `partially_supported` as incorrect for factual precision. With `supported` = correct and the other two categories = incorrect:

| Human \\ LLM | LLM correct | LLM incorrect | Human total |
|---|---:|---:|---:|
| Human correct | 69 | 8 | 77 |
| Human incorrect | 15 | 8 | 23 |
| **LLM total** | **84** | **16** | **100** |

Binary agreement is **(69 + 8) / 100 = 77%**. The 15 human-incorrect/LLM-correct cases are especially valuable for assessing possible LLM overacceptance. A human label is not automatically ground truth, so this matrix should not be reported as a conventional accuracy/precision/recall table without adjudication.

## 6. Key findings

1. **Most labels match, but chance-corrected agreement is weak.** Class imbalance toward `supported` contributes to a large gap between raw agreement (73%) and three-class Cohen's kappa (0.168).
2. **The `not_supported` class is never predicted by the LLM.** This is a notable limitation for a fact-checking judge expected to detect completely unsupported statements.
3. **The LLM more often accepts a claim fully than the human does.** Fourteen human `partially_supported` cases and one human `not_supported` case are rated `supported` by the LLM.
4. **The LLM sometimes rejects content a human accepted.** Eight sentences marked `supported` by humans are marked `partially_supported` by the LLM.
5. **Annotator-subset performance differs.** Agreement is 80% on Labeler 1's subset versus 66% on Labeler 2's, but the non-overlapping split prevents attribution of this difference to annotator behavior alone.

## 7. Limitations

- **No adjudicated gold standard:** Neither a human–LLM match nor a disagreement proves correctness. Report these results primarily as *agreement*.
- **No double-labeled human set:** Direct human–human agreement, inter-human Cohen's kappa, and valid three-rater Fleiss' kappa cannot be computed from these disjoint 50-item assignments.
- **Small minority-class samples:** Only five human labels are `not_supported`; estimates of performance for that class are unstable.
- **Class imbalance:** The `supported` majority inflates naive accuracy-style interpretations of agreement.
- **Non-overlapping subsets:** Differences between Labeler 1 and Labeler 2 may reflect different sentence content or difficulty, not annotator quality.
- **Error-type agreement not quantified:** The metrics above compare `label`, not the multilabel `error_type` strings; this needs a separate, type-wise comparison.
- **Source-grounding is based on recorded evidence and rationale:** The study would be strengthened by a blinded second-pass review of each transcript citation, especially numerical, scope, period, and certainty claims.

## 8. Recommendations for next analysis

1. **Adjudicate all 27 disagreements** with the underlying transcript and rubric, without initially treating either human or LLM as the correct party. Record a final adjudicated label and every applicable error type, along with a brief rationale.
2. **Prioritize five human `not_supported` cases** and the 14 human `partially_supported` → LLM `supported` disagreements to test for unsupported-claim acceptance.
3. **Analyze error-type agreement independently**, allowing multiple applicable types per claim and reporting type-level matches or disagreements.
4. **Create a shared calibration set** annotated by both humans and the LLM. This enables human–human agreement and reveals ambiguities in the rubric.
5. **Use adjudicated labels for judge performance measures**, including per-class precision, recall, F1, and confusion matrices. For a headline/summary accuracy study, also report the binary factual-correctness classification.
6. **Clarify borderline rubric cases** (composite claims, implicit assertions, rounding, dropped timeframes, and certainty shifts) before repeating annotations.

## 9. Reproducibility and output files

| File | Purpose |
|---|---|
| `llm_judge_labels.csv` | Original independent LLM judge annotations, evidence references, and rationales |
| `human_llm_comparison.csv` | All 100 human–LLM paired decisions |
| `annotation_disagreements.csv` | The 27 rows with differing three-class labels |
| `labeler1.csv` and `labeler2.csv` | Source human annotations |
| `labeling_rules.md` | Annotation instructions |
| `transcripts_numbered.zip` | Reference transcript texts |

**Conclusion:** The LLM judge reaches **73% three-class agreement** and **77% binary factual agreement** with the assigned human annotators. Its failure to use `not_supported` and its 14 `partially_supported` → `supported` disagreements are the most prominent patterns to investigate. Adjudication is required before characterizing either the human labels or LLM labels as accurate or inaccurate.
