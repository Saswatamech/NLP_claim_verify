# Independent GPT-6 Judge vs. Human Annotators — Comparison Report

## 1. Evaluation setup

This report compares the original, independent GPT-6 labeling pass with the two supplied corrected human-annotator labeling files. It uses `human_gpt_comparison.csv`, `human_gpt_disagreements.csv`, and `human_gpt_metrics.csv` generated from the original annotation files. The reference for factual verification is each sentence’s corresponding earnings-call transcript, according to `labeling_rules.md`.

- **Evaluated items:** 100 sentences (one human annotation per sentence).
- **Labeler 1:** 50 sentences, S0001–S0050. **Labeler 2:** 50 sentences, S0051–S0100.
- **Labels:** `supported`, `partially_supported`, `not_supported`.
- **Independence:** GPT-6 labels were saved before comparison with human annotations.
- **Important limitation:** The humans labeled *different* sentences, so there is no human–human agreement estimate from these data. Differences between annotators also reflect possible differences in item difficulty.

## 2. Agreement metrics

| Metric | Labeler 1 | Labeler 2 | Combined |
|---|---:|---:|---:|
| Items | 50 | 50 | 100 |
| Exact label agreements | 42 | 39 | 81 |
| Disagreements | 8 | 11 | 19 |
| Exact label agreement | 84.0% | 78.0% | 81.0% |
| Cohen’s κ (3 classes) | 0.407 | 0.487 | 0.459 |
| Binary factual agreement | 84.0% | 82.0% | 83.0% |
| Binary Cohen’s κ | 0.407 | 0.561 | 0.505 |

**Binary factual agreement** treats `supported` as factually correct and combines `partially_supported` and `not_supported` as incorrect. Cohen’s κ adjusts raw agreement for chance agreement inferred from the label distributions.

## 3. Three-class confusion matrix (all 100 items)

Rows = human labels; columns = GPT-6 labels.

| Human \ GPT-6 | supported | partially_supported | not_supported | Total |
|---|---:|---:|---:|---:|
| `supported` | 70 | 3 | 0 | 73 |
| `partially_supported` | 14 | 10 | 1 | 25 |
| `not_supported` | 0 | 1 | 1 | 2 |
| **Total** | 84 | 14 | 2 | **100** |

The most frequent mismatch is **human `partially_supported` → GPT-6 `supported` (14 items)**. In the opposite direction, GPT-6 marked 3 human-supported items as partially supported. This is evidence of a more permissive classification tendency in this particular run, not proof of which party is correct.

## 4. Breakdown of all 19 label disagreements

| Human label | GPT-6 label | Count |
|---|---|---:|
| `partially_supported` | `supported` | 14 |
| `supported` | `partially_supported` | 3 |
| `partially_supported` | `not_supported` | 1 |
| `not_supported` | `partially_supported` | 1 |

### 4.1 Individual disagreement inventory

Human error types are shown as entered in the uploaded human files. A dash indicates no error type. These are comparison results, **not adjudicated corrections**.

| Sentence ID | Human | Human label | GPT-6 label | Human error types | GPT-6 error types |
|---|---|---|---|---|---|
| S0001 | labeler1 | `partially_supported` | `supported` | `number` | `—` |
| S0002 | labeler1 | `supported` | `partially_supported` | `—` | `not_in_transcript` |
| S0013 | labeler1 | `supported` | `partially_supported` | `—` | `certainty` |
| S0026 | labeler1 | `partially_supported` | `supported` | `certainty` | `—` |
| S0029 | labeler1 | `partially_supported` | `supported` | `certainty` | `—` |
| S0033 | labeler1 | `supported` | `partially_supported` | `—` | `period` |
| S0034 | labeler1 | `partially_supported` | `supported` | `number;period` | `—` |
| S0045 | labeler1 | `partially_supported` | `supported` | `not_in_transcript` | `—` |
| S0053 | labeler2 | `partially_supported` | `supported` | `scope` | `—` |
| S0057 | labeler2 | `partially_supported` | `supported` | `certainty;not_in_transcript` | `—` |
| S0064 | labeler2 | `partially_supported` | `supported` | `certainty` | `—` |
| S0066 | labeler2 | `partially_supported` | `not_supported` | `scope` | `direction;scope` |
| S0071 | labeler2 | `partially_supported` | `supported` | `not_in_transcript` | `—` |
| S0072 | labeler2 | `partially_supported` | `supported` | `certainty` | `—` |
| S0079 | labeler2 | `partially_supported` | `supported` | `scope` | `—` |
| S0082 | labeler2 | `not_supported` | `partially_supported` | `direction;scope` | `direction` |
| S0086 | labeler2 | `partially_supported` | `supported` | `certainty;not_in_transcript` | `—` |
| S0087 | labeler2 | `partially_supported` | `supported` | `scope` | `—` |
| S0089 | labeler2 | `partially_supported` | `supported` | `basis` | `—` |

### 4.2 Error types reported by humans within disagreements

| Error type | Occurrences |
|---|---:|
| `certainty` | 6 |
| `scope` | 5 |
| `not_in_transcript` | 4 |
| `number` | 2 |
| `period` | 1 |
| `direction` | 1 |
| `basis` | 1 |

A sentence can contain multiple error types, so these counts do not sum to 19. They describe the *human-assigned* reasons in the disagreement subset, not validated root causes.

## 5. Error-type matching across all items

- Exact agreement on the `error_type` set (including both blank): **74/100 (74%)**.
- This figure includes supported sentences with blank error types; therefore it should not be interpreted as an error-diagnosis accuracy rate for incorrect claims alone.
- Differences in error-type assignment may occur even if both judges agree on the overall label.

## 6. Interpretation and limitations

**Observed:** GPT-6 assigned `supported` to 84 items, versus 73 assigned `supported` by the human annotators. The three-class agreement rate was 81% (κ = 0.459); binary factual agreement was 83% (κ = 0.505).

**Possible explanation, not established causally:** The largest mismatches suggest the judge may have accepted the overall financial takeaway without imposing all qualifications required by the human annotations. `certainty`, `scope`, and `not_in_transcript` are the most frequently occurring human error types in disagreement items. However, inspection and adjudication of each relevant transcript are needed before concluding GPT-6 made the error.

**Key limitations:**

- There is no separately verified gold-standard label in this comparison; a human–LLM disagreement does not establish which is correct.
- The humans annotated disjoint sets; do not treat Labeler 1 vs. Labeler 2 agreement rates as a controlled comparison of their annotation quality.
- The labeling guidelines classify `partially_supported` as factually incorrect in the binary evaluation, which is why binary agreement differs from exact three-class agreement.
- This report analyzes the *original* GPT-6 judge pass, not a new run with revised labeling rules.

## 7. Suggested next steps

1. Adjudicate all 19 label disagreements against the matching transcript and the original written rules; record whether the final decision agrees with the human, GPT-6, or neither.
2. Separately examine error-type disagreements even when the overall labels match.
3. Treat these 100 items as a development set for instruction refinement; freeze the rubric and test on new, unseen sentences before claiming improvement.
4. Preserve the original GPT-6 labels and original human files as an auditable baseline.

## 8. Companion data files

- `human_gpt_comparison.csv` — all 100 aligned items and comparison fields.
- `human_gpt_disagreements.csv` — 19 mismatched items, with judge explanations and evidence excerpts.
- `human_gpt_metrics.csv` — agreement metrics by human labeler and combined.

