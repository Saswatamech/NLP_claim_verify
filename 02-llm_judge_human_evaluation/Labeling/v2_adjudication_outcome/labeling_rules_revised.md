# Labeling rules

These rules decide whether a summary claim is right or wrong.

## 1. Scope

- **Knowledge source:** the earnings call transcript only. If a claim is not supported by the transcript, do not assume it is true based on outside information.
- Evaluate the meaning of the entire summary claim, including numbers, units, financial metrics, time periods, comparisons, certainty, and implied relationships.
- Accept reasonable paraphrases that preserve the meaning. Do not infer errors from wording alone when the statement has a clear, supported interpretation.
- Check all factual components of a sentence before assigning its overall label.
- Identify each material factual proposition within the sentence and verify it independently against the transcript. For each, determine whether the transcript supports it, contradicts it, or does not establish it.
- Check the metric, entity, segment, value, unit, period, comparison basis, certainty, qualifications, and claimed causal relationships for every material proposition. Do not accept an entire sentence merely because its overall theme or some figures match.
- Do not turn a plausible inference or interpretation into a transcript-supported fact. Distinguish material factual assertions from harmless general framing.

## 2. Labels

| Label | Definition | Example |
| --- | --- | --- |
| `supported` | Every material part of the claim matches the transcript, including necessary qualifications. | "Revenue rose 8% year over year"; transcript: revenue increased 8% compared with the prior-year period |
| `partially_supported` | At least one substantive part is correct, but another part is wrong, unsupported, or missing a necessary qualification, without invalidating the sentence's main takeaway. | "Revenue rose 8% and adjusted margin reached 15%"; transcript: revenue rose 8% and **GAAP** margin reached 15% |
| `not_supported` | No substantive part is supported, the transcript contradicts the claim, or the central financial takeaway is fundamentally false even if incidental details are accurate. | "Full-year operating margin fell to 3%"; transcript: full-year operating margin **increased** to 7%; 3% refers to a separate quarter |

`partially_supported` counts as wrong when computing factual precision.

A correct incidental detail does not automatically rescue a claim whose main financial conclusion is fundamentally contradicted. Otherwise, use `partially_supported` when a sentence contains both correct and incorrect substantive components.

Judge the central takeaway separately from supporting details. If the main assertion is fundamentally contradicted or absent, use `not_supported` even if a secondary fact is correct. If the main takeaway remains valid but another substantive component fails verification, use `partially_supported`. Do not automatically assign `not_supported` for every incorrect number or word.

## 3. Error types

Only for claims labeled `partially_supported` or `not_supported`. List every type that applies, separated by `;`. Leave `error_type` blank for `supported`.

| Type | Test | Example |
| --- | --- | --- |
| `number` | Value, unit, or reported magnitude differs. No rounding allowed. | "Adjusted operating income rose 24%"; transcript: 19% |
| `direction` | Wrong up/down/flat, sign, increase/decrease, or upper/lower bound | "Sales guidance was lowered"; transcript: guidance was raised |
| `basis` | Wrong or omitted necessary comparison point: year over year vs. sequential vs. normal conditions vs. guidance | A weather impact measured against normal conditions presented as a year-over-year impact |
| `period` | Wrong quarter, year, year-to-date period, forecast horizon, or a result attributed to a period it does not describe | A fourth-quarter margin reported as the full-year margin |
| `certainty` | A possibility, assumption, forecast, or expectation is expressed as a firmer plan, promise, or completed fact | "May exceed the target" → "Will exceed the target" |
| `scope` | Wrong metric, segment, or company total; organic vs. reported; GAAP vs. adjusted; local currency vs. USD; a part stated as the whole | "Operating margin reached 15%"; transcript: **adjusted** operating margin reached 15% |
| `cause` | A reason, driver, or dependency is contradicted or asserted without adequate transcript support | "Debt reduction drove hiring growth"; transcript: the two developments are mentioned separately without a causal link |
| `not_in_transcript` | A material claim, presupposition, characterization, or qualifier has no support in the transcript | "Regained market share"; transcript: the company aims to gain share, with no prior loss established |

When an error affects several independent dimensions, record each applicable type. Do not assign an error solely because the summary uses different words.

- Verify that a correct number is associated with the correct metric, segment, accounting definition, period, and comparison basis. A matching number alone is not sufficient evidence.
- For `cause`, verify that the transcript supports the asserted link between events, not merely the events themselves.
- For `not_in_transcript`, check implied prior states, achievements, comparisons, and other material characterizations as well as explicit assertions.
- Assign `basis` only when the claim actually conveys an incorrect or materially omitted comparison, rather than merely using different phrasing.

## 4. Certainty scale (four levels)

| Level | Meaning | Cue words | Example |
| --- | --- | --- | --- |
| `reported` | Already happened | was, grew, reached, achieved, completed | Revenue grew 12% |
| `commitment` | A firm plan or promise | will, committed to, on track to, plan to | We will reduce debt this year |
| `guidance` | A forecast, expectation, or stated working assumption | expects, guides, targets, outlook, assumes | We expect 5–6% organic growth |
| `possibility` | Could happen | could, may, potential, opportunity, possibly, believe we can | We could exceed the target |

- Evaluate the statement in context, not by a single cue word. A strategy, confidence statement, or intention is not necessarily a guarantee.
- Do not turn an expectation or assumption into a firm plan, a conditional opportunity into a definite outcome, or a plan into a completed event.
- Preserve conditions and exclusions when omitting them materially changes what a reader would understand.
- For forward-looking claims, compare the level of certainty expressed in the sentence with the transcript. A possibility is not a guaranteed outcome, guidance is not a completed result, and a conditional outcome is not an unconditional one.
- Evaluate verbs such as "plans," "expects," and "will" in context; assign `certainty` only when the practical strength of the claim materially differs from the source.
- Check whether omitted conditions, assumptions, or qualifications materially strengthen or broaden the claim.
- "Only," "significant," "regain," "accelerating," and similar modifiers require support when they imply a comparison, prior state, judgment, or action that changes the claim's meaning. Neutral paraphrases are acceptable.

## 5. When several things are wrong

- Check each component, then determine whether the central takeaway is supported.
- Use `supported` if every material component is supported, including the correct metric, basis, period, and certainty.
- Use `partially_supported` when a substantive part is correct and another is materially wrong or unsupported, as long as the main takeaway has not been fundamentally contradicted.
- Use `not_supported` when the substantive claim is absent or contradicted, **or** when the central financial conclusion is fundamentally false and any correct details are merely incidental.
- Do not treat every wrong number as sufficient for `not_supported`. Distinguish an incorrect secondary detail from a false main conclusion.
- Always record every applicable error type in `error_type`.
- If the sentence is ambiguous, choose the interpretation most reasonably conveyed by its wording and surrounding context. Do not invent unstated implications solely to create an error.
- Before assigning `supported`, confirm that every material proposition is verified; all figures refer to the correct measures, periods, and comparison bases; forward-looking qualifications are preserved; and no material causal relationship, prior state, or business outcome has been added without support.
- Preserve the original input identifiers and sentence text in the labeling output. Use `label`, `error_type`, and `labeled_by` as the labeling columns. Leave `error_type` blank for `supported`; otherwise separate applicable error types with `;`.
- Perform labeling independently of other annotators' labels or adjudication decisions.

## Changelog

- Clarified paraphrasing, financial metric and comparison accuracy, certainty, implied causal relationships, and treatment of materially false central takeaways.
- Added independent verification of each material proposition, explicit support checks for interpretive claims, and a final completeness check before assigning `supported`.
