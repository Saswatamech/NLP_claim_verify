# Labeling rules

These rules decide whether a summary claim is right or wrong.

## 1. Scope

- **Knowledge source:** the earnings call transcript only. If a claim is not supported by the transcript, do not assume it is true based on outside information.
- Evaluate the meaning of the entire summary claim, including numbers, units, financial metrics, time periods, comparisons, certainty, and implied relationships.
- Accept reasonable paraphrases that preserve the meaning. Do not infer errors from wording alone when the statement has a clear, supported interpretation.
- Verify each material factual component independently against the transcript before assigning the overall label. Matching the general takeaway is not sufficient if a material component is unsupported.
- Match financial figures to the exact metric, reporting basis, unit, period, comparison, and applicable qualification. Do not use evidence for a related metric as support for a different one.

## 2. Labels

| Label | Definition | Example |
| --- | --- | --- |
| `supported` | Every material component of the claim matches the transcript, including necessary qualifications; no material component remains unverified. | "Revenue rose 8% year over year"; transcript: revenue increased 8% compared with the prior-year period |
| `partially_supported` | At least one substantive component is correct, but another is wrong, unsupported, or missing a material qualification, without fundamentally contradicting the central takeaway. | "Revenue rose 8% and adjusted margin reached 15%"; transcript: revenue rose 8% and **GAAP** margin reached 15% |
| `not_supported` | No substantive part is supported, the transcript contradicts the claim, or the central financial takeaway is fundamentally false even if incidental details are accurate. | "Full-year operating margin fell to 3%"; transcript: full-year operating margin **increased** to 7%; 3% refers to a separate quarter |

`partially_supported` counts as wrong when computing factual precision.

A correct incidental detail does not automatically rescue a claim whose main financial conclusion is fundamentally contradicted. Otherwise, use `partially_supported` when a sentence contains both correct and incorrect substantive components.

## 3. Error types

Only for claims labeled `partially_supported` or `not_supported`. List every type that applies, separated by `;`. Leave `error_type` blank for `supported`.

| Type | Test | Example |
| --- | --- | --- |
| `number` | Value, unit, or reported magnitude differs. No rounding allowed. | "Adjusted operating income rose 24%"; transcript: 19% |
| `direction` | Wrong up/down/flat, sign, increase/decrease, or upper/lower bound | "Sales guidance was lowered"; transcript: guidance was raised |
| `basis` | Wrong or omitted material comparison point: year over year vs. sequential vs. normal conditions vs. guidance; do not infer an unstated basis unless the context materially implies it | A weather impact measured against normal conditions presented as a year-over-year impact |
| `period` | Wrong quarter, year, year-to-date period, forecast horizon, or a result attributed to a period it does not describe | A fourth-quarter margin reported as the full-year margin |
| `certainty` | A possibility, condition, assumption, forecast, or expectation is stated with materially greater certainty, or as a completed fact | "May exceed the target" → "Will exceed the target" |
| `scope` | Wrong or materially omitted metric qualification, segment, or company total; organic vs. reported; GAAP vs. adjusted; basic vs. diluted; local currency vs. USD; a part stated as the whole | "Operating margin reached 15%"; transcript: **adjusted** operating margin reached 15% |
| `cause` | A reason, driver, or dependency is contradicted or asserted without adequate transcript support | "Debt reduction drove hiring growth"; transcript: the two developments are mentioned separately without a causal link |
| `not_in_transcript` | A material claim, presupposition, characterization, modifier, or qualifier lacks support in the transcript, even when related figures are accurate | "Regained market share"; transcript: the company aims to gain share, with no prior loss established |

When an error affects several independent dimensions, record each applicable type. Do not assign an error solely because the summary uses different words.

## 4. Certainty scale (four levels)

| Level | Meaning | Cue words | Example |
| --- | --- | --- | --- |
| `reported` | Already happened | was, grew, reached, achieved, completed | Revenue grew 12% |
| `commitment` | A firm plan or promise | will, committed to, on track to, plan to | We will reduce debt this year |
| `guidance` | A forecast, expectation, or stated working assumption | expects, guides, targets, outlook, assumes | We expect 5–6% organic growth |
| `possibility` | Could happen | could, may, potential, opportunity, possibly, believe we can | We could exceed the target |

- Evaluate the statement in context, not by a single cue word. A strategy, confidence statement, or intention is not necessarily a guarantee.
- Do not turn an expectation or assumption into a firm plan, a conditional opportunity into a definite outcome, or a plan into a completed event.
- Evaluate certainty separately for each outcome or condition within a claim. Preserve conditions and exclusions when omitting them materially changes what a reader would understand.
- "Only," "significant," "regain," "accelerating," and similar modifiers require support when they imply a comparison, prior state, judgment, or action that changes the claim's meaning. Neutral paraphrases are acceptable.

## 5. When several things are wrong

- Check each material component separately, including numbers, metric definitions, comparisons, qualifications, certainty, and causal or qualitative assertions; then determine whether the central takeaway is supported.
- Use `supported` only if every material component is supported, including the correct metric, basis, period, certainty, and necessary qualifications. Do not overlook a secondary factual error because the overall narrative is accurate.
- Use `partially_supported` when a substantive part is correct and another is materially wrong or unsupported, as long as the main takeaway has not been fundamentally contradicted.
- Use `not_supported` when the substantive claim is absent or contradicted, **or** when the central financial conclusion is fundamentally false and any correct details are merely incidental.
- Do not treat every wrong number or omitted qualification as sufficient for `not_supported`. Use `partially_supported` for an otherwise substantiated claim with a material secondary error; reserve `not_supported` for an absent, contradicted, or fundamentally false central claim.
- Always record every applicable error type in `error_type`.
- If the sentence is ambiguous, choose the interpretation most reasonably conveyed by its wording and surrounding context. Do not invent unstated implications solely to create an error.

## Changelog

- Clarified paraphrasing, financial metric and comparison accuracy, certainty, implied causal relationships, and treatment of materially false central takeaways.
- Required component-level verification, exact metric and qualification matching, and explicit checks for conditional language and unsupported modifiers.
