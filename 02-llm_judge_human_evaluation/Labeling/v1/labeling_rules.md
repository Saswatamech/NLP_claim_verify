# Labeling rules

These rules decide whether a summary claim is right or wrong. 

## 1. Scope

- **Knowledge source:** the transcript only (ECTSum transcripts).  If it isn't in the transcript, it is *not in transcript*, even if it is true in the real world.

## 2. Labels

| Label | Definition | Example |
| --- | --- | --- |
| `supported` | Every part matches the transcript | "Net sales were a record $429.8M, up 14%"  |
| `partially_supported` | The core fact is right, but at least one part is wrong or missing | "$500M more **targeted** for 2022"; transcript: "additional **opportunity**" |
| `not_supported` | The transcript doesn't say this, or says the opposite | "U.S. organic growth **+20 bps**"; transcript: a **decrease** of 20 bps |

`partially_supported` counts as wrong when computing factual precision.

## 3. Error types

Only for claims that are not supported. List every type that applies, separated by `;`.

| Type | Test | Example |
| --- | --- | --- |
| `number` | Value or unit differs. No rounding allowed | "Adjusted operating income up 24%"; transcript: 19% |
| `direction` | Wrong up/down/flat, or wrong sign | "U.S. organic growth +20 bps"; transcript: a decrease. "Cash flow was $249.8M"; transcript: cash *used* |
| `basis` | Wrong comparison point: year over year vs. sequential vs. vs. guidance | ~3% share-gain contribution (year over year) presented as behind the 11% sequential growth |
| `period` | Wrong quarter or year, a forecast's time frame dropped, or an effect placed in a period it can't affect | "helped by a 5.9% rate increase for 2022" credited to Q4 2021 results |
| `certainty` | The summary is higher on the certainty scale (section 4) than the transcript | "likely to begin in September" → "begins around September" |
| `scope` | Wrong segment or company total; organic vs. reported; local currency vs. USD; GAAP vs. adjusted; a part stated as the whole | "Revenue increased 1.9%" (that is organic growth) |
| `cause` | A reason or driver the transcript contradicts, or a dependency reversed | Growth presented as following from the margin forecast, when the margin follows from the growth  |
| `not_in_transcript` | Nothing in the transcript supports it | Company name "Mettler-Toledo" (never mentioned) |

## 4. Certainty scale (four levels)

| Level | Meaning | Cue words | Example |
| --- | --- | --- | --- |
| `reported` | Already happened | was, grew, reached, achieved, completed | Revenue grew 12% |
| `commitment` | A firm plan or promise | will, committed to, on track to, plan to | We will cut $500M this year |
| `guidance` | A formal forecast | expects, guides, targets, outlook | We expect 5–6% organic growth |
| `possibility` | Could happen | could, may, potential, opportunity, likely, believe we can | Potential to exceed $100B |

## 5. When several things are wrong

- `partially_supported` if at least one part is right; `not_supported` only if every part is wrong.
- Always record every error type in `error_type`.

## Changelog
