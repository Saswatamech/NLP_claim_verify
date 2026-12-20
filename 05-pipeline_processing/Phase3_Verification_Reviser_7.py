"""Phase 3: Verification Pipeline & Reviser (v3).
Run top to bottom, or cell by cell in IntelliJ/PyCharm (# %% cells, Scientific mode).
Set OPENAI_API_KEY in the environment; never hard-code it.

Changes vs v6 (v7):
  * the LLM correction now audits EVERY sentence against the full numbered transcript (v6 only ran on sentences the
    verifier had flagged, and the verifier misses most of what the judge flags)
  * prompts carry the labeling rubric (8 error types, deletion of unsupported modifiers/clauses, keep hedges)
  * gate accepts a fix the independent judge confirmed even when no verifier flag changed; number gate is value-based
  * period injection is OFF by default (a missing period is not an error under the labeling rules)
  * new statuses: rejected_by_judge; extra columns llm_error_types / judge_resolved / judge_new_errors

Changes vs v5 (v6):
  * retrieves up to 8 diverse passages per claim instead of 3
  * adds transcript-grounded LLM correction for factual errors and an independent correction judge
  * allows numeric changes only when the replacement number appears in retrieved transcript evidence
  * re-verifies every candidate and rejects regressions; abstains when evidence or judge is unavailable
  * removes all hard-coded credentials; reads OPENAI_API_KEY from the environment

Changes retained from v4 (v5):
  * MISSING_TIMEFRAME is no longer raised when the period is named in the headline ("Record Q1 results: ...",
    "Strong First Quarter Performance: ..."): the verifier now applies the same whole-summary rule as the reviser

Changes vs v3 (v4):
  * verdict: CONTRADICTED from NLI only when no retrieved passage entails the claim (v3 took max(entail) and
    max(contra) over different passages, so ~half the "contradicted" claims were also strongly entailed)
  * do_no_harm gate compares verdict SHARES, not raw counts, so a different claim split on re-extraction
    (non-deterministic LLM) no longer reverts a good revision
  * IMPLICIT_PERIOD_RE no longer treats "quarterly" / "annual" ("quarterly dividend") as a named period
  * full run prints revision_status / gate_reason counts

Changes vs v2 (v3):
  * removed the hard-coded OPENAI_API_KEY line (it also overrode the real environment variable)
  * inject_timeframe(): stops before trailing prepositional phrases ("at an average price ...") and
    refuses insertions that would land right before "of / than / to / and ..." (fluency guard)
  * revise_summary(): a refused insertion (unchanged body) is no longer logged as a change
  * new sanity tests covering the "less than 75% in Q4 2020 of economic book value" failure"""

# %% [markdown]
# # Phase 3.6: Verification Pipeline & Reviser (Weeks 4-5)
#
# Input: `master_sentences.csv` (`summary_sentence` + `doc_id`) and the numbered transcripts (`transcripts_numbered/<doc_id>.txt`, one `[n] sentence` per line).
#
# ```
# summary_sentence ──► 1. Claim Extractor ──► claim tuples (JSON)
#                                    │
# transcript ──► 2. Evidence Retriever (BM25 + dense, RRF) ──► top-8 passages / claim
#                                    │
#                      3. Verification Engine (NLI + attribute checks) ──► verdict + flags
#                                    │
#                      4. Targeted Reviser ──► rewritten sentence ──► re-verified (closed loop)
# ```
#
# | Component | What it does | Models |
# |---|---|---|
# | Claim Extractor | structured-JSON prompting -> atomic claims; numbers / timeframe / certainty / direction are then **re-derived deterministically from the claim text** so an LLM cannot invent attributes | OpenAI chat model (default) or Qwen2.5-Instruct (HF); rule-based fallback |
# | Evidence Retriever | BM25 + dense embeddings fused with Reciprocal Rank Fusion, 3-sentence windows, top-3 non-overlapping passages | EmbeddingGemma or Qwen3-Embedding; TF-IDF/LSA fallback |
# | Verification Engine | NLI entailment/contradiction per passage **plus** attribute checks (numbers, timeframe, certainty, direction, unseen terms) | DeBERTa-v3 NLI; lexical fallback |
# | Targeted Reviser | (a) injects a missing timeframe, (b) turns overstated certainty into modals (`will bring` -> `could bring`); re-verifies the result | rules |
#
# **Verdicts:** `SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`. **Revisable flags:** `MISSING_TIMEFRAME`, `OVERSTATED_CERTAINTY`. Contradicted/unsupported claims are *not* silently rewritten; they are routed to review.

# %%
# pip install pandas numpy scikit-learn tqdm            # required
# pip install torch transformers sentence-transformers   # optional: LLM extractor, dense retriever, NLI
# pip install openai                                     # optional: OpenAI as claim extractor
import os, re, json, math, time, warnings, collections
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x
import importlib.util
def _has(m): return importlib.util.find_spec(m) is not None
HAS_TORCH, HAS_TRANSFORMERS = _has("torch"), _has("transformers")
HAS_ST, HAS_OPENAI = _has("sentence_transformers"), _has("openai")
print(dict(torch=HAS_TORCH, transformers=HAS_TRANSFORMERS, sentence_transformers=HAS_ST, openai=HAS_OPENAI))

# %%
# =====================================================================
# CONFIG
# =====================================================================
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))   # paths below are relative to this file
MASTER_CSV     = "master_sentences.csv"
TRANSCRIPT_DIR = "transcripts_numbered"
OUT_DIR        = "phase3_outputs"
DOC_FILTER     = None        # e.g. ["AA_q3_2021"] to run a subset; None = every doc
DEMO_DOC       = "AA_q3_2021" # transcript used for the walk-through cells
MAX_ROWS       = None        # e.g. 50 for a quick smoke test

# ---- 1. claim extractor ----
CLAIM_BACKEND        = "openai"                      # "openai" | "hf" | "rules"
CLAIM_HF_MODEL       = "Qwen/Qwen2.5-3B-Instruct"    # Qwen2.5-7B-Instruct is better if you have the VRAM.
                                                     # Avoid the 1.5B model: it wrote some of the summaries being checked.
CLAIM_HF_REQUIRE_GPU = True                          # on CPU-only machines fall back to rules (LLM would be very slow)
CLAIM_OPENAI_MODEL   = "gpt-4o-mini"                 # any chat model you have access to (e.g. "gpt-4o", "gpt-4.1-mini")
OPENAI_BASE_URL      = None                          # only for Azure / proxy / compatible servers, else leave None
# The API key is read from the OPENAI_API_KEY environment variable. Set it before launching the IDE / in the run
# configuration's environment variables (don't hard-code it and don't commit it to git).

# ---- 2. retriever ----
EMBED_BACKEND = "embeddinggemma"                     # "embeddinggemma" | "qwen3" | "lsa"
EMBED_MODELS  = {"embeddinggemma": "google/embeddinggemma-300m",   # gated: accept licence on HF + `huggingface-cli login`
                 "qwen3": "Qwen/Qwen3-Embedding-0.6B"}
TOP_K, WINDOW, STRIDE = 8, 3, 1                      # retrieve a broader evidence set; RRF still removes near-duplicates
CANDIDATES, RRF_K     = 60, 60
W_BM25, W_DENSE       = 1.0, 1.0
MAX_PASSAGE_OVERLAP   = 1

# ---- 4. evidence-grounded correction + independent judge ----
ENABLE_LLM_CORRECTION = True
REVISION_BACKEND = "openai"
REVISION_MODEL = os.getenv("REVISION_MODEL", "gpt-4.1-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", REVISION_MODEL)
MAX_EVIDENCE_SENTENCES = 18
MIN_CORRECTION_CONFIDENCE = 0.75
CORRECT_ALL_SENTENCES  = True      # True: audit every sentence (needed for errors the verifier cannot see); False: only flagged ones
FULL_TRANSCRIPT_CONTEXT = True     # True: correction model and judge read the whole numbered transcript, like the evaluation judge
MAX_CONTEXT_CHARS = 150_000        # longer transcripts fall back to the retrieved evidence only
ENABLE_TIMEFRAME_INJECTION = False # a missing period is not an error under the labeling rules; injected periods caused false-positive edits
# NOTE: use a JUDGE_MODEL different from REVISION_MODEL (env vars), and never the model/prompt you use for evaluation, or the score becomes circular.

# ---- 3. verifier ----
NLI_BACKEND = "hf"                                   # "hf" | "lexical"
NLI_MODEL   = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
ENTAIL_TAU  = 0.50                                   # NLI entailment needed for SUPPORTED
LEX_TAU     = 0.60                                   # same, for the lexical fallback (token coverage)
CONTRA_TAU  = 0.60                                   # NLI contradiction => CONTRADICTED
NUM_TOL_APPROX = 0.05                                # "about / nearly $100 million": relative tolerance. Otherwise numbers must agree to the stated precision

# ---- 5. deterministic reviser ----
REVISE_MIN_ENTAIL_SOFT = 0.30                        # an overstated claim is still revised if its content is at least this supported
os.makedirs(OUT_DIR, exist_ok=True)

# %%
# =====================================================================
# DATA: master sentences + numbered transcripts
# =====================================================================
LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*\S)\s*$")
DOC_RE  = re.compile(r"^(?P<ticker>[A-Za-z0-9.]+)_q(?P<q>[1-4])_(?P<year>\d{4})$")

def load_transcript(doc_id):
    path = Path(TRANSCRIPT_DIR) / f"{doc_id}.txt"
    sents = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE_RE.match(line)
        if m:
            sents.append((int(m.group(1)), m.group(2)))
        elif line.strip() and sents:                      # continuation line
            sents[-1] = (sents[-1][0], sents[-1][1] + " " + line.strip())
    return sents

def parse_doc_id(doc_id):
    m = DOC_RE.match(doc_id)
    if not m: return {"ticker": doc_id, "quarter": None, "year": None, "period": None}
    q, y = int(m["q"]), int(m["year"])
    return {"ticker": m["ticker"], "quarter": q, "year": y, "period": f"Q{q} {y}"}

master = pd.read_csv(MASTER_CSV)
if DOC_FILTER: master = master[master.doc_id.isin(DOC_FILTER)]
if MAX_ROWS:   master = master.head(MAX_ROWS)
master = master.reset_index(drop=True)
print(f"{len(master)} summary sentences | {master.doc_id.nunique()} transcripts | models: {master.model.value_counts().to_dict()}")
missing = [d for d in master.doc_id.unique() if not (Path(TRANSCRIPT_DIR) / f"{d}.txt").exists()]
if missing:
    print(f"[WARN] {len(missing)} transcript(s) not found in '{TRANSCRIPT_DIR}/' -> their rows are skipped: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    master = master[~master.doc_id.isin(missing)].reset_index(drop=True)
print(f"usable: {len(master)} sentences across {master.doc_id.nunique()} transcripts")
if master.empty:
    raise SystemExit(f"No transcripts found. Put the .txt files (e.g. AA_q3_2021.txt) in '{Path(TRANSCRIPT_DIR).resolve()}' "
                     f"or set TRANSCRIPT_DIR in the CONFIG cell to the folder that holds them.")

# %%
# =====================================================================
# ATTRIBUTE NORMALISER: tokens, numbers, timeframes, certainty, direction
# (shared by the extractor AND the verifier, so claim and evidence are compared on the same terms)
# =====================================================================
STOP = set("""a an the of to in on for and or but with by at from as is are was were be been being that this these those it its
their our we they he she his her than then also which who whom while about into over under after before during up down out per
more most such not no so very just there here has have had do does did can could may might will would should shall company
""".split())

def stem(w):
    for suf in ("ing", "ed", "es", "s", "ly"):
        if len(w) > 4 and w.endswith(suf):
            w = w[:-len(suf)]; break
    return w.rstrip("e") if len(w) > 4 else w

def tokens(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())

def content_stems(text, drop_numbers=True):
    out = []
    for t in tokens(text):
        if t in STOP: continue
        if drop_numbers and t[0].isdigit(): continue
        out.append(stem(t))
    return out

def coverage(claim_text, passage_text):
    c = set(content_stems(claim_text)); p = set(content_stems(passage_text))
    return len(c & p) / len(c) if c else 0.0

# ---------------- numbers ----------------
SCALE = {"m": 1e6, "b": 1e9, "k": 1e3, "t": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mm": 1e6, "thousand": 1e3, "trillion": 1e12}
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<cur>[$€£])?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(?!(?:st|nd|rd|th)\b)"
    r"(?P<unit>[mbkt](?![A-Za-z0-9])|\s?(?:%|percent\b|billion\b|million\b|thousand\b|trillion\b|bn\b|mm\b|bps\b|basis points\b|x\b|-?\s?(?:year|day|month)s?\b))?",
    re.I)
APPROX_RE = re.compile(r"(about|approximately|roughly|around|nearly|almost|over|more than|under|less than|~)\s*$", re.I)

def extract_numbers(text):
    raw = []
    for m in NUM_RE.finditer(text):
        num, cur = m["num"], m["cur"]
        unit = (m["unit"] or "").strip().lower().lstrip("-").strip()   # "$755M" -> unit "m"
        val = float(num.replace(",", ""))
        if not cur and not unit and "," not in num and "." not in num and len(num) == 4 and 1900 <= val <= 2100:
            continue                                                # a year -> timeframe, not a quantity
        dec = len(m["num"].split(".")[1]) if "." in m["num"] else 0
        raw.append(dict(raw=m.group(0).strip(), value=val, cur=cur, unit=unit, span=(m.start(), m.end()), dec=dec,
                        approx=bool(APPROX_RE.search(text[max(0, m.start() - 16):m.start()]))))
    # ranges: "$2.0-2.5 billion", "4-6%": the first bound inherits unit/currency from the second
    for a, b in zip(raw, raw[1:]):
        between = text[a["span"][1]:b["span"][0]].strip().lower()
        if between in ("-", "–", "—", "to") and not a["unit"] and (b["unit"] or b["cur"]):
            a["unit"] = a["unit"] or b["unit"]; a["cur"] = a["cur"] or b["cur"]
            b["cur"] = b["cur"] or a["cur"]
    out = []
    for n in raw:
        u = n["unit"]
        kind = "pct" if u in ("%", "percent") else "bps" if u in ("bps", "basis points") else "usd" if n["cur"] else "num"
        out.append(dict(raw=n["raw"], value=n["value"] * SCALE.get(u, 1), kind=kind, approx=n["approx"], span=n["span"],
                        step=SCALE.get(u, 1) * 10.0 ** (-n["dec"]),          # size of the last stated digit: $728 million -> 1e6
                        unit_word=u if u.endswith(("year", "years", "day", "days", "month", "months")) else ""))
    return out

def kinds_compatible(a, b): return a == b or {a, b} == {"usd", "num"}

def numbers_match(a, b):
    """Equal at the precision both sides state ($1.4 billion ~ $1.45 billion, but $812 million != $822 million)."""
    if not kinds_compatible(a["kind"], b["kind"]): return False
    diff = abs(a["value"] - b["value"])
    if a["approx"] or b["approx"]:
        return diff <= NUM_TOL_APPROX * max(abs(a["value"]), abs(b["value"]), 1e-9)
    return diff <= 0.5 * max(a["step"], b["step"]) * (1 + 1e-9)

def number_context_in(text, num, sentence):
    """Do the words right next to this number in `text` also occur in `sentence`? (guards against coincidental equal numbers)"""
    before = content_stems(text[:num["span"][0]]); after = content_stems(text[num["span"][1]:])
    window = before[-2:] if before else after[:2]
    return bool(set(window) & set(content_stems(sentence)))

# ---------------- timeframes ----------------
ORDQ = {"first": 1, "second": 2, "third": 3, "fourth": 4}
TF_QUARTER = re.compile(r"\b(?:(first|second|third|fourth)[- ]quarter|Q([1-4]))\b(?:\s+(?:of\s+)?(?:fiscal\s+)?(?:FY)?\s?'?((?:19|20)\d{2}))?", re.I)
TF_HALF    = re.compile(r"\b(?:(first|second)\s+half|H([12]))\b(?:\s+of\s+((?:19|20)\d{2}))?", re.I)
TF_FY      = re.compile(r"\b(?:full[- ]year|FY\s?'?((?:19|20)?\d{2}))", re.I)
TF_YEAR    = re.compile(r"(?<![\d$.,])\b(?:19|20)\d{2}\b(?![\d.,]\d)")
TF_REL     = re.compile(r"\b(this year|next year|last year|current quarter|next quarter|prior quarter|prior year|first nine months|nine months|year[- ]to[- ]date|ytd|remainder of the year)\b", re.I)
TF_CMP     = re.compile(r"\b(sequentially|year[- ]over[- ]year|yoy|year[- ]on[- ]year)\b", re.I)
TODAY_RE   = re.compile(r"\b(today|earlier today|this morning|yesterday|this week|this month|last month|earlier this month|just announced|we announced)\b", re.I)

def extract_timeframes(text):
    """-> dict(atoms=set of canonical period atoms, explicit=bool, cmp=set). 'Q3 2021' gives {'Q3','2021'}."""
    atoms, cmpset = set(), set()
    for m in TF_QUARTER.finditer(text):
        q = ORDQ[m.group(1).lower()] if m.group(1) else int(m.group(2))
        atoms.add(f"Q{q}")
        if m.group(3): atoms.add(m.group(3))
    for m in TF_HALF.finditer(text):
        h = (1 if m.group(1).lower() == "first" else 2) if m.group(1) else int(m.group(2))
        atoms.add(f"H{h}")
        if m.group(3): atoms.add(m.group(3))
    for m in TF_FY.finditer(text):
        atoms.add("FY")
        if m.group(1): atoms.add(("20" + m.group(1)) if len(m.group(1)) == 2 else m.group(1))
    for m in TF_YEAR.finditer(text): atoms.add(m.group(0))
    for m in TF_REL.finditer(text): atoms.add("rel:" + re.sub(r"[- ]+", " ", m.group(1).lower()))
    for m in TF_CMP.finditer(text):
        k = m.group(1).lower(); cmpset.add("sequential" if k.startswith("seq") else "yoy")
    return dict(atoms=atoms, explicit=bool(atoms), cmp=cmpset)

# ---------------- certainty / direction / tense ----------------
STRONG_RE = re.compile(r"\b(will|is going to|are going to|is set to|are set to|is bound to|are bound to|is certain to|is sure to|"
                       r"guarantee[sd]?|ensure[sd]?|definitely|certainly|undoubtedly|surely|inevitabl[ey]|unquestionabl[ey])\b", re.I)
HEDGE_RE  = re.compile(r"\b(could|may|might|should|expect(?:s|ed|ing)?|anticipat\w+|believe[sd]?|aim(?:s|ed|ing)?|ambition|intend\w*|"
                       r"potential(?:ly)?|possibl[ey]|likely|probabl[ey]|hope[sd]?|estimate[sd]?|if|assuming|subject to|seek(?:s|ing)?|"
                       r"look(?:s|ing)? to|positioned to|poised to|plan(?:s|ned)? to|we think)\b", re.I)
UP_RE   = re.compile(r"\b(increas\w*|rose|rise[sn]?|rising|grew|grow\w*|up|higher|improv\w*|gain\w*|climb\w*|jump\w*|surg\w*|expand\w*|boost\w*|doubl\w*|rall\w+)\b", re.I)
DOWN_RE = re.compile(r"\b(decreas\w*|fell|fall\w*|declin\w*|down|lower|drop\w*|cut|cuts|reduc\w*|shrank|shrink\w*|weaker|decelerat\w*)\b", re.I)
PAST_RE = re.compile(r"\b(rose|fell|grew|posted|reported|reached|delivered|generated|increased|decreased|declined|dropped|redeemed|announced|"
                     r"completed|achieved|recorded|saw|was|were|had|totaled|cost|jumped|climbed|improved|expanded|launched|initiated|"
                     r"authorized|started|paid|returned|earned|certified|cut|raised|reaffirmed|reiterated|ended|came in|declared)\b", re.I)
METRIC_RE = re.compile(r"\b(revenue|sales|ebitda|eps|earnings|income|margin|cash|debt|dividend|repurchase|buyback|guidance|capex|"
                       r"capital expenditure|backlog|volume|shipment|price|cost|growth|orders|bookings|affo|ffo|profit|leverage|"
                       r"outlook|forecast|production|capacity|occupancy|collections|rent)s?\b", re.I)

def certainty_of(text):
    if HEDGE_RE.search(text): return "hedged"
    return "strong" if STRONG_RE.search(text) else "neutral"

def direction_of(text):
    u, d = bool(UP_RE.search(text)), bool(DOWN_RE.search(text))
    return "up" if u and not d else "down" if d and not u else None

def tense_of(text):
    if STRONG_RE.search(text) or HEDGE_RE.search(text): return "future"
    return "past" if PAST_RE.search(text) else "present"

print(extract_numbers("net debt of $2.0-2.5 billion, up 10% sequentially, 86,000 metric tons in Q3 2021, 2026 bonds"))
print(extract_timeframes("fourth quarter of 2021, full year 2022, sequentially"))

# %%
# =====================================================================
# 1. CLAIM EXTRACTOR  (structured JSON prompting + deterministic attribute normalisation)
# =====================================================================
CLAIM_SYSTEM = "You are a precise information-extraction engine. Reply with a single valid JSON object and nothing else."
CLAIM_PROMPT = """Break the SUMMARY SENTENCE below into atomic, self-contained factual claims.

Rules:
- Each claim states ONE checkable fact. Resolve pronouns ("it", "the company") using the sentence itself.
- Copy numbers, units, names and certainty words (will, could, expects, may ...) VERBATIM. Never add information that is not in the sentence.
- "timeframe": the period the claim refers to, exactly as written (e.g. "Q3", "2022", "sequentially"), else null.
- "certainty": "definite" (stated as fact), "hedged" (could / may / expects / aims ...), or "unspecified".
- A leading headline label before a colon is part of the summary; extract a claim from it only if it states a fact.

Return JSON with this schema:
{"claims": [{"text": str, "subject": str, "predicate": str, "metric": str|null, "value": str|null, "timeframe": str|null, "certainty": "definite"|"hedged"|"unspecified"}]}

Example
SUMMARY SENTENCE: Alcoa cut costs by 5% and will open a new smelter, which could add 100,000 tons.
{"claims": [
 {"text": "Alcoa cut costs by 5%", "subject": "Alcoa", "predicate": "cut", "metric": "costs", "value": "5%", "timeframe": null, "certainty": "definite"},
 {"text": "Alcoa will open a new smelter", "subject": "Alcoa", "predicate": "will open", "metric": "smelter", "value": null, "timeframe": null, "certainty": "definite"},
 {"text": "The new smelter could add 100,000 tons", "subject": "new smelter", "predicate": "could add", "metric": "capacity", "value": "100,000 tons", "timeframe": null, "certainty": "hedged"}
]}

SUMMARY SENTENCE: <<SENTENCE>>
"""

class HFClaimLLM:
    def __init__(self, name):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = dict(device_map="auto") if torch.cuda.is_available() else {}
        try:    self.model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", **kw)
        except TypeError: self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", **kw)
        self.model.eval()
    def __call__(self, prompt):
        msgs = [{"role": "system", "content": CLAIM_SYSTEM}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=450, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

class OpenAIClaimLLM:
    def __init__(self, name, base_url=None):
        from openai import OpenAI
        self.client, self.name = OpenAI(base_url=base_url) if base_url else OpenAI(), name   # key from OPENAI_API_KEY
        # optional parameters, dropped one by one if the model rejects them (e.g. reasoning models: no temperature=0)
        self.params = dict(temperature=0, response_format={"type": "json_object"})
    def __call__(self, prompt):
        msgs = [{"role": "system", "content": CLAIM_SYSTEM}, {"role": "user", "content": prompt}]
        for _ in range(len(self.params) + 1):
            try:
                r = self.client.chat.completions.create(model=self.name, messages=msgs, **self.params)
                return r.choices[0].message.content
            except Exception as e:
                msg = str(e).lower()
                bad = [k for k in self.params if k in msg or (k == "response_format" and "json" in msg)]
                if not bad: raise
                for k in bad:                              # remember it, so later calls don't repeat the failed request
                    self.params.pop(k, None)
                    print(f"[INFO] model '{self.name}' rejected '{k}'; continuing without it")
        r = self.client.chat.completions.create(model=self.name, messages=msgs)
        return r.choices[0].message.content

def build_claim_llm():
    if CLAIM_BACKEND == "rules": return None
    try:
        if CLAIM_BACKEND == "openai":
            if not HAS_OPENAI: raise RuntimeError("openai package not installed (pip install openai)")
            if not os.environ.get("OPENAI_API_KEY"): raise RuntimeError("OPENAI_API_KEY environment variable is not set")
            return OpenAIClaimLLM(CLAIM_OPENAI_MODEL, OPENAI_BASE_URL)
        if CLAIM_BACKEND == "hf":
            if not (HAS_TORCH and HAS_TRANSFORMERS): raise RuntimeError("torch/transformers not installed")
            import torch
            if CLAIM_HF_REQUIRE_GPU and not torch.cuda.is_available(): raise RuntimeError("no GPU (set CLAIM_HF_REQUIRE_GPU=False to force CPU)")
            return HFClaimLLM(CLAIM_HF_MODEL)
    except Exception as e:
        print(f"[WARN] LLM claim extractor unavailable ({e}); using the rule-based extractor.")
    return None

def parse_claims_json(text):
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s: return None
    try: obj = json.loads(text[s:e + 1])
    except Exception: return None
    claims = obj.get("claims") if isinstance(obj, dict) else None
    if not isinstance(claims, list): return None
    return [c for c in claims if isinstance(c, dict) and isinstance(c.get("text"), str) and len(c["text"].split()) >= 3]

# ---------------- sentence / clause splitting (rule-based) ----------------
ABBR = ("Inc.", "Corp.", "Co.", "Ltd.", "U.S.", "U.K.", "Mr.", "Ms.", "Dr.", "vs.", "No.", "St.")
def split_sentences(text):
    t = text.strip()
    for a in ABBR: t = t.replace(a, a.replace(".", "<DOT>"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", t)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]

def split_headline(sentence):
    """'Record quarter: Alcoa posted ...' -> ('Record quarter', 'Alcoa posted ...')"""
    m = re.match(r"^([^:]{3,100}?):\s+(.+)$", sentence)
    if m and len(m.group(1).split()) <= 12 and not re.search(r"[$%]", m.group(1)): return m.group(1), m.group(2)
    return "", sentence

def split_summary(summary):
    segs = []
    for i, s in enumerate(split_sentences(summary)):
        prefix, body = split_headline(s) if i == 0 else ("", s)
        segs.append(dict(idx=i, text=s, prefix=prefix, body=body))
    return segs

CLAUSE_SPLIT = re.compile(r";\s+|\s+[—–]\s+|,\s+(?:but|while|whereas|though|although|and)\s+(?=[a-z])|,\s+(?=(?:with|driven by|due to)\s)")
def split_clauses(body):
    parts = [p.strip(" ,") for p in CLAUSE_SPLIT.split(body.rstrip(". ")) if p and p.strip(" ,")]
    merged = []
    for p in parts:                                   # glue fragments (e.g. list tails) back to the previous clause
        if merged and len(p.split()) < 5: merged[-1] += ", " + p
        else: merged.append(p)
    return merged or [body.rstrip(". ")]

def finalize_claim(text, claim_id, sentence_id, sent_idx, is_headline=False, llm_fields=None):
    llm_fields = llm_fields or {}
    nums, tf = extract_numbers(text), extract_timeframes(text)
    return dict(claim_id=claim_id, sentence_id=sentence_id, sent_idx=sent_idx, text=text, is_headline=is_headline,
                subject=llm_fields.get("subject"), predicate=llm_fields.get("predicate"),
                metric=llm_fields.get("metric") or (METRIC_RE.search(text).group(1).lower() if METRIC_RE.search(text) else None),
                numbers=nums, timeframe_atoms=sorted(tf["atoms"]), has_explicit_timeframe=tf["explicit"], cmp_basis=sorted(tf["cmp"]),
                certainty=certainty_of(text), direction=direction_of(text), tense=tense_of(text))

def extract_claims(sentence_id, summary, llm=None):
    segs = split_summary(summary)
    out, n = [], 0
    llm_claims = None
    if llm is not None:
        try:
            llm_claims = parse_claims_json(_llm_cached(CLAIM_PROMPT.replace("<<SENTENCE>>", summary)) if llm is LLM else llm(CLAIM_PROMPT.replace("<<SENTENCE>>", summary)))
        except Exception as e:
            print(f"[WARN] LLM extraction failed for {sentence_id}: {e}")
    if llm_claims:
        src = set(content_stems(summary, drop_numbers=False))
        for c in llm_claims:
            cs = content_stems(c["text"], drop_numbers=False)
            if not cs or sum(t in src for t in cs) / len(cs) < 0.6: continue          # reject content the LLM invented
            scores = [len(set(cs) & set(content_stems(s["text"]))) / max(len(set(cs)), 1) for s in segs]
            si = int(np.argmax(scores))
            is_head = bool(segs[si]["prefix"]) and coverage(c["text"], segs[si]["prefix"]) > coverage(c["text"], segs[si]["body"])
            n += 1; out.append(finalize_claim(c["text"].strip(), f"{sentence_id}_c{n}", sentence_id, si, is_head, c))
    if not out:                                                                         # rule-based fallback
        for s in segs:
            if s["prefix"] and len(content_stems(s["prefix"])) >= 3:
                n += 1; out.append(finalize_claim(s["prefix"], f"{sentence_id}_c{n}", sentence_id, s["idx"], True))
            for cl in split_clauses(s["body"]):
                if len(content_stems(cl)) < 2: continue
                n += 1; out.append(finalize_claim(cl, f"{sentence_id}_c{n}", sentence_id, s["idx"], False))
    for c in out:                                   # a claim inherits a period named elsewhere in its own sentence
        c["sentence_has_timeframe"] = summary_has_period(summary)   # whole summary, headline included: the rule the reviser applies
    return out

LLM = build_claim_llm()

class JSONChatClient:
    """Small OpenAI-compatible JSON client. API keys are read only from environment."""
    def __init__(self, model, base_url=None):
        if not HAS_OPENAI:
            raise RuntimeError("openai package is not installed; run pip install openai")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url) if base_url else OpenAI()
        self.model = model

    def json(self, system, user):
        kwargs = dict(model=self.model, messages=[{"role":"system","content":system},
                                                   {"role":"user","content":user}])
        try:
            r = self.client.chat.completions.create(**kwargs, response_format={"type":"json_object"})
        except Exception as e:
            # Some compatible endpoints do not implement JSON response_format.
            if "response_format" not in str(e).lower() and "json" not in str(e).lower():
                raise
            r = self.client.chat.completions.create(**kwargs)
        raw = r.choices[0].message.content or "{}"
        a, b = raw.find("{"), raw.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("Model did not return a JSON object")
        return json.loads(raw[a:b+1])

_CORRECTION_CLIENT = None
_JUDGE_CLIENT = None
def correction_client():
    global _CORRECTION_CLIENT
    if _CORRECTION_CLIENT is None: _CORRECTION_CLIENT = JSONChatClient(REVISION_MODEL, OPENAI_BASE_URL)
    return _CORRECTION_CLIENT
def judge_client():
    global _JUDGE_CLIENT
    if _JUDGE_CLIENT is None: _JUDGE_CLIENT = JSONChatClient(JUDGE_MODEL, OPENAI_BASE_URL)
    return _JUDGE_CLIENT

_LLM_CACHE = {}
def _llm_cached(prompt):
    if prompt not in _LLM_CACHE: _LLM_CACHE[prompt] = LLM(prompt)
    return _LLM_CACHE[prompt]
def prefetch_claims(summaries, workers=8):
    """Run the (network-bound) OpenAI extraction calls concurrently; later calls then hit the cache."""
    if LLM is None or CLAIM_BACKEND != "openai": return
    from concurrent.futures import ThreadPoolExecutor
    todo = [CLAIM_PROMPT.replace("<<SENTENCE>>", s) for s in dict.fromkeys(summaries)]
    def one(p):
        try: _llm_cached(p)
        except Exception as e: print(f"[WARN] prefetch failed: {e}")
    with ThreadPoolExecutor(workers) as ex: list(tqdm(ex.map(one, todo), total=len(todo), desc="LLM claim extraction"))
print("claim extractor:", ("LLM -> " + (CLAIM_HF_MODEL if CLAIM_BACKEND == "hf" else CLAIM_OPENAI_MODEL)) if LLM else "rule-based")

# %%
# =====================================================================
# 2. EVIDENCE RETRIEVER: BM25 + dense (RRF fusion), top-3 passages per claim
# =====================================================================
class BM25:
    """Okapi BM25 (self-contained, no extra dependency)."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs); self.dl = np.array([len(d) for d in docs], float); self.avg = self.dl.mean() if self.N else 1.0
        self.post, df = collections.defaultdict(list), collections.Counter()
        for i, d in enumerate(docs):
            for t, c in collections.Counter(d).items():
                self.post[t].append((i, c)); df[t] += 1
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}
    def scores(self, q):
        s = np.zeros(self.N)
        for t in set(q):
            if t not in self.post: continue
            for i, c in self.post[t]:
                s[i] += self.idf[t] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
        return s

def bm25_tokens(text):
    return [stem(t) for t in tokens(text) if t not in STOP]       # keeps numbers: "728" is a strong exact-match signal

class DenseEncoder:
    """EmbeddingGemma / Qwen3-Embedding via sentence-transformers; TF-IDF+SVD (LSA) fallback."""
    def __init__(self, backend):
        self.backend, self.model, self.kind = backend, None, "lsa"
        if backend in EMBED_MODELS:
            try:
                if not HAS_ST: raise RuntimeError("sentence-transformers not installed")
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBED_MODELS[backend]); self.kind = "st"
            except Exception as e:
                print(f"[WARN] dense model '{backend}' unavailable ({e}); falling back to TF-IDF/LSA vectors.")
        print("dense retriever:", EMBED_MODELS.get(backend) if self.kind == "st" else "TF-IDF + SVD (LSA fallback)")
    def _docs(self, texts):
        m = self.model
        if hasattr(m, "encode_document"): return m.encode_document(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        if self.backend == "embeddinggemma": texts = ["title: none | text: " + t for t in texts]
        return m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    def _queries(self, texts):
        m = self.model
        if hasattr(m, "encode_query"): return m.encode_query(texts, normalize_embeddings=True, show_progress_bar=False)
        if self.backend == "embeddinggemma": return m.encode(["task: search result | query: " + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
        try:    return m.encode(texts, prompt_name="query", normalize_embeddings=True, show_progress_bar=False)
        except Exception: return m.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    def fit_doc(self, texts):
        if self.kind == "st": return {"emb": self._docs(texts)}
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize
        vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english", min_df=1)
        X = vec.fit_transform(texts)
        k = max(2, min(128, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(k, random_state=0).fit(X)
        return {"vec": vec, "svd": svd, "emb": normalize(svd.transform(X))}
    def encode_query(self, state, texts):
        if self.kind == "st": return np.asarray(self._queries(texts))
        from sklearn.preprocessing import normalize
        return normalize(state["svd"].transform(state["vec"].transform(texts)))

class Doc:
    def __init__(self, doc_id):
        self.doc_id, self.meta = doc_id, parse_doc_id(doc_id)
        self.sents = load_transcript(doc_id)                                    # [(n, text)]
        self.sent_by_num = dict(self.sents)
        self.all_atoms = extract_timeframes(" ".join(t for _, t in self.sents))["atoms"]
        self.sent_numbers = [(n, t, extract_numbers(t)) for n, t in self.sents]
        self.vocab = set(content_stems(" ".join(t for _, t in self.sents), drop_numbers=False))
        self.passages = []
        for s in range(0, max(1, len(self.sents) - WINDOW + 1), STRIDE):
            chunk = self.sents[s:s + WINDOW]
            self.passages.append(dict(pid=len(self.passages), start=s, end=s + len(chunk) - 1, sents=chunk,
                                      text=" ".join(t for _, t in chunk)))
        self.bm25 = BM25([bm25_tokens(p["text"]) for p in self.passages])
        self.dense_state = DENSE.fit_doc([p["text"] for p in self.passages])
        atoms = set()
        if self.meta["quarter"]: atoms |= {f"Q{self.meta['quarter']}", str(self.meta["year"])}
        self.period_atoms = atoms

DENSE = DenseEncoder(EMBED_BACKEND)
_DOCS = {}
def get_doc(doc_id):
    if doc_id not in _DOCS: _DOCS[doc_id] = Doc(doc_id)
    return _DOCS[doc_id]

def retrieve(claim_text, doc, k=TOP_K):
    q_bm = doc.bm25.scores(bm25_tokens(claim_text))
    q_de = doc.dense_state["emb"] @ DENSE.encode_query(doc.dense_state, [claim_text])[0]
    r_bm = {int(i): r for r, i in enumerate(np.argsort(-q_bm)[:CANDIDATES])}
    r_de = {int(i): r for r, i in enumerate(np.argsort(-q_de)[:CANDIDATES])}
    fused = {i: (W_BM25 / (RRF_K + r_bm[i] + 1) if i in r_bm else 0) + (W_DENSE / (RRF_K + r_de[i] + 1) if i in r_de else 0)
             for i in set(r_bm) | set(r_de)}
    chosen = []
    for i in sorted(fused, key=fused.get, reverse=True):                          # greedy, drop near-duplicate windows
        p = doc.passages[i]
        if all(len(set(range(p["start"], p["end"] + 1)) & set(range(c["start"], c["end"] + 1))) <= MAX_PASSAGE_OVERLAP for c in chosen):
            chosen.append(dict(p, rrf=fused[i], bm25=float(q_bm[i]), dense=float(q_de[i]),
                               bm25_rank=r_bm.get(i), dense_rank=r_de.get(i)))
        if len(chosen) == k: break
    return chosen

# %%
# =====================================================================
# 3. VERIFICATION ENGINE: NLI scoring + attribute-level checks
# =====================================================================
class NLIScorer:
    def __init__(self, backend, name):
        self.mode = "lexical"; self._cache = {}
        if backend == "hf":
            try:
                if not (HAS_TORCH and HAS_TRANSFORMERS): raise RuntimeError("torch/transformers not installed")
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
                self.dev = "cuda" if torch.cuda.is_available() else "cpu"; self.model.to(self.dev)
                if self.dev == "cuda": self.model.half()                          # fp16: ~2x faster on GPU
                else: print("[WARN] NLI is running on CPU (torch.cuda.is_available() is False) - install a CUDA build of torch for GPU speed")
                lab = {int(i): l.lower() for i, l in self.model.config.id2label.items()}
                self.i_ent = [i for i, l in lab.items() if l.startswith("entail")][0]
                self.i_con = [i for i, l in lab.items() if l.startswith("contra")][0]
                self.mode = "hf"
            except Exception as e:
                print(f"[WARN] NLI model unavailable ({e}); using the lexical entailment proxy.")
        print("NLI scorer:", name if self.mode == "hf" else "lexical-coverage proxy", "| device:", getattr(self, "dev", "-"))
    def score(self, premises, hypothesis):
        key = (tuple(premises), hypothesis)
        if key not in self._cache: self._cache[key] = self._score(premises, hypothesis)
        return self._cache[key]
    def _score(self, premises, hypothesis):
        if self.mode == "hf":
            enc = self.tok(premises, [hypothesis] * len(premises), truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.dev)
            with self.torch.no_grad(): p = self.torch.softmax(self.model(**enc).logits, -1).cpu().numpy()
            return [dict(entail=float(r[self.i_ent]), contra=float(r[self.i_con])) for r in p]
        return [dict(entail=coverage(hypothesis, pr), contra=0.0) for pr in premises]     # proxy: share of claim terms found

NLI = NLIScorer(NLI_BACKEND, NLI_MODEL)

def best_sentence(claim, passages):
    """Transcript sentence that best matches the claim (used for modality / direction / timeframe cues)."""
    best, best_s = None, -1
    for p in passages:
        for n, t in p["sents"]:
            s = coverage(claim["text"], t) + 0.5 * sum(any(numbers_match(cn, tn) for tn in extract_numbers(t)) for cn in claim["numbers"])
            if s > best_s: best, best_s = (n, t), s
    return best

def check_numbers(claim, passages, doc):
    """match      : number found in the top-3 passages
       match_doc  : not in the top-3, but found elsewhere in the call next to the same words
       mismatch   : the top-3 discuss the same thing but state a different number
       absent     : the number cannot be found anywhere relevant"""
    text = claim["text"]
    ev = [(t, extract_numbers(t)) for p in passages for _, t in p["sents"]]
    results = []
    for cn in claim["numbers"]:
        if any(numbers_match(cn, x) for _, nums in ev for x in nums):
            results.append((cn["raw"], "match")); continue
        if any(numbers_match(cn, x) and number_context_in(text, cn, t) for _, t, nums in doc.sent_numbers for x in nums):
            results.append((cn["raw"], "match_doc")); continue
        near = [t for t, nums in ev if any(kinds_compatible(cn["kind"], x["kind"]) for x in nums) and number_context_in(text, cn, t)]
        results.append((cn["raw"], "mismatch" if near else "absent"))
    return results

def verify_claim(claim, passages, doc):
    res = dict(claim_id=claim["claim_id"], flags=[])
    nli = NLI.score([p["text"] for p in passages], claim["text"])                  # one batched forward pass for all passages
    res["entail"] = max(n["entail"] for n in nli); res["contra"] = max(n["contra"] for n in nli)
    res["nli_mode"] = NLI.mode
    ev_text = " ".join(p["text"] for p in passages)
    bs = best_sentence(claim, passages)
    res["best_evidence_sentence"] = bs[0] if bs else None; best_text = bs[1] if bs else ""

    # ---- numbers ----
    nres = check_numbers(claim, passages, doc); res["number_checks"] = nres
    if any(s == "mismatch" for _, s in nres): res["flags"].append("NUMBER_MISMATCH")
    elif any(s == "absent" for _, s in nres): res["flags"].append("NUMBER_UNVERIFIED")

    # ---- timeframe ----
    # a period the claim names that never occurs anywhere in the call (the 3 passages may just have missed it)
    claim_atoms = {a for a in claim["timeframe_atoms"] if not a.startswith("rel:")}
    if claim_atoms and not claim_atoms <= (doc.all_atoms | doc.period_atoms): res["flags"].append("TIMEFRAME_MISMATCH")
    has_metric = bool(METRIC_RE.search(claim["text"]))
    has_fin_num = any(n["kind"] in ("usd", "pct") for n in claim["numbers"])
    # a timeframe matters for quantified claims, or for past-tense statements about a financial metric / event
    needs_tf = has_fin_num or (bool(claim["numbers"]) and has_metric) or (has_metric and claim["tense"] == "past")
    res["inferred_timeframe"] = None
    if needs_tf and not (claim["has_explicit_timeframe"] or claim.get("sentence_has_timeframe")) and not claim["is_headline"]:
        res["flags"].append("MISSING_TIMEFRAME")
        res["inferred_timeframe"] = infer_timeframe(claim, bs, doc)

    # ---- certainty: claim states it as certain, evidence only hedges ----
    ev_hedge = HEDGE_RE.search(best_text)
    res["evidence_hedge_cue"] = ev_hedge.group(1).lower() if ev_hedge else None
    if claim["certainty"] == "strong" and ev_hedge:
        res["flags"].append("OVERSTATED_CERTAINTY")
        # NLI penalises "will" against a hedged source, which would block the very fix we want: also score the de-modalised claim
        soft, _ = soften_certainty(claim["text"], pick_modal(res["evidence_hedge_cue"]))
        res["entail_soft"] = max(r["entail"] for r in NLI.score([p["text"] for p in passages], soft))

    # ---- direction ----
    if claim["direction"] and direction_of(best_text) and claim["direction"] != direction_of(best_text) and coverage(claim["text"], best_text) >= 0.5:
        res["flags"].append("DIRECTION_CONFLICT")

    # ---- terms in the claim that never occur anywhere in the transcript ----
    caps = [] if claim["is_headline"] else re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z][a-zA-Z&]+\b", claim["text"])
    unseen = sorted({w for w in caps if stem(w.lower()) not in doc.vocab})
    res["unseen_terms"] = unseen
    if unseen: res["flags"].append("UNSEEN_TERM")

    # ---- verdict ----
    tau = ENTAIL_TAU if NLI.mode == "hf" else LEX_TAU
    nli_contradicted = res["contra"] >= CONTRA_TAU and res["entail"] < tau      # contradicted AND no passage supports it
    if nli_contradicted or "NUMBER_MISMATCH" in res["flags"] or "DIRECTION_CONFLICT" in res["flags"]: verdict = "CONTRADICTED"
    elif res["entail"] < tau or "NUMBER_UNVERIFIED" in res["flags"]: verdict = "UNSUPPORTED"
    else: verdict = "SUPPORTED"
    res["verdict"] = verdict
    return res

def infer_timeframe(claim, bs, doc):
    """Forward-looking claims take the quarter named in the evidence (+ the sentence before it, where 'For the fourth
    quarter, ...' usually sits). Everything else on an earnings call refers to the call's own period."""
    period, meta = doc.meta["period"], doc.meta
    if not bs or not period: return None
    n, t = bs
    if claim["tense"] == "future":
        prev = doc.sent_by_num.get(n - 1, "")
        qs = sorted({a for a in extract_timeframes(prev + " " + t)["atoms"] if re.fullmatch(r"Q[1-4]", a)})
        if len(qs) == 1:
            q = int(qs[0][1]); return f"Q{q} {meta['year'] + (1 if q < meta['quarter'] else 0)}"
        return None                                               # forward-looking with no period in the evidence: leave alone
    # claim-level evidence is required: the evidence sentence must carry the claim's own numbers (or, for claims without
    # numbers, most of its words) and must not name a different period itself (e.g. "compared with 2019", "full year")
    if claim["numbers"]: carries = all(any(numbers_match(cn, x) for x in extract_numbers(t)) for cn in claim["numbers"])
    else: carries = coverage(claim["text"], t) >= 0.6
    if not carries: return None
    ev_atoms = {a for a in extract_timeframes(t)["atoms"] if not a.startswith("rel:")}
    if ev_atoms and not ev_atoms <= doc.period_atoms: return None
    if carries and TODAY_RE.search(doc.sent_by_num.get(n - 1, "") + " " + t): return f"on the {period} earnings call"   # announced on the call, not "in" the quarter
    return period

# %%
# =====================================================================
# 4. TARGETED REVISER: inject missing timeframes, soften overstated certainty
# =====================================================================
MODALS = {"could", "may", "might", "should"}
def pick_modal(cue):
    return cue if cue in MODALS else "could"

def _case(src, repl):                                    # keep the capitalisation of the replaced word
    return repl.capitalize() if src[:1].isupper() else repl

def soften_certainty(text, modal):
    """'will bring' -> 'could bring'; 'is going to' -> 'could'; 'guarantees' -> 'could help ensure'; drop intensifiers."""
    changes = []
    def sub(pattern, fn):
        nonlocal text
        new = re.sub(pattern, fn, text, flags=re.I)
        if new != text: changes.append((text, new)); text = new
    sub(r"\b(?:definitely|certainly|undoubtedly|surely|inevitably|unquestionably)\s+", lambda m: "")
    sub(r"\bwill\s+not\b", lambda m: _case(m.group(0), modal) + " not")
    sub(r"\bwill\b", lambda m: _case(m.group(0), modal))
    sub(r"\b(?:is|are)\s+(?:going|set|bound|sure|certain)\s+to\b", lambda m: modal)
    sub(r"\b(?:guarantee[sd]?|ensure[sd]?)\b(?:\s+that)?", lambda m: f"{modal} help ensure")
    return text, changes

def soften_claim_span(body, claim_text, modal):
    """Soften only the clause that carries the overstated claim, not every 'will' in the sentence."""
    if claim_text in body:
        new, ch = soften_certainty(claim_text, modal)
        return body.replace(claim_text, new, 1), ch
    spans, last = [], 0                                      # claim was re-worded by the LLM: pick the best-matching clause
    for m in CLAUSE_SPLIT.finditer(body): spans.append((last, m.start())); last = m.end()
    spans.append((last, len(body)))
    a, b = max(spans, key=lambda se: coverage(claim_text, body[se[0]:se[1]]))
    new, ch = soften_certainty(body[a:b], modal)
    return body[:a] + new + body[b:], ch

def render_timeframe(tf):
    return tf if tf.startswith("on the ") else f"in {tf}"

# A trailing prepositional / relative phrase ends the "main" clause: the period belongs BEFORE it
# ("repurchased $50 million in Q4 2020 at an average price ...", not "... less than 75% in Q4 2020 of economic book value").
TRAIL_RE = re.compile(r"\s+(?:at|with|versus|vs\.?|compared (?:to|with)|from|which|that|"
                      r"representing|reflecting|including|while)(?=\s)", re.I)
# if the inserted phrase would be followed by one of these words the insertion splits a construction ("... in Q4 2020 of ...")
BAD_NEXT = {"of", "than", "to", "and", "or", "as", "by", "the", "a", "an"}

def inject_timeframe(body, tf):
    """Insert 'in Q3 2021' right after the first number-bearing clause segment (or before the final period).
    Returns `body` unchanged when no fluent insertion point exists (the caller then logs nothing)."""
    phrase = render_timeframe(tf)
    nums = extract_numbers(body)
    if nums:
        s0, e0 = nums[0]["span"]
        end = len(body.rstrip(". "))
        m = re.search(r"[,;(:]", body[s0:])
        if m: end = s0 + m.start()
        t = TRAIL_RE.search(body, e0, end)                  # stop before "at an average price of ..."
        if t: end = t.start()
        inside = [n for n in nums if n["span"][0] < end]
        pos = inside[-1]["span"][1]
        tail = re.match(r"\s+(?:sequentially|year[- ]over[- ]year|annually)", body[pos:], re.I)
        if tail: pos += tail.end()
    else:
        words = list(re.finditer(r"\S+", body))             # no number: after the main clause, i.e. before the first comma
        start = words[3].end() if len(words) > 4 else 0       # (but not inside the first few words)
        m = re.search(r"[,;(]", body[start:])
        pos = start + m.start() if m else len(body.rstrip(" .!?"))
    result = body[:pos] + " " + phrase + body[pos:]
    nxt = re.match(r"\s*(\w+)", body[pos:])                 # fluency guard: what follows the inserted phrase?
    if nxt and nxt.group(1).lower() in BAD_NEXT:
        return body
    return result

IMPLICIT_PERIOD_RE = re.compile(r"\b(quarter|fiscal|full[- ]year|first half|second half|year[- ]to[- ]date|ytd|year[- ]end|nine months|guidance|outlook|FY\s?\d{2,4})\b", re.I)
def summary_has_period(summary):
    """A period named anywhere in the summary (headline prefix included) or implied by it ('Q1 results', 'First Quarter Performance')."""
    return bool(extract_timeframes(summary)["explicit"] or IMPLICIT_PERIOD_RE.search(summary))

def number_tokens(text): return sorted((n["raw"].replace(" ", "")) for n in extract_numbers(text))

def revise_summary(summary, claims, verdicts):
    """Sentence-level rewrite of `summary`. Only claims that are not CONTRADICTED are touched."""
    segs = split_summary(summary)
    by_sent = collections.defaultdict(list)
    for c, v in zip(claims, verdicts): by_sent[c["sent_idx"]].append((c, v))
    new_sents, log = [], []
    for seg in segs:
        prefix, body = seg["prefix"], seg["body"]
        items = by_sent.get(seg["idx"], [])
        eligible = [(c, v) for c, v in items if v["verdict"] != "CONTRADICTED" and not c["is_headline"]
                    and (v["verdict"] == "SUPPORTED" or max(v["entail"], v.get("entail_soft", 0)) >= REVISE_MIN_ENTAIL_SOFT)]
        # (a) overstated certainty -> modal verb, mirroring the hedge the speaker actually used
        for c, v in [(c, v) for c, v in eligible if "OVERSTATED_CERTAINTY" in v["flags"]]:
            new_body, ch = soften_claim_span(body, c["text"], pick_modal(v["evidence_hedge_cue"]))
            if new_body != body:
                log.append(dict(type="certainty", before=body, after=new_body, cue=v["evidence_hedge_cue"])); body = new_body
        # (b) missing timeframe -> inject once per sentence (skip if the sentence already names a period)
        miss = [(c, v) for c, v in eligible if "MISSING_TIMEFRAME" in v["flags"] and v["inferred_timeframe"]]
        if ENABLE_TIMEFRAME_INJECTION and miss and not summary_has_period(summary):
            tf = miss[0][1]["inferred_timeframe"]
            new_body = inject_timeframe(body, tf)
            # a refused insertion returns the body unchanged: nothing to log. Never alter a number / unit token.
            if new_body != body and number_tokens(new_body) == number_tokens(body):
                log.append(dict(type="timeframe", before=body, after=new_body, timeframe=tf)); body = new_body
        new_sents.append((prefix + ": " if prefix else "") + body)
    return " ".join(new_sents), log

# %%
# =====================================================================
# EVIDENCE-GROUNDED CORRECTION + INDEPENDENT CORRECTION JUDGE
# =====================================================================
RUBRIC_SUMMARY = """The summary is judged against the earnings-call transcript ONLY (no outside knowledge). Every material component must be supported, otherwise the whole sentence counts as wrong. Error types:
- number: value, unit or magnitude differs (no rounding)
- direction: wrong up/down/flat, sign, increase/decrease, upper/lower bound
- basis: wrong or omitted comparison point (year over year vs sequential vs guidance vs normal conditions)
- period: wrong quarter/year/YTD/forecast horizon, or a result attributed to a period it does not describe
- certainty: a possibility, condition, forecast or expectation stated with more certainty, or as a completed fact (could/may/expects -> will/is)
- scope: wrong or omitted metric qualifier or segment (GAAP vs adjusted, organic vs reported, basic vs diluted, a part stated as the whole)
- cause: a reason, driver or dependency ("driven by", "because", "so") that the transcript does not state
- not_in_transcript: a claim, characterization, modifier ("record", "only", "significant", "regained", "accelerating") or qualifier with no transcript support
A sentence that merely does not name its reporting period is NOT in error."""

CORRECTION_SYSTEM = (
    "You are a conservative fact-correction editor for summaries of earnings calls. You receive the ORIGINAL sentence, claim-level "
    "verifier hints (they may be wrong or incomplete) and the transcript as numbered sentences.\n"
    "Task: audit EVERY material component of the sentence against the transcript, then return the minimally edited sentence in which every component is supported.\n\n"
    + RUBRIC_SUMMARY + "\n\nRules:\n"
    "1. Fix a wrong number, direction, basis, scope, period or certainty ONLY with the value the transcript states, and cite the sentence ids.\n"
    "2. If a component (modifier, cause, characterization, clause) has no transcript support and no supported replacement exists, DELETE only that component or use neutral wording the transcript supports. Keep everything else unchanged.\n"
    "3. Keep hedges and conditions the speaker used (expects, could, aims). Never turn an expectation into a commitment or a completed fact.\n"
    "4. Do not add facts, numbers or periods that are not needed to fix an error. Do not add a reporting period just because the sentence lacks one. Do not calculate new values. No outside knowledge.\n"
    "5. Keep wording, order and length as close to the original as possible. Do not rewrite supported text.\n"
    "6. If every component is already supported return status NO_CHANGE. If an error exists but the transcript allows no safe fix or deletion return ABSTAIN.\n\n"
    'Return JSON only: {"status":"CORRECTED|PARTIAL|NO_CHANGE|ABSTAIN","corrected_text":string,"confidence":number,'
    '"error_types":[string],"corrections":[{"before":string,"after":string,"type":string,"reason":string,"evidence_sentence_ids":[string]}],"abstain_reason":string}')

JUDGE_SYSTEM = (
    "You are an independent, strict auditor of a proposed correction to an earnings-call summary sentence. You receive the ORIGINAL sentence, "
    "the PROPOSED sentence, the proposer's change log (do not trust it) and the transcript as numbered sentences.\n\n"
    + RUBRIC_SUMMARY + "\n\n"
    "Accept only if ALL hold: (a) the proposal resolves at least one real error in the original, verified by you against the transcript; "
    "(b) every changed or added detail is supported by the transcript; (c) it adds no new error; (d) it does not delete supported content that matters "
    "or change the central meaning; (e) it does not add a reporting period or other detail that was not needed. Otherwise reject.\n"
    'Return JSON only: {"accept":boolean,"confidence":number,"resolved_errors":[string],"remaining_errors":[string],"new_errors":[string],"reason":string}')

CORRECTION_FLAGS = {"NUMBER_MISMATCH", "NUMBER_UNVERIFIED", "DIRECTION_CONFLICT", "TIMEFRAME_MISMATCH",
                    "UNSEEN_TERM", "MISSING_TIMEFRAME", "OVERSTATED_CERTAINTY"}
# a missing period is not an error under the labeling rules, so it does not trigger the LLM unless period injection is enabled
LLM_TRIGGER_FLAGS = CORRECTION_FLAGS if ENABLE_TIMEFRAME_INJECTION else CORRECTION_FLAGS - {"MISSING_TIMEFRAME"}
ERROR_TYPES = {"number", "direction", "basis", "period", "certainty", "scope", "cause", "not_in_transcript"}

def _evidence_for_claims(claims, evidences):
    seen, out = set(), []
    for ev in evidences:
        for p in ev:
            for sid, txt in p["sents"]:
                if sid not in seen:
                    seen.add(sid); out.append((str(sid), txt))
    return out[:MAX_EVIDENCE_SENTENCES]

def _context_for(doc, retrieved):
    """Sentences the correction model and the judge may read and cite: the whole numbered transcript (as the evaluation
    judge sees it) when it fits, otherwise only the retrieved evidence."""
    if FULL_TRANSCRIPT_CONTEXT and doc is not None:
        ctx = [(str(n), t) for n, t in doc.sents]
        if sum(len(t) + 8 for _, t in ctx) <= MAX_CONTEXT_CHARS: return ctx
    return retrieved

def _render_context(ctx): return "\n".join(f"[{sid}] {txt}" for sid, txt in ctx)
def _clean_id(x): return str(x).strip().strip("[]").strip()
def _as_list(x): return x if isinstance(x, list) else ([] if x in (None, "") else [x])
def _safe_json_bool(x):
    return x is True or str(x).strip().lower() in {"true", "yes", "1"}

def generate_evidence_correction(original, claims, evidences, verdicts, doc=None):
    """Ask an LLM for a candidate correction; this function never approves it."""
    if not ENABLE_LLM_CORRECTION or REVISION_BACKEND != "openai":
        return None
    hints = []
    for c, v in zip(claims, verdicts):
        flags = sorted(set(v.get("flags", [])) & LLM_TRIGGER_FLAGS)
        hints.append(dict(claim=c["text"], verdict=v.get("verdict"), flags=flags))
    flagged = [h for h in hints if h["verdict"] != "SUPPORTED" or h["flags"]]
    if not flagged and not CORRECT_ALL_SENTENCES:
        return None
    retrieved = _evidence_for_claims(claims, evidences)
    context = _context_for(doc, retrieved)
    hint_lines = "\n".join(f"- {h['claim']} | verifier: {h['verdict']}" + (f" | flags: {', '.join(h['flags'])}" if h["flags"] else "")
                           for h in hints) or "- (none)"
    user = ("ORIGINAL SENTENCE:\n" + original + "\n\nVERIFIER HINTS (per extracted claim; may be wrong):\n" + hint_lines +
            "\n\nMOST RELEVANT TRANSCRIPT SENTENCE IDS (from retrieval): " + ", ".join(sid for sid, _ in retrieved) +
            "\n\nTRANSCRIPT:\n" + _render_context(context))
    try:
        obj = correction_client().json(CORRECTION_SYSTEM, user)
        status = str(obj.get("status", "ABSTAIN")).upper()
        if status == "NO_CHANGE":
            return {"status": "NO_CHANGE", "reason": "model found every component supported", "candidate": None}
        text_out = obj.get("corrected_text")
        confidence = float(obj.get("confidence", 0) or 0)
        if status not in {"CORRECTED", "PARTIAL"} or not isinstance(text_out, str) or not text_out.strip():
            return {"status": "ABSTAIN", "reason": obj.get("abstain_reason", "model abstained"), "candidate": None}
        text_out = text_out.strip()
        if confidence < MIN_CORRECTION_CONFIDENCE or text_out == original.strip():
            return {"status": "ABSTAIN", "reason": "low confidence or no textual change", "candidate": None}
        if len(text_out.split()) > 1.25 * len(original.split()) + 6:
            return {"status": "ABSTAIN", "reason": "candidate adds too much new text", "candidate": None}
        allowed_ids = {sid for sid, _ in context}
        corrections = [i for i in _as_list(obj.get("corrections")) if isinstance(i, dict)]
        cited = set()
        for item in corrections:
            for x in _as_list(item.get("evidence_sentence_ids")):
                cid = _clean_id(x)
                if cid not in allowed_ids:                      # cited a sentence that was never supplied
                    return {"status": "ABSTAIN", "reason": "model cited evidence not supplied", "candidate": None}
                cited.add(cid)
        types = [t for t in (str(t).strip().lower() for t in _as_list(obj.get("error_types"))) if t in ERROR_TYPES]
        return {"status": status, "candidate": text_out, "confidence": confidence, "corrections": corrections,
                "evidence": retrieved, "context": context, "cited_ids": sorted(cited), "error_types": types,
                "doc_vocab": doc.vocab if doc is not None else None}
    except Exception as e:
        print(f"[WARN] correction generation failed: {e}")
        return None

def independently_judge(original, candidate, correction, evidences):
    context = correction.get("context") or correction.get("evidence") or evidences
    user = ("ORIGINAL SENTENCE:\n" + original + "\n\nPROPOSED SENTENCE:\n" + candidate +
            "\n\nPROPOSER CHANGE LOG (untrusted):\n" + json.dumps(correction.get("corrections", []), ensure_ascii=False) +
            "\n\nTRANSCRIPT:\n" + _render_context(context))
    try:
        obj = judge_client().json(JUDGE_SYSTEM, user)
        return {"accept": _safe_json_bool(obj.get("accept")),
                "confidence": float(obj.get("confidence", 0) or 0),
                "resolved_errors": _as_list(obj.get("resolved_errors")),
                "remaining_errors": _as_list(obj.get("remaining_errors")),
                "new_errors": _as_list(obj.get("new_errors")), "reason": str(obj.get("reason", ""))}
    except Exception as e:
        print(f"[WARN] independent correction judge failed: {e}")
        return {"accept": False, "confidence": 0, "reason": f"judge unavailable: {e}",
                "resolved_errors": [], "remaining_errors": [], "new_errors": []}

def _number_pool(correction):
    """Numbers a correction may introduce: those in the retrieved evidence or in sentences the model cited."""
    texts = [t for _, t in (correction.get("evidence") or [])]
    cited = set(correction.get("cited_ids") or [])
    texts += [t for sid, t in (correction.get("context") or []) if sid in cited]
    return [n for t in texts for n in extract_numbers(t)]

def evidence_number_gate(original, candidate, correction):
    """A number that is new in the candidate must match (value, unit, precision) a number in transcript evidence."""
    before = extract_numbers(original)
    added = [n for n in extract_numbers(candidate) if not any(numbers_match(n, o) for o in before)]
    if not added: return True, "no new numbers"
    pool = _number_pool(correction)
    missing = [n["raw"] for n in added if not any(numbers_match(n, x) for x in pool)]
    if missing: return False, "new number(s) not found in transcript evidence: " + ", ".join(missing)
    return True, "all new numbers appear in transcript evidence"

def new_unseen_terms(original, candidate, vocab):
    """Content stems the candidate introduces that occur nowhere in the transcript (invented wording)."""
    if not vocab: return []
    old = set(content_stems(original, drop_numbers=False))
    return sorted(s for s in set(content_stems(candidate, drop_numbers=False)) - old if s not in vocab)

def do_no_harm_evidence(original, candidate, v_before, v_after, correction, judge=None):
    """Evidence-aware gate: permits transcript-grounded edits (including ones the verifier could not see) and rejects regressions."""
    ok_num, why_num = evidence_number_gate(original, candidate, correction)
    if not ok_num: return False, why_num
    unseen = new_unseen_terms(original, candidate, correction.get("doc_vocab"))
    if len(unseen) > 2: return False, "new wording not found in transcript: " + ", ".join(unseen[:5])
    if judge and judge.get("new_errors"): return False, "judge reported new errors"
    judged_fix = bool(judge and judge.get("accept") and judge.get("resolved_errors"))
    tol = 0.2 if judged_fix else 1e-9      # verifier noise (claims re-split, NLI) must not veto a fix the judge confirmed
    share = lambda vs, name: (sum(v["verdict"] == name for v in vs) / len(vs)) if vs else 0.0
    if share(v_after, "CONTRADICTED") > share(v_before, "CONTRADICTED") + tol:
        return False, "higher contradicted share after correction"
    if share(v_after, "SUPPORTED") < share(v_before, "SUPPORTED") - tol:
        return False, "lower supported share after correction"
    before_flags = collections.Counter(f for v in v_before for f in v["flags"] if f in CORRECTION_FLAGS)
    after_flags = collections.Counter(f for v in v_after for f in v["flags"] if f in CORRECTION_FLAGS)
    # New high-risk factual errors are never permitted.
    for flag in ("NUMBER_MISMATCH", "DIRECTION_CONFLICT", "TIMEFRAME_MISMATCH", "UNSEEN_TERM"):
        if after_flags[flag] > before_flags[flag]: return False, f"new/increased {flag} flag"
    if after_flags["NUMBER_MISMATCH"] or after_flags["DIRECTION_CONFLICT"]:
        return False, "numeric or direction conflict remains"
    flag_improved = any(after_flags[f] < before_flags[f] for f in CORRECTION_FLAGS)
    verdict_improved = (share(v_after, "CONTRADICTED") < share(v_before, "CONTRADICTED") - 1e-9 or
                        share(v_after, "UNSUPPORTED") < share(v_before, "UNSUPPORTED") - 1e-9)
    # the verifier misses many errors the judge sees (it reads only retrieved passages), so a judge-confirmed fix counts too
    if not (flag_improved or verdict_improved or judged_fix):
        return False, "no flag, verdict or judge-confirmed error improved"
    return True, why_num + ("; judge-confirmed fix" if judged_fix else "; verifier improved") + "; no verification regression"

# =====================================================================
# PIPELINE: extract -> retrieve -> verify -> revise -> re-verify (closed loop)
# =====================================================================
def run_claims(sentence_id, summary, doc):
    claims = extract_claims(sentence_id, summary, LLM)
    evid, ver = [], []
    for c in claims:
        ev = retrieve(c["text"], doc); evid.append(ev); ver.append(verify_claim(c, ev, doc))
    return claims, evid, ver

REVISABLE = {"MISSING_TIMEFRAME", "OVERSTATED_CERTAINTY"}
RANK = {"SUPPORTED": 0, "UNSUPPORTED": 1, "CONTRADICTED": 2}
HARM_FLAGS = {"NUMBER_MISMATCH", "NUMBER_UNVERIFIED", "TIMEFRAME_MISMATCH", "DIRECTION_CONFLICT", "UNSEEN_TERM"}
def do_no_harm(original, candidate, v_before, v_after):
    """Accept a revision only if the re-verified sentence is no worse than the original and the target flag actually cleared."""
    if number_tokens(original) != number_tokens(candidate): return False, "number/unit tokens changed"
    share = lambda vs, name: (sum(v["verdict"] == name for v in vs) / len(vs)) if vs else 0.0   # shares, not counts: re-extraction may split differently
    if share(v_after, "CONTRADICTED") > share(v_before, "CONTRADICTED") + 1e-9: return False, "higher contradicted share"
    if share(v_after, "SUPPORTED") < share(v_before, "SUPPORTED") - 1e-9: return False, "lower supported share"
    new_harm = collections.Counter(f for v in v_after for f in v["flags"] if f in HARM_FLAGS) - collections.Counter(f for v in v_before for f in v["flags"] if f in HARM_FLAGS)
    if new_harm: return False, "new flags: " + ",".join(sorted(new_harm))
    before_t = sum(f in REVISABLE for v in v_before for f in v["flags"]); after_t = sum(f in REVISABLE for v in v_after for f in v["flags"])
    if after_t >= before_t: return False, "target flag not cleared"
    return True, "ok"

def review_route(ver):
    """Errors the reviser must not rewrite (wrong number, direction, content not in the call) go to a human instead."""
    fl = {f for v in ver for f in v["flags"]}
    if any(v["verdict"] == "CONTRADICTED" for v in ver) or fl & {"NUMBER_MISMATCH", "DIRECTION_CONFLICT", "TIMEFRAME_MISMATCH"}: return "review:contradicted"
    if fl & {"UNSEEN_TERM", "NUMBER_UNVERIFIED"} or any(v["verdict"] == "UNSUPPORTED" for v in ver): return "review:not_in_transcript"
    return "auto"

def process_row(row):
    doc = get_doc(row.doc_id)
    claims, evid, ver = run_claims(row.sentence_id, row.summary_sentence, doc)
    # Keep the deterministic v5 revision as a fallback for missing timeframe / certainty.
    deterministic_candidate, deterministic_log = revise_summary(row.summary_sentence, claims, ver)
    candidate, log, correction, judge = deterministic_candidate, deterministic_log, None, None
    route = review_route(ver)

    # The LLM path is used for factual errors that v5 intentionally routed to human review.
    if ENABLE_LLM_CORRECTION and (CORRECT_ALL_SENTENCES or any(v["verdict"] != "SUPPORTED" or set(v["flags"]) & LLM_TRIGGER_FLAGS for v in ver)):
        correction = generate_evidence_correction(row.summary_sentence, claims, evid, ver, doc)
        if correction and correction.get("candidate"):
            judge = independently_judge(row.summary_sentence, correction["candidate"], correction, correction.get("evidence", []))
            if judge.get("accept") and judge.get("confidence", 0) >= MIN_CORRECTION_CONFIDENCE and not judge.get("new_errors"):
                candidate = correction["candidate"]
                log = [{"type":"llm_evidence_correction", "status":correction.get("status"),
                        "confidence":correction.get("confidence"), "corrections":correction.get("corrections", []),
                        "judge":judge}]

    revised, after_flags, after_verdicts = candidate, None, None
    status, gate_reason = ("unchanged", "")
    if candidate != row.summary_sentence:
        c2, _, v2 = run_claims(row.sentence_id + "_rev", candidate, doc)
        after_flags = sorted({f for v in v2 for f in v["flags"] if f in CORRECTION_FLAGS})
        after_verdicts = [v["verdict"] for v in v2]
        if correction and candidate == correction.get("candidate"):
            ok, gate_reason = do_no_harm_evidence(row.summary_sentence, candidate, ver, v2, correction, judge)
        else:
            ok, gate_reason = do_no_harm(row.summary_sentence, candidate, ver, v2)
        if ok:
            status = "revised" if candidate == deterministic_candidate else "corrected_by_llm"
        else:
            revised, status, log = row.summary_sentence, "reverted_by_gate", []
    if status == "unchanged" and correction and correction.get("status") == "ABSTAIN":
        status = "abstained_llm"
        gate_reason = correction.get("reason", "insufficient evidence")
    elif status == "unchanged" and correction and correction.get("candidate"):
        status = "rejected_by_judge"                                   # the LLM proposed a fix, the independent judge refused it
        gate_reason = (judge or {}).get("reason", "")
    claim_rows = []
    for c, ev, v in zip(claims, evid, ver):
        claim_rows.append(dict(
            claim_id=c["claim_id"], sentence_id=row.sentence_id, doc_id=row.doc_id, model=row.model, format=row.format,
            claim=c["text"], headline=c["is_headline"], metric=c["metric"],
            numbers=[n["raw"] for n in c["numbers"]], timeframe=c["timeframe_atoms"], certainty=c["certainty"], direction=c["direction"],
            verdict=v["verdict"], entail=round(v["entail"], 3), contra=round(v["contra"], 3), flag_list=v["flags"],
            number_checks=v["number_checks"], unseen_terms=v["unseen_terms"], inferred_timeframe=v["inferred_timeframe"],
            evidence_sentences=[n for p in ev for n, _ in p["sents"]],
            evidence_text=" || ".join(f"[{p['sents'][0][0]}-{p['sents'][-1][0]}] {p['text']}" for p in ev)))
    row_out = dict(sentence_id=row.sentence_id, doc_id=row.doc_id, model=row.model, format=row.format, original=row.summary_sentence,
                   revised=revised, changed=revised != row.summary_sentence, changes=log, revision_status=status, gate_reason=gate_reason, route=route,
                   correction_status=(correction or {}).get("status", "NOT_ATTEMPTED"),
                   correction_confidence=(correction or {}).get("confidence"),
                   judge_accept=(judge or {}).get("accept"), judge_confidence=(judge or {}).get("confidence"),
                   judge_reason=(judge or {}).get("reason", ""),
                   llm_error_types=";".join((correction or {}).get("error_types", []) or []),
                   judge_resolved=" | ".join(map(str, (judge or {}).get("resolved_errors", []) or [])),
                   judge_new_errors=" | ".join(map(str, (judge or {}).get("new_errors", []) or [])),
                   n_claims=len(claims), n_supported=sum(v["verdict"] == "SUPPORTED" for v in ver),
                   n_unsupported=sum(v["verdict"] == "UNSUPPORTED" for v in ver), n_contradicted=sum(v["verdict"] == "CONTRADICTED" for v in ver),
                   revisable_flags_before=sorted({f for v in ver for f in v["flags"] if f in CORRECTION_FLAGS}),
                   revisable_flags_after=after_flags, verdicts_after=after_verdicts)
    return row_out, claim_rows

def run_pipeline(df):
    rows, claim_rows = [], []
    prefetch_claims(df.summary_sentence.tolist())
    for r in tqdm(list(df.itertuples(index=False)), desc="verify+revise"):
        ro, cr = process_row(r); rows.append(ro); claim_rows.extend(cr)
    return pd.DataFrame(rows), pd.DataFrame(claim_rows)

# %%
# =====================================================================
# SANITY TESTS for the deterministic parts (no models needed)
# =====================================================================
assert soften_certainty("This will bring record growth.", "could")[0] == "This could bring record growth."
assert soften_certainty("Alcoa will definitely deliver.", "may")[0] == "Alcoa may deliver."
assert soften_certainty("Demand is going to rise.", "could")[0] == "Demand could rise."
assert soften_certainty("The plan guarantees margins.", "could")[0] == "The plan could help ensure margins."
assert inject_timeframe("Adjusted EBITDA increased 18% sequentially to $728 million, driven by metal prices.", "Q3 2021") == \
       "Adjusted EBITDA increased 18% sequentially to $728 million in Q3 2021, driven by metal prices."
assert inject_timeframe("Alcoa started a quarterly dividend.", "on the Q3 2021 earnings call") == "Alcoa started a quarterly dividend on the Q3 2021 earnings call."
n = extract_numbers("net debt of $2.0-2.5 billion and 4-6% growth, 86,000 tons, 2026 bonds")
assert [(x["kind"], x["value"]) for x in n] == [("usd", 2.0e9), ("usd", 2.5e9), ("pct", 4.0), ("pct", 6.0), ("num", 86000.0)], n
assert inject_timeframe("Alcoa initiated a dividend and a buyback, citing balance sheet strength.", "Q3 2021") == \
       "Alcoa initiated a dividend and a buyback in Q3 2021, citing balance sheet strength."
_b = "Earnings will be better in Q4, and the restart will bring 268,000 tons."
assert soften_claim_span(_b, "Earnings will be better in Q4", "could")[0] == "Earnings could be better in Q4, and the restart will bring 268,000 tons."
assert inject_timeframe("Revenue was $755M, up 8%.", "Q3 2021") == "Revenue was $755M in Q3 2021, up 8%."        # suffix units stay attached
assert number_tokens("Revenue was $755M in Q3 2021, up 8%.") == number_tokens("Revenue was $755M, up 8%.")
assert summary_has_period("Q1 results: Revenue rose 8% to $5 billion.") and summary_has_period("First Quarter Performance: EPS was $1.")
assert not summary_has_period("Revenue rose 8% to $5 billion, driven by volume.")
assert split_headline("Record quarter at 13-year highs: Alcoa posted $3.1 billion.")[0] == "Record quarter at 13-year highs"
assert extract_timeframes("in Q3 and the fourth quarter of 2021")["atoms"] == {"Q3", "Q4", "2021"}
_n = lambda t: extract_numbers(t)[0]
assert not numbers_match(_n("$812 million"), _n("$822 million")) and numbers_match(_n("$728 million"), _n("$728 million"))
assert numbers_match(_n("$1.4 billion"), _n("$1.45 billion")) and numbers_match(_n("about $100 million"), _n("$98 million"))
assert numbers_match(_n("86,000 tons"), _n("86 thousand tons")) and not numbers_match(_n("10%"), _n("13%"))
assert certainty_of("it will bring growth") == "strong" and certainty_of("it will bring growth if prices hold") == "hedged"

# --- regression: timeframe must not land inside the trailing "at an average price ... less than 75% of ..." phrase ---
_bb = ("The company repurchased 14.1 million common shares worth approximately $50 million at an average price of less than 80% "
       "of September 30 GAAP book value and less than 75% of economic book value.")
_fixed = inject_timeframe(_bb, "Q4 2020")
assert _fixed == ("The company repurchased 14.1 million common shares worth approximately $50 million in Q4 2020 at an average price of "
                  "less than 80% of September 30 GAAP book value and less than 75% of economic book value."), _fixed
assert number_tokens(_fixed) == number_tokens(_bb)
assert "75% in Q4 2020" not in _fixed
# --- fluency guard: refuse an insertion that would be followed by 'of' / 'than' / 'and' ... ---
assert inject_timeframe("Margin was 5% of revenue.", "Q3 2021") == "Margin was 5% of revenue."
assert inject_timeframe("Revenue rose 8% and margin expanded.", "Q3 2021") == "Revenue rose 8% and margin expanded."
# --- gate: a different claim count on re-extraction must not revert a clean revision ---
_vb = [dict(verdict="SUPPORTED", flags=["MISSING_TIMEFRAME"]) for _ in range(3)]
_va = [dict(verdict="SUPPORTED", flags=[]) for _ in range(2)]
assert do_no_harm("Revenue was $5 million.", "Revenue was $5 million in Q3 2021.", _vb, _va)[0]
assert not do_no_harm("Revenue was $5 million.", "Revenue was $5 million in Q3 2021.", _vb, [dict(verdict="CONTRADICTED", flags=[])] + _va)[0]
assert not summary_has_period("The company maintained its quarterly dividend of $0.06 per share.")
# --- v7: evidence-grounded gate (no models, no API) ---
_ev = [("12", "Adjusted EBITDA increased 19% sequentially to $728 million.")]
_corr = dict(evidence=_ev, context=_ev, cited_ids=["12"], corrections=[], doc_vocab=set(content_stems("the company posted record revenue growth of 8% adjusted ebitda increased 19% sequentially to 728 million", drop_numbers=False)))
assert evidence_number_gate("EBITDA rose 18% to $728 million.", "EBITDA rose 19% to $728 million.", _corr)[0]
assert not evidence_number_gate("EBITDA rose 18% to $728 million.", "EBITDA rose 21% to $728 million.", _corr)[0]
assert evidence_number_gate("EBITDA rose 18% to $728 million.", "EBITDA rose 18% to $728M.", _corr)[0]
_vb2 = [dict(verdict="SUPPORTED", flags=[]) for _ in range(3)]
_o, _c = "The company posted record revenue growth of 8%.", "The company posted revenue growth of 8%."
assert do_no_harm_evidence(_o, _c, _vb2, _vb2, _corr, dict(accept=True, resolved_errors=["not_in_transcript"], new_errors=[]))[0]
assert not do_no_harm_evidence(_o, _c, _vb2, _vb2, _corr, None)[0]
assert not do_no_harm_evidence(_o, _c, _vb2, _vb2, _corr, dict(accept=True, resolved_errors=["x"], new_errors=["y"]))[0]
assert not do_no_harm_evidence(_o, "The company posted revenue growth of 8% on zorbex quantum blockchain synergies.", _vb2, _vb2, _corr, dict(accept=True, resolved_errors=["x"], new_errors=[]))[0]
assert "MISSING_TIMEFRAME" not in LLM_TRIGGER_FLAGS or ENABLE_TIMEFRAME_INJECTION
print("all sanity tests passed")

# %%
# =====================================================================
# DEMO: one transcript (AA_q3_2021), claim-level view
# =====================================================================
pd.set_option("display.max_colwidth", 120, "display.width", 250)
_dd = DEMO_DOC if DEMO_DOC in set(master.doc_id) else master.doc_id.iloc[0]
demo = master[master.doc_id == _dd]
d_rows, d_claims = run_pipeline(demo)
show = d_claims.assign(claim=d_claims.claim.str.slice(0, 95))
print(show[["claim_id", "claim", "verdict", "entail", "flag_list"]].to_string(index=False))

# %%
# Before / after view of every revised sentence
for _, r in d_rows[d_rows.changed].iterrows():
    print(f"\n{r.sentence_id} [{r.model.split('/')[-1]}]")
    print("  BEFORE:", r.original); print("  AFTER :", r.revised)
    print("  fixed :", r.revisable_flags_before, "->", r.revisable_flags_after, "| changes:", [(c['type'], c.get('timeframe') or c.get('cue')) for c in r.changes])

# %%
# Evidence trail for one claim (what the retriever returned and why it was judged this way)
ex = d_claims.iloc[0]
print("CLAIM   :", ex.claim); print("VERDICT :", ex.verdict, "| entail", ex.entail, "| flags", ex.flag_list, "| numbers", ex.number_checks)
for e in ex.evidence_text.split(" || "): print("  EVIDENCE", e[:260])

# %%
# =====================================================================
# HAND-WRITTEN STRESS TESTS (AA_q3_2021): each line exercises one behaviour of the verifier / reviser
# =====================================================================
if DEMO_DOC in set(master.doc_id):
    cases = [
     ("T1", "Overstated certainty (transcript: 'should be even better')", "Management said earnings will be even better in the fourth quarter, and the Alumar restart will bring 268,000 metric tons of smelting capacity."),
     ("T2", "Wrong number", "Adjusted EBITDA increased 18% sequentially to $812 million."),
     ("T3", "Wrong direction", "Adjusted EBITDA fell 18% sequentially to $728 million."),
     ("T4", "Event announced on the call, no timeframe", "Alcoa started a quarterly dividend and authorized a new share repurchase program."),
     ("T5", "Missing timeframe on a quantified claim", "Revenues were $3.1 billion, up 10% sequentially."),
     ("T6", "Invented entity", "Alcoa acquired Zorbex Holdings and will double smelter output next year."),
    ]
    tdf = pd.DataFrame([dict(sentence_id=i, doc_id=DEMO_DOC, model="test", format="bullets5", unit_id=1, summary_sentence=t, assigned_to="x") for i, _, t in cases])
    t_rows, t_claims = run_pipeline(tdf)
    for (i, what, _), (_, r) in zip(cases, t_rows.iterrows()):
        cl = t_claims[t_claims.sentence_id == i]
        print(f"\n{i}  {what}\n  IN : {r.original}\n  OUT: {r.revised}" + ("" if r.changed else "   (unchanged)"))
        print("  verdicts:", dict(collections.Counter(cl.verdict)), "| flags:", sorted({f for fl in cl.flag_list for f in fl}))

# %%
# =====================================================================
# FULL RUN + OUTPUTS
# =====================================================================
RUN_FULL = True            # set False to skip the full dataset
if RUN_FULL:
    sent_df, claim_df = run_pipeline(master)
    sent_df.to_csv(f"{OUT_DIR}/revisions.csv", index=False)
    claim_df.to_csv(f"{OUT_DIR}/claim_verification.csv", index=False)
    print(f"{len(sent_df)} sentences | {len(claim_df)} claims -> {OUT_DIR}/")
    sent_df.to_json(f"{OUT_DIR}/revisions.jsonl", orient="records", lines=True, force_ascii=False)
    sent_df["revision_status"].value_counts(dropna=False).rename_axis("status").reset_index(name="count").to_csv(f"{OUT_DIR}/revision_status_counts.csv", index=False)
    print("\nRevision status:\n", sent_df.revision_status.value_counts().to_string())
    print("\nGate reasons:\n", sent_df[sent_df.revision_status == "reverted_by_gate"].gate_reason.value_counts().to_string())

    claim_df["short_model"] = claim_df.model.str.split("/").str[-1]
    verdicts = pd.crosstab(claim_df.short_model, claim_df.verdict, normalize="index").round(3)
    print("\nClaim verdicts by summariser:\n", verdicts)
    flag_counts = claim_df.explode("flag_list")["flag_list"].value_counts()
    print("\nFlag counts:\n", flag_counts.to_string())
    sent_df["short_model"] = sent_df.model.str.split("/").str[-1]
    print("\nSentences revised by summariser:\n", sent_df.groupby("short_model").changed.agg(["sum", "mean"]).round(3))
    fixed = sent_df[sent_df.changed]
    if len(fixed):
        resolved = fixed.apply(lambda r: not set(r.revisable_flags_after or []) & set(r.revisable_flags_before), axis=1).mean()
        print(f"\nRevised sentences whose targeted flag disappeared on re-verification: {resolved:.1%}")
    import matplotlib.pyplot as plt
    vcol = {"SUPPORTED": "#27ae60", "UNSUPPORTED": "#e1a100", "CONTRADICTED": "#c0392b"}
    ax = verdicts.plot(kind="bar", stacked=True, figsize=(7, 4), color=[vcol[c] for c in verdicts.columns])
    ax.set_ylabel("share of claims"); ax.set_title("Claim verdicts by summariser"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/verdicts_by_model.png", dpi=120); plt.show()

# %% [markdown]
# ## Notes & next steps
#
# * **Run order for real results:** set `CLAIM_BACKEND="openai"` (set `OPENAI_API_KEY` in the environment) or `"hf"` (GPU), `EMBED_BACKEND="embeddinggemma"`/`"qwen3"`, `NLI_BACKEND="hf"`. Every component prints which backend it actually loaded, so check the startup lines: the fallbacks (rules / LSA / lexical proxy) are for offline testing and will be noticeably weaker (the lexical proxy cannot detect contradictions on its own; only the number and direction checks can).
# * **Why attributes are recomputed from text:** a small LLM can invent a timeframe or flip a modal. The LLM only decides *how to split* the sentence; numbers, timeframes, certainty and direction are always re-derived from the claim text, and LLM claims whose content is not found in the source sentence are discarded.
# * **What the reviser deliberately does not do:** it never rewrites `CONTRADICTED`/`UNSUPPORTED` claims (that would polish a false statement). Those go to review; the human-labelled rows (`assigned_to` = labeler1/labeler2) are the natural gold set for tuning `ENTAIL_TAU`, `CONTRA_TAU` and the number tolerance.
# * **Timeframe injection** prefers a period named in the evidence, then "on the Qx earnings call" if the evidence says "today / this month", then the call's own quarter for past-tense statements. Forward-looking claims with no evidence period are left alone. The insertion point now stops before trailing "at / with / from / which ..." phrases, and the insertion is refused if it would split an "of / than / and ..." construction.
# * **Known limits:** derived numbers (sums, differences) are reported as `NUMBER_UNVERIFIED`; spoken number words ("two million") are not parsed; the direction check is a keyword heuristic; the call's own quarter used as a fallback period is not checked against as-of dates such as "September 30" (a Q3/Q4 mismatch can slip through).
