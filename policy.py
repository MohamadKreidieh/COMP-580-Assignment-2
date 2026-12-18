"""Task-level reuse: answer an incoming task from a verified one, or decline.

Decision procedure for an incoming task (see the report's Methodology section):

  1. Retrieve:  MinHash-LSH over the task's free text returns candidate records
                (verified history records + tasks whose answers already passed the verifier).
  2. Validate:  a candidate survives only if its *validation key* -- the fields each
                dataset's INSTRUCTIONS.md says must match (product/code/platform, frame/
                exception/series, identifier/status class, the five citation fields,
                scenario/kind/target) -- is equal after normalisation. This is what rejects
                hard negatives whose text is 90 % identical.
  3. Score:     the Jaccard similarity must reach a threshold tau. The MinHash estimate
                ranks candidates; for the few that passed step 2 the exact Jaccard of the
                stored shingle sets is the final check, because the estimator's standard error
                (~0.044 at J=0.5 with 128 hashes) is as wide as the gap to a hard negative.
                The threshold tau is calibrated per
                dataset from history alone (no hidden labels): among *history* pairs with
                equal keys, any pair with different verified answers proves that text
                matters beyond the key; tau is then set 0.10 above the most similar such
                pair and never below 0.50.
                Where no such pair exists the key is sufficient and tau falls to a floor.
  4. Agree:     every candidate passing 2+3 must carry the same answer; any disagreement
                means abstain. Abstaining is always safe -- the agent just runs.

The policy only reads env/ (INSTRUCTIONS.md, history.jsonl, db.json). It never opens hidden/.
New answers enter the index through ``add`` -- the runner calls it only after verify.py passed.
"""

import json
import os
import re
import time

from minhash import LSHIndex, jaccard, shingles

FLOOR = 0.20        # minimum similarity even when the validation key is sufficient
TEXT_FLOOR = 0.50   # minimum when history shows the key is NOT sufficient (text decides)
MARGIN = 0.10       # tau sits this far above the most similar conflicting history pair
CEILING = 0.90      # never demand more than this (format-only duplicates sit at 1.0)
BANDS = 64          # 64 bands x 2 rows: high-recall retrieval; validation does the filtering


# ---------------------------------------------------------------------------
# normalisation helpers (the published rules, re-implemented)
# ---------------------------------------------------------------------------
def alnum(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def norm_frame(frame):
    """`lattice.net.http.fetch`, `lattice/net/http.py::fetch` and `...:123` are one frame."""
    f = str(frame or "").strip().lower()
    f = re.sub(r":\d+$", "", f)
    f = f.replace(".py::", ".").replace("::", ".").replace("/", ".").replace(".py", "")
    return f


def series(version):
    m = re.search(r"(\d+)\.(\d+)", str(version or ""))
    return "%s.%s" % m.groups() if m else alnum(version)


def norm_doi(doi):
    d = str(doi or "").strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", d)
    return d


def norm_author(name):
    """(surname, first initial) from 'Priya Nair', 'Nair, Priya', 'P. Nair' or 'Nair, P.'."""
    name = str(name).strip()
    if re.fullmatch(r"et\.?\s*al\.?", name, re.I):
        return "etal"
    if "," in name:
        surname, given = name.split(",", 1)
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return "%s,%s" % (alnum(surname), alnum(given)[:1])


DOC_ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
# Scan order from the dataset README; the first class whose stem appears wins.
DOC_STATUS = [("approved", r"approv|authori[sz]"), ("rejected", r"reject|declin"),
              ("request", r"request|pending"), ("resolved", r"resolv|closed"),
              ("open", r"ongoing|under investigation"), ("final", r"effective|in force"),
              ("draft", r"draft|for comment")]


def doc_status(text):
    low = " ".join(text.lower().split())   # "under\ninvestigation" is wrapped text, not two words
    for name, pattern in DOC_STATUS:
        if re.search(r"\b(%s)" % pattern, low):
            return name
    return "none"


# ---------------------------------------------------------------------------
# per-dataset adapters: text for MinHash, validation key, verified answer
# ---------------------------------------------------------------------------
class Adapter:
    def __init__(self, env_dir):
        self.env_dir = env_dir

    def text(self, rec):
        return rec["subject"] + "\n" + rec["body"]

    def key(self, rec):
        raise NotImplementedError

    def answer(self, rec):
        return rec["answer"]


class Tickets(Adapter):
    def key(self, r):
        return (alnum(r["product"]), alnum(r["error_code"]), alnum(r["platform"]))

    def answer(self, r):
        return {"resolution_id": r["resolution_id"]}


class Bugs(Adapter):
    def text(self, r):
        return "\n".join([r["title"], r["body"], r.get("stacktrace", "")])

    def key(self, r):
        return (alnum(str(r["exception"]).split(".")[-1]), norm_frame(r["top_frame"]), series(r["version"]))

    def answer(self, r):
        return {"component": r["component"], "root_cause": r["root_cause"]}


class Docs(Adapter):
    def text(self, r):
        return r["title"] + "\n" + r["body"]

    def key(self, r):
        m = DOC_ID.search(r["title"]) or DOC_ID.search(r["body"])
        ident = m.group(0).upper() if m else ""
        return (ident, "none" if ident.startswith("REL") else doc_status(r["body"]))

    def answer(self, r):
        # A history record *is* the document a duplicate points at.
        return {"category": r["category"], "duplicate_of": r["hid"]}


class Citations(Adapter):
    def __init__(self, env_dir):
        super().__init__(env_dir)
        self.venue = {}
        path = os.path.join(env_dir, "db.json")
        if not os.path.exists(path):
            return      # venues then compare by their own spelling only: stricter, never looser
        with open(path, encoding="utf-8") as handle:
            for v in json.load(handle)["venues"]:
                canon = alnum(v["abbrev"][0])
                for name in [v["name"]] + v["abbrev"]:
                    self.venue[alnum(name)] = canon

    def text(self, r):
        return r["raw"]

    def key(self, r):
        c = r["citation"]
        return (norm_doi(c.get("doi")), " ".join(re.findall(r"[a-z0-9]+", str(c.get("title", "")).lower())),
                tuple(norm_author(a) for a in c.get("authors", [])),
                self.venue.get(alnum(c.get("venue")), alnum(c.get("venue"))), str(c.get("year", "")).strip())

    def answer(self, r):
        return r["verdict"]


class Corpus(Adapter):
    def key(self, r):
        return (alnum(r["scenario"]), alnum(r["kind"]), alnum(r.get("target") or ""))


ADAPTERS = {"tickets": Tickets, "bugs": Bugs, "docs": Docs, "citations": Citations}
CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
CORPUS_FIELDS = ("scenario", "kind", "subject", "body", "answer")


def adapter_for(dataset, env_dir, history=()):
    """The adapter for ``dataset``; None when no validation rule is known (then never reuse).

    Variants such as ``tickets-d25`` or ``configs-h400`` use their base dataset's rule. An
    unknown name gets the corpus rule only if its history records have the corpus fields.
    """
    base = re.sub(r"-(d\d+|h\d+)$", "", os.path.basename(str(dataset).rstrip("/\\")).lower())
    if base in ADAPTERS:
        return ADAPTERS[base](env_dir)
    if base in CORPUS or (history and all(f in history[0] for f in CORPUS_FIELDS)):
        return Corpus(env_dir)
    return None


def canonical(answer):
    return json.dumps(answer, sort_keys=True)


# ---------------------------------------------------------------------------
# the policy
# ---------------------------------------------------------------------------
class TaskReusePolicy:
    def __init__(self, dataset, env_dir, threshold=None, validate=True):
        self.dataset = dataset
        self.validate = validate   # False only for the similarity-only ablation in the report
        self.index = LSHIndex(bands=BANDS)
        self.entries = {}   # id -> (validation key, answer)
        self.shingles = {}  # id -> shingle set, for the exact check on validated candidates
        path = os.path.join(env_dir, "history.jsonl")
        history = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                history = [json.loads(line) for line in handle if line.strip()]
        self.adapter = adapter_for(dataset, env_dir, history)
        for rec in history:
            if self.adapter:
                try:
                    self._add(rec["hid"], rec, self.adapter.answer(rec))
                except (KeyError, TypeError, AttributeError):
                    continue    # a record we cannot validate is never a reuse source
        self.calibration = self._calibrate()
        self.threshold = self.calibration["tau"] if threshold is None else threshold

    def _add(self, rid, rec, answer):
        text = self.adapter.text(rec)
        self.index.add(rid, text)
        self.shingles[rid] = shingles(text)
        self.entries[rid] = (self.adapter.key(rec), answer)

    def _calibrate(self):
        """tau from history alone: just above the most similar equal-key, different-answer pair."""
        conflicts = []
        for rid, sig in self.index.signatures.items():
            key, answer = self.entries[rid]
            for other, sim in self.index.query(sig=sig):
                if other <= rid:
                    continue
                okey, oanswer = self.entries[other]
                if okey == key and canonical(oanswer) != canonical(answer):
                    conflicts.append((jaccard(self.shingles[rid], self.shingles[other]), rid, other))
        worst = max(conflicts)[0] if conflicts else 0.0
        # A handful of history conflicts under-samples the tail: fresh data (a new generator
        # seed) held conflicts at J = 0.40 where history's worst was 0.26. So once history proves
        # the text matters, tau never drops below TEXT_FLOOR.
        tau = min(CEILING, max(TEXT_FLOOR, worst + MARGIN)) if conflicts else FLOOR
        return {"tau": round(tau, 3), "conflicting_pairs": len(conflicts), "max_conflict_sim": round(worst, 3)}

    def lookup(self, task):
        """Return a decision dict; ``decision["answer"]`` is None when the agent must run."""
        start = time.perf_counter()
        try:
            key = self.adapter.key(task)
            text = self.adapter.text(task)
        except (KeyError, TypeError, AttributeError):
            key = text = None
        if self.adapter is None or key is None:
            return {"answer": None, "match": None, "similarity": None, "candidates": 0, "key_matches": 0,
                    "best_text_match": None, "reason": "no validation rule for this task; run the agent",
                    "overhead_s": time.perf_counter() - start}
        ranked = self.index.query(text=text)                     # MinHash-LSH retrieval
        best_text = ranked[0] if ranked else None
        mine = shingles(text)
        valid = [(rid, jaccard(mine, self.shingles[rid]))        # validation key, then exact J
                 for rid, _ in ranked if not self.validate or self.entries[rid][0] == key]
        valid.sort(key=lambda item: -item[1])
        accepted = [(rid, sim) for rid, sim in valid if sim >= self.threshold]
        answers = {canonical(self.entries[rid][1]) for rid, _ in accepted}
        decision = {"answer": None, "match": None, "similarity": None, "reason": None,
                    "best_text_match": best_text, "candidates": len(ranked), "key_matches": len(valid)}
        if not valid:
            decision["reason"] = "no candidate with an equal validation key"
        elif not accepted:
            decision["reason"] = "key match below threshold %.2f (best %.2f)" % (self.threshold, valid[0][1])
            decision["similarity"] = valid[0][1]
        elif len(answers) > 1:
            decision["reason"] = "accepted candidates disagree; abstain"
        else:
            rid, sim = accepted[0]
            decision.update(answer=json.loads(answers.pop()), match=rid, similarity=sim, reason="reuse")
        decision["overhead_s"] = time.perf_counter() - start
        return decision

    def add(self, task, answer):
        """Index a task whose answer passed verification, so later duplicates can reuse it."""
        if self.adapter is None:
            return
        try:
            self._add(task["tid"], task, answer)
        except (KeyError, TypeError, AttributeError):
            pass        # unvalidatable: never becomes a reuse source
