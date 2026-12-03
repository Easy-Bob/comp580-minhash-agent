"""Task-level reuse: answer an incoming task from a verified earlier one, or abstain.

    policy = TaskReuse("tickets", "<dataset>/env")   # indexes env/history.jsonl
    hit = policy.lookup(task)   # None, or {"answer": {...}, "match": id, "score": J}
    policy.add(task, answer)    # call only after verify.py passed

A candidate's answer is reused only when all of these hold:
  1. MinHash/LSH retrieves it and its estimated Jaccard >= the dataset threshold;
  2. its validation key, built from the dataset's visible same-item rule (README /
     INSTRUCTIONS), equals the task's exactly;
  3. every candidate passing 1 and 2 carries the same answer;
  4. the stored answer has the fields the dataset's answer.json requires.

Similarity alone is not enough: hard negatives (one decisive slot flipped) share
50-95 % of their shingles with their twin. The key catches flips of visible fields;
the threshold has to catch flips that live only in the text (the ticket "cue").

The threshold is calibrated at start-up from history.jsonl alone, never from hidden
labels: leave-one-out over history, take the highest similarity of any same-key pair
with different answers, add MARGIN, and never go below the dataset's floor.
"""
import json
import os
import re

import minhash

MARGIN = 0.05
FLOOR_SUFFICIENT = 0.3   # key is a complete same-item test; the threshold only filters noise
FLOOR_TEXT = 0.6         # key is necessary but not sufficient; the text must carry the rest
FLOOR_UNKNOWN = 0.9      # dataset without a spec: generic identifier key, near-exact text


# ---------------------------------------------------------------- normalisers

def norm(s):
    """Lower-case letters and digits only: 'Sync Vault' == 'syncvault'."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def norm_id(s):
    """Identifier as (letters, integer) runs: 'E-1042' == 'e1042', 'R-07' == 'R-7'."""
    return tuple(int(p) if p.isdigit() else p for p in re.findall(r"[a-z]+|\d+", str(s).lower()))


def norm_frame(frame):
    """'lattice/net/http.py::fetch' and 'lattice.net.http.fetch' -> 'lattice.net.http.fetch'."""
    f = re.sub(r":\d+", "", str(frame).lower().strip())      # drop line numbers
    f = f.replace(".py", "").replace("::", ".").replace("/", ".")
    return f.strip(".")


def norm_doi(doi):
    d = str(doi or "").strip().lower()
    return re.sub(r"^(doi:\s*|https?://(dx\.)?doi\.org/)", "", d)


def norm_author(name):
    """(surname, first initial): 'Priya Nair', 'Nair, P.', 'P. Nair' -> ('nair', 'p')."""
    name = name.strip()
    if re.fullmatch(r"et\.? al\.?", name, re.I):
        return ("et al",)
    if "," in name:
        surname, given = name.split(",", 1)
    else:
        parts = name.split()
        surname, given = parts[-1], " ".join(parts[:-1])
    given = norm(given)
    return (norm(surname), given[:1])


# --------------------------------------------------------- per-dataset specs
# key(record)    -> hashable validation key, or None when it cannot be built (no reuse)
# text(record)   -> the text that is shingled for MinHash
# answer(record) -> the verified answer stored on a history record
# required       -> keys answer.json must contain (None: any non-empty object)

def _tickets_key(r):
    return (norm(r["product"]), norm_id(r["error_code"]), norm(r["platform"]))


def _bugs_key(r):
    exception = str(r["exception"]).split(".")[-1].lower()     # no module prefix
    series = re.search(r"\d+\.\d+", str(r["version"]))
    return (exception, norm_frame(r["top_frame"]), series and series.group())


DOC_ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
DOC_STATUS = {  # class -> words, any inflection (INSTRUCTIONS.md, Categories)
    "approved": r"approv\w*|authori[sz]\w*", "rejected": r"reject\w*|declin\w*",
    "request": r"request\w*|pending", "resolved": r"resolv\w*|closed?|closing|closure",
    "open": r"ongoing|under investigation", "final": r"effective|in force",
    "draft": r"draft\w*|for comment",
}


def _docs_key(r):
    m = DOC_ID.search(r["title"]) or DOC_ID.search(r["body"])
    if not m:
        return None
    ident = m.group().upper()
    found = {c for c, words in DOC_STATUS.items() if re.search(r"\b(%s)\b" % words, r["body"], re.I)}
    if ident.startswith("REL"):
        return (ident, None) if not found else None
    return (ident, found.pop()) if len(found) == 1 else None   # none or ambiguous: abstain


def _corpus_key(r):
    target = r.get("target")
    return (norm(r["scenario"]), str(r["kind"]).strip().lower(), None if target is None else norm(target))


def _text(*fields):
    return lambda r: "\n".join(str(r.get(f) or "") for f in fields)


class Spec:
    def __init__(self, key, text, answer, required, floor):
        self.key, self.text, self.answer, self.required, self.floor = key, text, answer, required, floor


CORPUS_SPEC = Spec(_corpus_key, _text("subject", "body"), lambda r: r["answer"], None, FLOOR_SUFFICIENT)

SPECS = {
    "tickets": Spec(_tickets_key, _text("subject", "body"),
                    lambda r: {"resolution_id": r["resolution_id"]}, ["resolution_id"], FLOOR_TEXT),
    "bugs": Spec(_bugs_key, _text("title", "body", "stacktrace"),
                 lambda r: {"component": r["component"], "root_cause": r["root_cause"]},
                 ["component", "root_cause"], FLOOR_TEXT),
    # a reused docs answer must point duplicate_of at the matched history record
    "docs": Spec(_docs_key, _text("title", "body"),
                 lambda r: {"category": r["category"], "duplicate_of": r["hid"]},
                 ["category", "duplicate_of"], FLOOR_SUFFICIENT),
    "citations": None,  # built per instance: the venue aliases come from env/db.json
    **{name: CORPUS_SPEC for name in ("hosts", "configs", "code", "threads", "revisions", "logs")},
}


def citations_spec(env):
    """Five normalised graded fields (INSTRUCTIONS.md, Validation). The structured form is
    authoritative, so MinHash shingles its canonical rendering, not the styled `raw` string."""
    alias = {}
    db = os.path.join(env, "db.json")
    if os.path.exists(db):
        with open(db, encoding="utf-8") as f:
            for venue in json.load(f).get("venues", []):
                for name in [venue["name"], *venue.get("abbrev", [])]:
                    alias[norm(name)] = norm((venue.get("abbrev") or [venue["name"]])[0])

    def fields(r):
        c = r["citation"]
        return (norm_doi(c.get("doi")),
                " ".join(re.findall(r"[a-z0-9]+", str(c.get("title", "")).lower())),
                tuple(norm_author(a) for a in c.get("authors", [])),
                alias.get(norm(c.get("venue", "")), norm(c.get("venue", ""))),
                str(c.get("year", "")).strip())

    def text(r):
        doi, title, authors, venue, year = fields(r)
        return " ".join([title, *(" ".join(a) for a in authors), venue, year, doi])

    return Spec(fields, text, lambda r: r["verdict"], ["doi", "status", "wrong_fields"], FLOOR_SUFFICIENT)


META = {"tid", "hid", "seq", "answer"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def generic_spec():
    """Unknown dataset: identifier-like fields (no spaces, not dates) must match exactly,
    the remaining free text must be near-identical, and history must carry `answer`."""
    def scalars(r):
        return {k: v for k, v in r.items() if k not in META and isinstance(v, (str, int, float))
                and not DATE.match(str(v))}

    def key(r):
        return tuple(sorted((k, norm(v)) for k, v in scalars(r).items() if " " not in str(v)))

    def text(r):
        return "\n".join(str(v) for k, v in sorted(scalars(r).items()) if " " in str(v))

    return Spec(key, text, lambda r: r.get("answer"), None, FLOOR_UNKNOWN)


# ------------------------------------------------------------------- policy

def _answer_id(answer):
    """Canonical form for 'do two candidates agree?': case-free strings, lists as sets."""
    def canon(v):
        if isinstance(v, dict):
            return {k: canon(x) for k, x in v.items()}
        if isinstance(v, list):
            return sorted((canon(x) for x in v), key=json.dumps)
        return v.lower() if isinstance(v, str) else v
    return json.dumps(canon(answer), sort_keys=True)


class TaskReuse:
    def __init__(self, dataset, env, bands=64, rows=2):
        self.spec = SPECS.get(dataset) or (citations_spec(env) if dataset == "citations" else generic_spec())
        self.mh = minhash.MinHash()
        # 64 x 2 bands catch pairs from J ~ 0.15 up, below every floor, so the threshold
        # (applied to re-scored candidates) decides and LSH only prunes the search.
        self.index = minhash.LSHIndex(bands, rows)
        self.entries = {}          # id -> (validation key, verified answer)
        self.last = None           # why the latest lookup decided as it did
        with open(os.path.join(env, "history.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self._add(rec["hid"], rec, self.spec.answer(rec))
        self.threshold, self.calibration = self._calibrate()

    def _valid(self, answer):
        if not isinstance(answer, dict) or not answer:
            return False
        return all(k in answer for k in (self.spec.required or []))

    def _key(self, record):
        try:
            return self.spec.key(record)
        except (KeyError, TypeError, AttributeError):
            return None

    def _add(self, ident, record, answer):
        if ident in self.entries or not self._valid(answer):
            return
        self.entries[ident] = (self._key(record), answer)
        self.index.add(ident, self.mh.signature(self.spec.text(record)))

    def _calibrate(self):
        """Leave-one-out over history: the most similar same-key pair whose answers
        differ is a hard negative the threshold must reject."""
        worst, pair = 0.0, None
        for ident, (key, answer) in self.entries.items():
            if key is None:
                continue
            for other, j in self.index.query(self.index.sigs[ident]):
                okey, oanswer = self.entries[other]
                if other != ident and okey == key and j > worst and \
                        _answer_id(self._comparable(oanswer)) != _answer_id(self._comparable(answer)):
                    worst, pair = j, (ident, other)
        threshold = min(1.0, max(self.spec.floor, round(worst + MARGIN, 2)))
        return threshold, {"floor": self.spec.floor, "worst_negative": worst, "pair": pair}

    def _comparable(self, answer):
        """docs: duplicate_of names the record itself, so compare categories only."""
        return {k: v for k, v in answer.items() if k != "duplicate_of"} \
            if self.spec.required == ["category", "duplicate_of"] else answer

    def lookup(self, task):
        key = self._key(task)
        if key is None:
            self.last = {"reason": "no_key"}
            return None
        sig = self.mh.signature(self.spec.text(task))
        near = self.index.query(sig, threshold=self.threshold)
        same = [(i, j) for i, j in near if self.entries[i][0] == key]
        self.last = {"reason": None, "near": near[:3], "same_key": same[:3]}
        if not same:
            self.last["reason"] = "key_mismatch" if near else "no_candidate"
            return None
        if len({_answer_id(self.entries[i][1]) for i, _ in same}) > 1:
            self.last["reason"] = "conflict"
            return None
        best, score = same[0]
        self.last["reason"] = "reuse"
        return {"answer": json.loads(json.dumps(self.entries[best][1])), "match": best, "score": score}

    def add(self, task, answer):
        """Index a task whose answer passed verify.py."""
        self._add(task["tid"], task, answer)
