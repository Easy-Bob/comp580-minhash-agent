"""Content-level reuse: show a repeated tool output as a reference plus the exact differences.

    tools = content.wrap_tools(spartacus.tools.core_tools(workdir))  # same-name tools win
    content.reset()          # before each task
    content.stats()          # after it: counts, characters in and out, processing time

Within one trajectory every output of read_file / grep / bash is remembered. A new
output is abbreviated in one of three ways, all marked [reuse]:

  identical  an exact repeat of an earlier output (sha256);
  diff       a near-duplicate of an earlier output (MinHash/LSH finds the closest few,
             difflib gives the exact changed lines, the shortest rendering wins):
                 [reuse] read_file inventory/web-02.txt: same as output #1 (...) except the
                 lines below. Every line not listed equals the line it replaces in output #1.
                 lines 12-13 (were #1 lines 12-13):
                 12	uptime_days = 41
  quote      a '> '-quoted block that is an earlier output's lines exactly, folded to
             one line (mail replies quote the previous message), everything else shown.

Safety, any failure returns the original output unchanged:
  * lossless: every abbreviation is expanded back from the references and must equal
    the original exactly; changed lines are copied verbatim, so numbers, identifiers
    and configuration keys always reach the model;
  * worthwhile: outputs under MIN_CHARS pass through, and an abbreviation longer than
    MAX_RATIO of the original is dropped;
  * references are always full outputs, never abbreviations, so no chains form;
  * errors pass through, and the write tools are never wrapped.
The harness only compacts past ~600K tokens, so the referenced outputs stay in context.
"""
import difflib
import hashlib
import re
import time

import minhash

WRAPPED = ("read_file", "grep", "bash")
MIN_CHARS = 500     # shorter outputs cannot save enough to be worth a reference
MIN_SIM = 0.3       # MinHash pre-filter for diffs; the exact diff and MAX_RATIO decide
MAX_RATIO = 0.75    # an abbreviation must save at least a quarter of the original
                    # (offline sweep: 0.5 -> 0.75 lifts threads from 7 % to 20 % saved,
                    #  hosts/configs/code/revisions are unchanged, their diffs are far shorter)
TOP_K = 3           # diff references tried per output
MIN_QUOTE = 3       # shortest quoted block worth folding, in lines
NUMBERED = re.compile(r"^(\d+)\t(.*)$")
QUOTED = re.compile(r"^>( |$)")

_mh = minhash.MinHash()


class Cache:
    def __init__(self):
        self.outputs = []                    # [(label, lines, numbered)] = output #1, #2, ...
        self.exact = {}                      # sha256 of output -> output number
        self.index = minhash.LSHIndex(64, 2)
        self.counts = {"outputs": 0, "identical": 0, "diff": 0, "quote": 0, "passthrough": 0}
        self.chars_in = self.chars_out = 0
        self.seconds = 0.0


_cache = Cache()


def reset():
    global _cache
    _cache = Cache()


def stats():
    c = _cache
    return {"content_" + k: v for k, v in c.counts.items()} | {
        "content_chars_in": c.chars_in, "content_chars_out": c.chars_out, "content_s": c.seconds}


# ------------------------------------------------------------------ lines

def split(output, numbered):
    """Lines of an output; read_file's 'N<TAB>' prefixes are stripped so an inserted
    line does not make every later line differ."""
    lines = output.split("\n")
    if numbered and all(NUMBERED.match(l) for l in lines):
        return [NUMBERED.match(l).group(2) for l in lines], True
    return lines, False


def show(lines, start, end, numbered):
    return ["%d\t%s" % (n + 1, lines[n]) if numbered else lines[n] for n in range(start, end)]


def span(a, b):
    return "line %d" % (a + 1) if b - a == 1 else "lines %d-%d" % (a + 1, b)


# ------------------------------------------------------------------- diff

def hunks(ref, new):
    """Non-equal opcodes as (ref_start, ref_end, new_start, new_end); 0-based, half-open."""
    sm = difflib.SequenceMatcher(None, ref, new, autojunk=False)
    return [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


def apply_hunks(ref, new, hs):
    out, pos = [], 0
    for i1, i2, j1, j2 in hs:
        out += ref[pos:i1] + new[j1:j2]
        pos = i2
    return out + ref[pos:]


def render_diff(label, k, ref_label, new, hs, numbered):
    out = ["[reuse] %s: same as output #%d (%s) except the lines below. Every line not "
           "listed equals the line it replaces in output #%d%s." % (
               label, k, ref_label, k, "; line numbers are this file's" if numbered else "")]
    for i1, i2, j1, j2 in hs:
        if j1 == j2:
            out.append("%s of output #%d removed" % (span(i1, i2), k))
            continue
        where = "were #%d %s" % (k, span(i1, i2)) if i1 < i2 else "added after #%d line %d" % (k, i1)
        out.append("%s (%s):" % (span(j1, j2), where))
        out += show(new, j1, j2, numbered)
    return "\n".join(out)


# ----------------------------------------------------------------- quotes

def quote(line):
    return "> " + line if line else ">"


def find_slice(block, outputs):
    """(output number, start) of the most recent earlier output containing `block`."""
    for k in range(len(outputs), 0, -1):
        ref = outputs[k - 1][1]
        for p in range(len(ref) - len(block) + 1):
            if ref[p] == block[0] and ref[p:p + len(block)] == block:
                return k, p
    return None


def quote_folds(lines, outputs):
    """[(start, end, k, ref_start)]: runs of quoted lines equal to output #k's lines."""
    folds, i = [], 0
    while i < len(lines):
        if not QUOTED.match(lines[i]):
            i += 1
            continue
        j = i
        while j < len(lines) and QUOTED.match(lines[j]):
            j += 1
        block = [l[2:] for l in lines[i:j]]
        if j - i >= MIN_QUOTE and [quote(b) for b in block] == lines[i:j]:
            hit = find_slice(block, outputs)
            if hit:
                folds.append((i, j, *hit))
        i = j
    return folds


def apply_folds(lines, folds, outputs):
    out, pos = [], 0
    for i, j, k, p in folds:
        out += lines[pos:i] + [quote(l) for l in outputs[k - 1][1][p:p + j - i]]
        pos = j
    return out + lines[pos:]


def render_quotes(label, lines, folds, numbered):
    out = ["[reuse] %s: quoted blocks that repeat earlier outputs are folded; every other line "
           "is shown%s." % (label, " with this file's line numbers" if numbered else "")]
    pos = 0
    for i, j, k, p in folds:
        out += show(lines, pos, i, numbered)
        out.append("%s: quote of output #%d %s (each line prefixed with '> ', an empty line as '>')"
                   % (span(i, j), k, span(p, p + j - i)))
        pos = j
    return "\n".join(out + show(lines, pos, len(lines), numbered))


# ------------------------------------------------------------------ the layer

def process(label, output, numbered=False):
    """Return the text to show the model for this tool output."""
    if not isinstance(output, str):
        return output
    t0 = time.perf_counter()
    c = _cache
    kind, shown = _process(c, label, output, numbered)
    c.counts["outputs"] += 1
    c.counts[kind] += 1
    c.chars_in += len(output)
    c.chars_out += len(shown)
    c.seconds += time.perf_counter() - t0
    return shown


def _process(c, label, output, numbered):
    if output.startswith("ERROR"):
        return "passthrough", output
    digest = hashlib.sha256(output.encode()).hexdigest()
    if digest in c.exact:
        k = c.exact[digest]
        text = "[reuse] identical to output #%d (%s): nothing differs." % (k, c.outputs[k - 1][0])
        return ("identical", text) if len(output) >= MIN_CHARS else ("passthrough", output)

    lines, numbered = split(output, numbered)
    sig = _mh.signature("\n".join(lines))
    candidates = []
    if len(output) >= MIN_CHARS:
        for k, _ in c.index.query(sig, threshold=MIN_SIM, top_k=TOP_K):
            ref_label, ref, ref_numbered = c.outputs[k - 1]
            hs = hunks(ref, lines)
            if ref_numbered == numbered and apply_hunks(ref, lines, hs) == lines:
                candidates.append(("diff", render_diff(label, k, ref_label, lines, hs, numbered)))
        folds = quote_folds(lines, c.outputs)
        if folds and apply_folds(lines, folds, c.outputs) == lines:
            candidates.append(("quote", render_quotes(label, lines, folds, numbered)))

    # every full output becomes a reference, short ones too (replies quote short mails)
    c.outputs.append((label, lines, numbered))
    c.exact[digest] = len(c.outputs)
    c.index.add(len(c.outputs), sig)

    best = min(candidates, key=lambda kt: len(kt[1]), default=None)
    if best and len(best[1]) <= MAX_RATIO * len(output):
        return best
    return "passthrough", output


def wrap_tools(tools):
    """Same tools, with read_file, grep and bash outputs passed through `process`."""
    def wrapped(t):
        def run(**args):
            arg = args.get("path") or args.get("command") or args.get("regex") or next(iter(args.values()), "")
            return process("%s %s" % (t.name, str(arg)[:120]), t.run(**args), numbered=(t.name == "read_file"))
        return type(t)(t.name, t.spec, run)
    return [wrapped(t) if t.name in WRAPPED else t for t in tools]
