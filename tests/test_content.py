import glob
import os
import random
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import content as C  # noqa: E402
from spartacus import tools as sp_tools  # noqa: E402

DATASETS = ROOT / "Assignment2_COMP_580" / "assignment2" / "datasets"
CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]


def decode(shown, history):
    """Rebuild the full output from what the model sees, using only earlier outputs.
    `history` maps output number -> the full output text the model saw for it."""
    if not shown.startswith("[reuse]"):
        return shown
    if shown.split("\n", 1)[0].endswith(("folded; every other line is shown.",
                                         "with this file's line numbers.")):
        return decode_quotes(shown, history)
    m = re.match(r"\[reuse\] .*?output #(\d+)", shown)
    ref_text = history[int(m.group(1))]
    numbered = "line numbers are this file's" in shown.split("\n", 1)[0]
    ref = [re.sub(r"^\d+\t", "", l) for l in ref_text.split("\n")] if numbered else ref_text.split("\n")
    if shown.startswith("[reuse] identical"):
        return ref_text
    out, pos, lines = [], 0, shown.split("\n")[1:]
    i = 0
    while i < len(lines):
        head = lines[i]
        rem = re.match(r"lines? (\d+)(?:-(\d+))? of output #\d+ removed", head)
        if rem:
            a, b = int(rem.group(1)) - 1, int(rem.group(2) or rem.group(1))
            out += ref[pos:a]
            pos, i = b, i + 1
            continue
        h = re.match(r"lines? (\d+)(?:-(\d+))? \((?:were #\d+ lines? (\d+)(?:-(\d+))?|added after #\d+ line (\d+))\):", head)
        n = int(h.group(2) or h.group(1)) - int(h.group(1)) + 1
        if h.group(3):
            a, b = int(h.group(3)) - 1, int(h.group(4) or h.group(3))
        else:
            a = b = int(h.group(5))
        out += ref[pos:a]
        new = lines[i + 1:i + 1 + n]
        out += [re.sub(r"^\d+\t", "", l) for l in new] if numbered else new
        pos, i = b, i + 1 + n
    out += ref[pos:]
    return "\n".join("%d\t%s" % (k, l) for k, l in enumerate(out, 1)) if numbered else "\n".join(out)


def decode_quotes(shown, history):
    numbered = shown.split("\n", 1)[0].endswith("with this file's line numbers.")
    out = []
    for line in shown.split("\n")[1:]:
        f = re.match(r"lines? \d+(?:-\d+)?: quote of output #(\d+) lines? (\d+)(?:-(\d+))? \(", line)
        if f:
            ref = history[int(f.group(1))].split("\n")
            if numbered:
                ref = [re.sub(r"^\d+\t", "", l) for l in ref]
            a, b = int(f.group(2)) - 1, int(f.group(3) or f.group(2))
            out += ["> " + l if l else ">" for l in ref[a:b]]
        else:
            out.append(re.sub(r"^\d+\t", "", line) if numbered else line)
    return "\n".join("%d\t%s" % (k, l) for k, l in enumerate(out, 1)) if numbered else "\n".join(out)


SEEN = set()


def is_reference(full, shown):
    """Mirror of the cache: every output except errors and exact repeats is a reference."""
    if full.startswith("ERROR") or full in SEEN:
        return False
    SEEN.add(full)
    return True


class TestRoundTrip(unittest.TestCase):
    def setUp(self):
        C.reset()
        SEEN.clear()

    def test_quoted_reply_is_folded(self):
        first = "\n".join(["From: Nora", "Subject: Sponsorship", ""] +
                          ["I would like to sponsor the conference at the silver tier, line %d." % i
                           for i in range(8)] + ["", "-- ", "Nora"])
        body = first.split("\n")[3:]
        reply = "\n".join(["From: Mei", "Subject: Re: Sponsorship", "", "Approved, go ahead.", "",
                           "On Thu, Nora wrote:"] + ["> " + l if l else ">" for l in body])
        shown = self.check([first, reply])
        self.assertIn("quote of output #1 lines 4-14", shown[1])
        self.assertIn("Approved, go ahead.", shown[1])

    def check(self, outputs, numbered=False):
        """Feed outputs in order; every shown text must decode to the original."""
        history, shown_all = {}, []
        for text in outputs:
            shown = C.process("read_file f", text, numbered=numbered)
            self.assertEqual(decode(shown, history), text)
            if is_reference(text, shown):
                history[len(history) + 1] = text
            shown_all.append(shown)
        return shown_all

    def test_random_perturbations(self):
        rng = random.Random(580)
        base = ["key_%03d = %d" % (i, rng.randrange(1000)) for i in range(120)]
        outs = []
        for _ in range(12):
            lines = list(base)
            for _ in range(rng.randrange(1, 6)):
                op, at = rng.choice("rid"), rng.randrange(len(lines))
                if op == "r":
                    lines[at] = "key_%03d = %d" % (at, rng.randrange(10 ** 6))
                elif op == "i":
                    lines.insert(at, "inserted = %d" % rng.randrange(10 ** 6))
                else:
                    del lines[at]
            outs.append("\n".join(lines))
        shown = self.check(outs)
        self.assertTrue(any(s.startswith("[reuse]") for s in shown[1:]))

    def test_numbered_read_file_insert_does_not_shift_everything(self):
        a = ["line %d" % i for i in range(100)]
        b = a[:10] + ["NEW timeout = 45"] + a[10:]
        num = lambda ls: "\n".join("%d\t%s" % (n, l) for n, l in enumerate(ls, 1))
        shown = self.check([num(a), num(b)], numbered=True)
        self.assertIn("11\tNEW timeout = 45", shown[1])
        self.assertLess(len(shown[1]), 300)

    def test_exact_repeat_and_passthrough(self):
        text = "\n".join("value_%d = %d" % (i, i * 7) for i in range(80))
        shown = self.check([text, text, "short", "ERROR: " + text])
        self.assertTrue(shown[1].startswith("[reuse] identical to output #1"))
        self.assertEqual(shown[2:], ["short", "ERROR: " + text])

    def test_unrelated_output_unchanged(self):
        a = "\n".join("alpha %d beta %d" % (i, i) for i in range(60))
        b = "\n".join("gamma %d delta" % (i * 13) for i in range(60))
        self.assertEqual(self.check([a, b])[1], b)


class TestCorpus(unittest.TestCase):
    """Every file of the first scenarios of each corpus dataset, read through the real
    wrapped read_file: what the model sees must decode to the file exactly."""

    def test_corpus_files_round_trip(self):
        for d in CORPUS:
            diffs = chars_in = chars_out = 0
            for scen in sorted(glob.glob(str(DATASETS / d / "env" / "scenarios" / "*")))[:3]:
                C.reset(); SEEN.clear()
                tools = {t.name: t for t in C.wrap_tools(sp_tools.core_tools(scen))}
                raw = {t.name: t for t in sp_tools.core_tools(scen)}
                history = {}
                files = sorted(os.path.relpath(f, scen) for f in glob.glob(scen + "/**/*", recursive=True)
                               if os.path.isfile(f))
                for rel in files:
                    full = raw["read_file"].run(path=rel)
                    shown = tools["read_file"].run(path=rel)
                    self.assertEqual(decode(shown, history), full, "%s %s" % (d, rel))
                    if is_reference(full, shown):
                        history[len(history) + 1] = full
                    diffs += shown.startswith("[reuse]")
                    chars_in, chars_out = chars_in + len(full), chars_out + len(shown)
            print("  %-9s files diffed %3d, chars %6d -> %6d (%.0f%% saved)"
                  % (d, diffs, chars_in, chars_out, 100 * (1 - chars_out / chars_in)))
            if d in ("hosts", "configs", "revisions"):
                self.assertGreater(diffs, 0, d)


if __name__ == "__main__":
    unittest.main()
