"""Content-level reuse: send a near-duplicate tool output as "earlier output + exact diff".

Inside one agent trajectory, every full tool output is MinHash-indexed. When a new output
is a near-duplicate of one the model has already seen, it is replaced by:

    [reuse] = result #2 (read_file path=config/dev.yaml) except these lines (75 lines total; numbers are this output's):
    @@ 14
    - replicas: 2
    + replicas: 6

Safety rules (any failure -> the original output is returned unchanged):
  * The diff is computed on the exact text, so every changed number, identifier and config
    value is in it; masking digits only helps *find* the reference.
  * The patch is applied back to the reference and must reproduce the output byte for byte.
  * The reference must still be in the model's context (it may have been compacted away),
    and it must itself be a full output, never another [reuse] result, so nothing chains.
  * The compressed form must save at least ``min_savings`` of the characters.
"""

import dataclasses
import difflib
import hashlib
import re
import time

from minhash import LSHIndex

_NUMBERED = re.compile(r"^(\d+)\t(.*)$")


def split_numbered(text):
    """read_file output is 'N<TAB>line'; diff the lines, not the shifting numbers."""
    lines = text.split("\n")
    parsed = [_NUMBERED.match(line) for line in lines]
    if lines and all(parsed) and [int(m.group(1)) for m in parsed] == list(range(1, len(lines) + 1)):
        return [m.group(2) for m in parsed], True
    return lines, False


def render_diff(ref_lines, new_lines):
    """Compact exact diff; returns (text, opcodes) with 1-based line numbers of the new output."""
    ops = [op for op in difflib.SequenceMatcher(None, ref_lines, new_lines, autojunk=False).get_opcodes()
           if op[0] != "equal"]
    out = []
    for tag, i1, i2, j1, j2 in ops:
        where = ("%d" % (j1 + 1)) if j2 - j1 <= 1 else ("%d-%d" % (j1 + 1, j2))
        if tag == "delete":
            out.append("@@ after line %d: removed %d line(s)" % (j1, i2 - i1))
        else:
            out.append("@@ %s" % where)
        out += ["- " + line for line in ref_lines[i1:i2]]
        out += ["+ " + line for line in new_lines[j1:j2]]
    return "\n".join(out), ops


def apply_diff(ref_lines, diff):
    """Rebuild the output from the reference and the *rendered* diff text (losslessness check)."""
    out, i = [], 0
    hunks = []
    for line in diff.split("\n") if diff else []:
        if line.startswith("@@ "):
            m = re.match(r"@@ after line (\d+):", line) or re.match(r"@@ (\d+)", line)
            start = int(m.group(1)) if line.startswith("@@ after") else int(m.group(1)) - 1
            hunks.append([start, [], []])
        elif line.startswith("- "):
            hunks[-1][1].append(line[2:])
        elif line.startswith("+ "):
            hunks[-1][2].append(line[2:])
        else:
            return None
    for start, removed, added in hunks:
        while len(out) < start:
            if i >= len(ref_lines):
                return None
            out.append(ref_lines[i])
            i += 1
        if ref_lines[i:i + len(removed)] != removed:
            return None
        i += len(removed)
        out += added
    return out + ref_lines[i:]


class ContentReuser:
    def __init__(self, threshold=0.5, min_savings=0.3, min_chars=300, bands=32):
        self.threshold = threshold
        self.min_savings = min_savings
        self.min_chars = min_chars
        self.index = LSHIndex(bands=bands)
        self.full = {}          # result number -> (label, raw output, text actually sent)
        self.exact = {}         # sha1 of text -> result number
        self.count = 0
        self.messages = None    # optional live transcript, to confirm a reference is in context
        self.stats = {"outputs": 0, "reused": 0, "exact_repeats": 0, "chars_original": 0,
                      "chars_sent": 0, "overhead_s": 0.0}

    def bind(self, messages):
        self.messages = messages

    def _in_context(self, text):
        if self.messages is None:
            return True
        return any(m.get("role") == "tool" and m.get("text") == text for m in self.messages)

    def process(self, label, output):
        start = time.perf_counter()
        output = str(output)
        try:
            result = self._process(label, output)
        except Exception:   # reuse is an optimisation: on any fault, the model gets the original
            result = output
        self.stats["outputs"] += 1
        self.stats["chars_original"] += len(output)
        self.stats["chars_sent"] += len(result)
        self.stats["overhead_s"] += time.perf_counter() - start
        return result

    def _process(self, label, output):
        self.count += 1
        number = self.count
        if len(output) < self.min_chars or output.startswith("ERROR"):
            return output
        digest = hashlib.sha1(output.encode("utf-8")).hexdigest()
        if digest in self.exact and self._in_context(self.full[self.exact[digest]][2]):
            ref = self.exact[digest]
            self.stats["exact_repeats"] += 1
            self.stats["reused"] += 1
            return "[reuse] Identical to earlier result #%d (%s); not repeated." % (ref, self.full[ref][0])
        sig = self.index.signature(output)
        compressed = None
        for ref, sim in self.index.query(sig=sig, min_similarity=self.threshold):
            ref_label, ref_text, ref_sent = self.full[ref]
            if self._in_context(ref_sent):
                compressed = self._compress(ref, ref_label, ref_text, output)
                break   # most similar reference still in context; one attempt only
        if compressed is not None:
            self.stats["reused"] += 1
            return compressed
        # Sent in full, tagged with its number: it becomes a possible reference later on.
        sent = "[result #%d]\n%s" % (number, output)
        self.full[number] = (label, output, sent)
        self.exact[digest] = number
        self.index.add(number, sig=sig)
        return sent

    def _compress(self, ref, ref_label, ref_text, output):
        ref_lines, ref_numbered = split_numbered(ref_text)
        new_lines, new_numbered = split_numbered(output)
        if ref_numbered != new_numbered:
            return None
        diff, ops = render_diff(ref_lines, new_lines)
        if apply_diff(ref_lines, diff) != new_lines:
            return None     # the text the model would read must rebuild the output exactly
        header = ("[reuse] = result #%d (%s) except these lines (%d lines total; numbers are this output's):"
                  % (ref, ref_label, len(new_lines)))
        text = header + "\n" + (diff or "(no line differs)")
        if len(text) > (1 - self.min_savings) * len(output):
            return None     # not worth it: send the original
        return text

    def wrap(self, tools, names=("read_file", "bash", "grep")):
        """Return copies of the named Spartacus tools whose outputs pass through ``process``."""
        wrapped = []
        for tool in tools:
            if tool.name not in names:
                continue

            def run(_tool=tool, **kwargs):
                label = "%s %s" % (_tool.name, " ".join("%s=%s" % kv for kv in sorted(kwargs.items())))
                return self.process(label[:120], _tool.run(**kwargs))

            wrapped.append(dataclasses.replace(tool, run=run))
        return wrapped
