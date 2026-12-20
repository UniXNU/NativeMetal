#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Re-legalize A7XX-scheduled ir3 machine code for A8XX (gen8) ALU delay slots.

Mesa ir3 (src/freedreno/ir3/ir3_compiler.c) lowers the ALU delay slots only on gen7
(alu_to_alu=2, non_alu=5, cat3_src2_read=1); gen8 keeps the defaults (3, 6, 2).  Code
scheduled for an A740 therefore reads stale ALU results on an A830 wherever a dependency
is exactly as tight as gen7 allows.

This replays ir3_legalize's ready-cycle model (ir3_legalize.c: count_instruction,
delay_update, ir3_required_delay) over an `ir3-disasm` listing, with the CFG taken from
the branch targets, and adds the missing cycles: first by raising a (nopN) / (rptN)nop
that already sits right before the consumer, otherwise by inserting a nop (branch offsets
and (jp) follow it; trailing nop padding absorbs the growth, but the program's instrlen can
grow, which `fix` reports and whoever programs SP_*_INSTR_SIZE must follow).  It is deliberately more
conservative than Mesa where the listing does not carry enough information (non-ALU
sources are treated as vec4 reads, writes needing (ss)/(sy) never clear ALU hazards).

A <listing> is `ir3-disasm -c 44050001 <shader.bin>` output from the pinned Mesa build.

usage: ir3_gen8_delays.py check <listing>                  # exit 1 on a gen8 hazard
       ir3_gen8_delays.py fix <in.bin> <listing> <out.bin>
       ir3_gen8_delays.py same <listing-a> <listing-b>     # equal modulo nops/(jp)/(nopN)

Regenerating rust/harness-host/assets/a830/<name>.ir3.bin from an A7xx build:
  ir3-disasm -c 44050001 a7xx.bin > a7xx.lst
  tools/ir3_gen8_delays.py fix a7xx.bin a7xx.lst a830.bin
  ir3-disasm -c 44050001 a830.bin > a830.lst
  tools/ir3_gen8_delays.py check a830.lst && tools/ir3_gen8_delays.py same a7xx.lst a830.lst
`IR3_GEN=7 tools/ir3_gen8_delays.py check a7xx.lst` replays the gen7 rules as a self-check: an
A740 build passes it except where this model is more conservative than Mesa.
"""
import re
import sys

ALU, NON_ALU, MAD_SRC2 = 3, 6, 2  # gen8 ir3 delay_slots
if __import__("os").environ.get("IR3_GEN") == "7":  # self-check against the gen7 schedule
    ALU, NON_ALU, MAD_SRC2 = 2, 5, 1
MAX_NOP_FLAG, MAX_NOP_RPT = 3, 5

LINE = re.compile(r"^\s*(\d+)\[([0-9a-f]{8})_([0-9a-f]{8})\]\s*(.*)$")
FLAG = re.compile(r"^\((sy|ss|jp|eq|ul|sat|ei|rpt\d|nop\d)\)\s*")
GPR = re.compile(r"(?<![A-Za-z0-9_])(h?)r(\d+)\.([xyzw])")
REL = re.compile(r"(?<![A-Za-z0-9_])h?r<")
PRED = re.compile(r"(?<![A-Za-z0-9_])p0\.([xyzw])")
ADDR = re.compile(r"(?<![A-Za-z0-9_])a([01])\.x")
TARGET = re.compile(r"#l(\d+)")
COMP = "xyzw"
NOT_COUNTED_FLOW = {"jump", "br", "braa", "brao"}
TERMINATORS = {"end", "ret", "jump"}
MAD = {"mad.u16", "mad.s16", "mad.u24", "mad.s24", "mad.f16", "mad.f32", "madsh.u16", "madsh.m16"}
INT_TYPES = {"u8": 1, "s8": 1, "u16": 2, "s16": 2, "u32": 4, "s32": 4}


def split_operands(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def gpr_keys(text, nelem=1):
    """Tracked register slots named in an operand: ('f', n) full, ('h', n) half (mergedregs
    half-units), ('p', c) predicate, ('a', i) address.  Shared/special GPRs (r48+) are skipped
    like ir3_legalize skips IR3_REG_SHARED."""
    keys = []
    for h, num, c in GPR.findall(text):
        base = int(num) * 4 + COMP.index(c)
        if int(num) >= 48:
            continue
        for e in range(nelem):
            keys.append(("h" if h else "f", base + e))
    keys += [("p", COMP.index(c)) for c in PRED.findall(text)]
    keys += [("a", int(i)) for i in ADDR.findall(text)]
    return keys


class Ins:
    def __init__(self, idx, hi, lo, text):
        self.idx, self.hi, self.lo, self.text = idx, hi, lo, text
        self.cat = hi >> 29
        rest, flags = text, []
        while True:
            m = FLAG.match(rest)
            if not m:
                break
            flags.append(m.group(1))
            rest = rest[m.end():]
        self.flags = flags
        parts = rest.split(None, 1)
        self.opc = parts[0] if parts else "nop"
        self.ops = split_operands(parts[1]) if len(parts) > 1 else []
        self.repeat = next((int(f[3:]) for f in flags if f.startswith("rpt")), 0)
        self.nop = next((int(f[3:]) for f in flags if f.startswith("nop")), 0)
        self.jp = "jp" in flags
        t = TARGET.search(parts[1]) if len(parts) > 1 and self.cat == 0 else None
        self.target = int(t.group(1)) if t else None
        if self.target is not None:
            rel = lo - (1 << 32) if lo & 0x80000000 else lo
            assert idx + rel == self.target, (idx, text, rel)
        self.zero = hi == 0 and lo == 0
        self.alu = self.cat in (1, 2, 3)
        self.relative = any(REL.search(o) for o in self.ops)
        self._operands()

    def _operands(self):
        self.dsts, self.srcs = [], []  # srcs: (key, read_offset)
        if self.alu:
            if self.opc in ("swz", "gat", "sct", "movs"):
                raise SystemExit(f"{self.idx}: multi-register mov '{self.opc}' not modelled")
            d = self.ops[0] if self.ops else ""
            self.shared_dst = bool(re.search(r"(?<![A-Za-z0-9_])h?r(4[89]|5[0-5])\.", d))
            for k in gpr_keys(d)[:1]:
                if k[0] in "fh":  # (rptN) writes dst, dst+1, ... one per cycle
                    self.dsts += [((k[0], k[1] + e), e) for e in range(self.repeat + 1)]
                else:
                    self.dsts.append((k, 0))
            for n, o in enumerate(self.ops[1:]):
                srd = MAD_SRC2 if (self.opc in MAD and n == 2) else 0
                vec = 2 if (self.opc in ("bary.f", "flat.b") and GPR.search(o)) else 1
                rpt_r = "(r)" in o and self.repeat
                for k in gpr_keys(o, vec):
                    if rpt_r and k[0] in "fh":
                        self.srcs += [((k[0], k[1] + e), srd + e) for e in range(self.repeat + 1)]
                    else:
                        self.srcs.append((k, srd))
            self.counted = not self.shared_dst
        else:
            self.shared_dst = False
            ops = self.ops
            if self.cat in (4, 5) or (self.cat == 6 and self.opc.startswith(("ld", "resinfo"))):
                ops = ops[1:]  # first operand is only a destination (atomics also read it)
            for o in ops:
                self.srcs += [(k, 0) for k in gpr_keys(o, 4 if self.cat in (5, 6) else 1)]
            self.counted = self.cat == 0 and self.opc not in NOT_COUNTED_FLOW
        self.cycles = (1 + self.repeat + self.nop) if self.counted else 0

    def succs(self, n):
        if self.opc in ("end", "ret"):
            return []
        if self.opc == "jump":
            return [self.target]
        s = [self.idx + 1] if self.idx + 1 < n else []
        if self.target is not None and self.target not in s:
            s.append(self.target)
        return s


def parse_listing(path):
    by_idx = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(line.rstrip("\n"))
        if not m or re.match(r"^l\d+:$", m.group(4).strip()):
            continue
        by_idx[int(m.group(1))] = Ins(int(m.group(1)), int(m.group(2), 16), int(m.group(3), 16),
                                      m.group(4).strip())
    n = max(by_idx) + 1
    assert sorted(by_idx) == list(range(n)), "listing has gaps"
    return [by_idx[i] for i in range(n)]


def write_ready(state, key, t):
    """ALU write of `key` ready-for-consumer times (alu consumer, non-alu consumer)."""
    def bump(k, a, b):
        ra, rb = state.get(k, (0, 0))
        state[k] = (max(ra, a), max(rb, b))
    kind, n = key
    if kind == "f":
        bump(("f", n), t + ALU, t + NON_ALU)
        bump(("h", 2 * n), t + NON_ALU, t + NON_ALU)
        bump(("h", 2 * n + 1), t + NON_ALU, t + NON_ALU)
    elif kind == "h":
        bump(("h", n), t + ALU, t + NON_ALU)
        bump(("f", n // 2), t + NON_ALU, t + NON_ALU)
    else:  # predicate / address register
        bump(key, t + NON_ALU, t + NON_ALU)


def required(ins, state):
    if ins.opc in ("end", "chmask"):
        return 0
    col = 0 if ins.alu else 1
    need = 0
    if ins.relative:  # unknown array member: wait for everything
        need = max([v[col] for v in state.values()] + [0])
    for key, off in ins.srcs:
        if key in state:
            need = max(need, state[key][col] - off)
    return need


def transfer(ins, state):
    need = required(ins, state)
    out = dict(state)
    if ins.alu and ins.counted:
        for key, e in ins.dsts:
            write_ready(out, key, need + 1 + e)
    adv = need + ins.cycles
    return need, {k: (a - adv, b - adv) for k, (a, b) in out.items() if a - adv > 0 or b - adv > 0}


def analyse(prog):
    n = len(prog)
    state_in = {0: {}}
    work = [0]
    while work:
        i = work.pop()
        _, out = transfer(prog[i], state_in[i])
        for s in prog[i].succs(n):
            cur = state_in.get(s)
            merged = dict(cur) if cur is not None else {}
            for k, (a, b) in out.items():
                ca, cb = merged.get(k, (0, 0))
                merged[k] = (max(a, ca), max(b, cb))
            if cur is None or merged != cur:
                state_in[s] = merged
                work.append(s)
    return {i: transfer(prog[i], st)[0] for i, st in state_in.items()}


def quirks(prog, reach):
    bad = []
    for i in reach:
        ins = prog[i]
        if ins.opc == "dp2acc" or ins.opc.startswith("dp2acc"):
            bad.append(f"{i}: dp2acc does not exist on a8xx")
        m = re.match(r"cov\.([us]\d+)([us]\d+)$", ins.opc)
        if m and ins.shared_dst and INT_TYPES[m.group(2)] < INT_TYPES[m.group(1)]:
            src = ins.ops[1] if len(ins.ops) > 1 else ""
            if GPR.search(src) and not re.search(r"r(4[89]|5[0-5])\.", src):
                bad.append(f"{i}: gen8 GPR->uGPR integer narrowing cov saturates: {ins.text}")
    return bad


def set_nop_flag(ins, v):
    ins.hi &= ~(1 << 11)
    ins.hi |= (v & 1) << 11
    if ins.cat == 2:
        ins.hi = (ins.hi & ~(1 << 19)) | (((v >> 1) & 1) << 19)
    else:
        ins.lo = (ins.lo & ~(1 << 15)) | (((v >> 1) & 1) << 15)
    ins.nop = v
    ins.cycles = 1 + ins.repeat + ins.nop


def fix(prog):
    """Apply one round of fixes; returns the number of violations addressed."""
    need = analyse(prog)
    viol = sorted((i, d) for i, d in need.items() if d > 0)
    inserts = []
    for i, d in viol:
        j = prog[i - 1] if i > 0 else None
        falls = j is not None and j.opc not in TERMINATORS and (i - 1) in need
        if falls and j.counted and j.cat in (2, 3) and j.repeat == 0 and j.nop + d <= MAX_NOP_FLAG:
            set_nop_flag(j, j.nop + d)
        elif falls and j.opc == "nop" and j.cat == 0 and j.repeat + d <= MAX_NOP_RPT:
            j.repeat += d
            j.cycles = 1 + j.repeat
            j.hi = (j.hi & ~(7 << 8)) | (j.repeat << 8)
        else:
            inserts.append((i, d))
    for i, d in reversed(inserts):
        jp = prog[i].jp
        if jp:
            prog[i].hi &= ~(1 << 27)
            prog[i].jp = False
        nop = Ins(i, ((d - 1) << 8) | ((1 << 27) if jp else 0), 0, "nop")
        nop.repeat, nop.jp, nop.cycles = d - 1, jp, d
        nop.inserted = True
        # remap: old index k -> k + (#inserts at positions <= k); targets -> first nop before them
        for ins in prog:
            if ins.target is not None and ins.target > i:
                ins.target += 1
        for ins in prog[i:]:
            ins.idx += 1
        prog.insert(i, nop)
        nop.idx = i
        # drop one word of trailing zero padding to keep the size
        if len(prog) > 1 and prog[-1].zero and prog[-2].zero:
            prog.pop()
    for ins in prog:
        if ins.target is not None:
            ins.lo = (ins.target - ins.idx) & 0xFFFFFFFF
    return len(viol)


def instrlen(data):
    """16-instruction units up to the last non-zero word (ir3 pads with all-zero nops)."""
    used = max((i + 1 for i in range(len(data) // 8) if any(data[8 * i:8 * i + 8])), default=0)
    return -(-used // 16)


def strip_for_compare(prog):
    seq, remap = [], {}
    for ins in prog:
        if ins.opc == "nop" and ins.cat == 0:
            continue
        remap[ins.idx] = len(seq)
        seq.append(ins)
    out = []
    for ins in seq:
        tgt = ins.target
        while tgt is not None and tgt not in remap:
            tgt += 1  # a branch onto a nop lands on the next real instruction
        ops = [TARGET.sub(lambda m: "#T", o) for o in ins.ops]
        out.append((ins.opc, tuple(ops), [f for f in ins.flags if not (f.startswith("nop") or f == "jp")],
                    remap.get(tgt)))
    return out


def main():
    mode = sys.argv[1]
    if mode == "check":
        prog = parse_listing(sys.argv[2])
        need = analyse(prog)
        viol = [(i, d) for i, d in sorted(need.items()) if d > 0]
        q = quirks(prog, need)
        for i, d in viol:
            print(f"  need {d} cycle(s) before {i}: {prog[i].text}")
        for b in q:
            print("  QUIRK", b)
        print(f"{sys.argv[2]}: {len(prog)} instrs, {len(need)} reachable, "
              f"{len(viol)} delay violation(s), {len(q)} quirk(s)")
        sys.exit(1 if viol or q else 0)
    if mode == "fix":
        data = open(sys.argv[2], "rb").read()
        prog = parse_listing(sys.argv[3])
        assert len(data) == 8 * len(prog), "listing does not match binary"
        for i, ins in enumerate(prog):
            lo, hi = int.from_bytes(data[8 * i:8 * i + 4], "little"), int.from_bytes(data[8 * i + 4:8 * i + 8], "little")
            assert (hi, lo) == (ins.hi, ins.lo), f"word {i} differs from listing"
        rounds, total, inserted = 0, 0, 0
        while True:
            v = fix(prog)
            inserted = len([p for p in prog if getattr(p, "inserted", False)])
            if not v:
                break
            rounds += 1
            total += v
            assert rounds < 64, "did not converge"
        out = b"".join(ins.lo.to_bytes(4, "little") + ins.hi.to_bytes(4, "little") for ins in prog)
        open(sys.argv[4], "wb").write(out)
        print(f"{sys.argv[2]}: fixed {total} violation(s) in {rounds} round(s), inserted {inserted} nop(s), "
              f"{len(data)} -> {len(out)} bytes, instrlen {instrlen(data)} -> {instrlen(out)}")
        return
    if mode == "same":
        a, b = strip_for_compare(parse_listing(sys.argv[2])), strip_for_compare(parse_listing(sys.argv[3]))
        if a != b:
            for k, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    print("first difference at real instruction", k, x, y)
                    break
            print("DIFFERENT", len(a), len(b))
            sys.exit(1)
        print(f"same program modulo delays: {len(a)} real instructions")
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
