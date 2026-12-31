"""Random PTX litmus programs for comparing syncsan's detector with Dartagnan.

  python3 -I validation/fuzz_litmus.py random SEED COUNT OUTDIR     COUNT distinct programs, each thread a random sequence
  python3 -I validation/fuzz_litmus.py handoff SEED COUNT OUTDIR    correct hand-off protocols with 0 to 2 random edits
  python3 -I validation/fuzz_litmus.py counter SEED COUNT OUTDIR    correct arrival counters with 0 to 2 random edits
  python3 -I validation/fuzz_litmus.py lock|slot SEED COUNT OUTDIR  spinlocks; claim, fill and publish a slot, others wait
  python3 -I validation/fuzz_litmus.py reset|ring SEED COUNT OUTDIR a grid barrier whose ticket count is set back; a bounded queue
  python3 -I validation/fuzz_litmus.py leader SEED COUNT OUTDIR     correct multi-block barriers with 0 to 2 random edits

random: two to four threads in one to three blocks share two data words (x, y: plain accesses) and two sync words (f, g: strong
accesses and atomics). Each thread is a random sequence of fragments: plain accesses, fences (sc or acq_rel, .gpu or
.cta), strong stores, loads and atomics with random order and scope, a block barrier (every thread of the block gets it),
a spin until a sync word is nonzero, or a guard that skips the rest of the thread unless it is. Spins wait only on words some
other thread sets before waiting itself, so programs terminate. `ld.relaxed.cta` is left out: it compiles to the same
instruction as `ld.acquire.cta`, a known limit.

handoff: data passes along a chain of two to four threads, each reading and rewriting it. Each link is a release/acquire
pair, a pair of fences around relaxed accesses, atomics, or (in one block) .cta versions of those or a barrier. Then 0, 1
or 2 edits: weaken an order, narrow a scope, drop a fence, swap neighbours, or add a plain access.

leader: two or three blocks of one or two warps. Each round, warps write their words, the block's barrier, one warp publishes
for the block (release, fence and relaxed store, or a shared counter) and waits for the other blocks, the barrier again,
then warps read each other's words. The same edits, or one barrier phase dropped.

counter: one to three blocks of one to three warps each add to a sum or write a word of their own, then arrive at a shared
counter (an acq_rel atomic, or fences around a relaxed one); the last to arrive, or everyone after waiting, reads. Nothing here knows how syncsan works, and no program is dropped for its verdict.
"""
import random, re, sys
from pathlib import Path


def program(rng, name):
    n = rng.choice([2, 2, 3, 3, 4]); nb = rng.choice([1, 2, 2, 3])
    cta = sorted([0] + [rng.randrange(nb) for _ in range(n - 1)])
    cta = [sorted(set(cta)).index(c) for c in cta]
    phases = rng.choice([1, 1, 2, 2, 3]); reg = [0] * n; label = [0] * n; code = [[] for _ in range(n)]
    set_by = {}      # sync word -> threads that set it with no wait before
    waited = [False] * n; guarded = [False] * n; barriers = {c: 0 for c in cta}

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'

    def scope(): return rng.choice(['gpu', 'gpu', 'gpu', 'cta'])

    def frag(t):
        o, kind = code[t], rng.choices(['w', 'r', 'fence', 'pub', 'atom', 'wait', 'guard', 'peek'], [22, 24, 14, 16, 8, 12, 8, 4])[0]
        v, s = rng.choice('xxy'), rng.choice('ffg')
        if kind == 'w': o.append(f'st.weak {v}, {rng.randint(1, 3)}')
        elif kind == 'r': o.append(f'ld.weak {r(t)}, {v}')
        elif kind == 'fence': o.append(f'fence.{rng.choice(["sc", "acq_rel"])}.{scope()}')
        elif kind in ('pub', 'atom'):
            if kind == 'pub': o.append(f'st.{rng.choice(["release", "release", "relaxed"])}.{scope()} {s}, 1')
            else: o.append(f'atom.{rng.choice(["relaxed", "release", "acquire", "acq_rel"])}.{scope()}.add {r(t)}, {s}, 1')
            if not waited[t]: set_by.setdefault(s, set()).add(t)
        elif kind in ('wait', 'guard', 'peek'):
            order = rng.choice(['acquire.gpu', 'acquire.gpu', 'acquire.cta', 'relaxed.gpu']); q = r(t)
            if kind == 'wait':
                if not (set_by.get(s, set()) - {t}): return
                k = f'LC{t}{label[t]}'; label[t] += 1; waited[t] = True
                o += [k + ':', f'ld.{order} {q}, {s}', f'beq {q}, 0, {k}']
            elif kind == 'guard': o += [f'ld.{order} {q}, {s}', f'beq {q}, 0, LC{t}9']; guarded[t] = True
            else: o.append(f'ld.{order} {q}, {s}')

    for ph in range(phases):
        order = list(range(n)); rng.shuffle(order)
        for t in order:
            if guarded[t]: continue
            for _ in range(rng.randint(1, 3)):
                frag(t)
                if guarded[t]: frag(t); break
        for c in set(cta):   # a barrier only where every thread of the block still runs unguarded
            ts = [t for t in range(n) if cta[t] == c]
            if len(ts) > 1 and rng.random() < .45 and not any(guarded[t] for t in ts):
                for t in ts: code[t].append(f'bar.cta.sync {barriers[c]}')
                if any(waited[t] for t in ts):
                    for t in ts: waited[t] = True
                barriers[c] += 1
    for t in range(n):
        if guarded[t]: code[t].append(f'LC{t}9:')
    return render(name, cta, code, reg)


def render(name, cta, code, reg):
    n = len(code)
    if any(not [i for i in c if not i.startswith('bar')] for c in code): return None
    shared = {'d'} if any(' d' in i for c in code for i in c) else {v for v in 'xy' if len({t for t in range(n) for i in code[t] if i.endswith(f', {v}') or f' {v},' in i}) > 1
              and any(f'st.weak {v}' in i for c in code for i in c)}
    if not shared: return None
    words = sorted({w for c in code for i in c for w in re.findall(r'\b[xyfgh]\d*\b|\bd\d\b', i)} | set('xy'))
    init = ''.join(f'{v}=0;\n' for v in words) + ''.join(f'P{t}:r{k}=0;\n' for t in range(n) for k in range(reg[t]))
    w = [max(len(i) for i in c + [f'P{t}@cta {cta[t]},gpu 0']) for t, c in enumerate(code)]
    rows = [[f'P{t}@cta {cta[t]},gpu 0' for t in range(n)]] + [[c[i] if i < len(c) else '' for c in code] for i in range(max(map(len, code)))]
    return f'PTX {name}\n"random program"\n{{\n{init}}}\n' + ''.join(' ' + ' | '.join(x.ljust(w[t]) for t, x in enumerate(row)) + ' ;\n' for row in rows) + 'exists (0 == 0)\n'


def handoff(rng, name, blocks=None):
    n = rng.choice([2, 2, 3, 3, 4]); cta = [0]
    for _ in range(n - 1): cta.append(cta[-1] if rng.random() < .4 else cta[-1] + 1)
    if blocks: cta = list(blocks); n = len(cta)
    code, reg, bar = [[] for _ in range(n)], [0] * n, 0

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'

    def touch(t, first):
        for v in ('x', 'y') if rng.random() < .35 else ('x',):
            if first or rng.random() < .5: code[t].append(f'st.weak {v}, {t + 1}')
            else:
                code[t].append(f'ld.weak {r(t)}, {v}')
                if rng.random() < .5: code[t].append(f'st.weak {v}, {t + 1}')
    touch(0, True)
    for k in range(n - 1):
        a, b, w = k, k + 1, 'fgh'[k]; same = cta[a] == cta[b]
        style = rng.choice(['op', 'fence', 'mixed1', 'mixed2', 'atom'] + (['bar'] * 3 if same else []))
        s = 'cta' if same and rng.random() < .4 else 'gpu'; f = rng.choice(['sc', 'acq_rel']); q = r(b); lab = f'LC{b}0'
        if style == 'bar':
            for t in range(n):
                if cta[t] == cta[a]: code[t].append(f'bar.cta.sync {bar}')
            bar += 1
        else:
            if style in ('op', 'mixed1'): code[a].append(f'st.release.{s} {w}, 1')
            elif style == 'atom': code[a].append(f'atom.release.{s}.add {r(a)}, {w}, 1')
            else: code[a] += [f'fence.{f}.{s}', f'st.relaxed.{s} {w}, 1']
            if style in ('op', 'mixed2', 'atom'): code[b] += [lab + ':', f'ld.acquire.{s} {q}, {w}', f'beq {q}, 0, {lab}']
            else: code[b] += [lab + ':', f'ld.relaxed.gpu {q}, {w}', f'beq {q}, 0, {lab}', f'fence.{f}.{s}']
        touch(b, False)
    for _ in range(rng.choice([0, 0, 1, 1, 1, 2])):
        t = rng.randrange(n); c = code[t]; i = rng.randrange(len(c)); op = c[i]
        kind = rng.choice(['order', 'scope', 'fence', 'swap', 'add'])
        if kind == 'order': c[i] = op.replace('.release', '.relaxed') if op[:3] != 'ld.' else op.replace('.acquire.gpu', '.relaxed.gpu')
        elif kind == 'scope' and 'ld.relaxed' not in op: c[i] = op.replace('.gpu', '.cta')
        elif kind == 'fence' and op.startswith('fence'): del c[i]
        elif kind == 'swap' and i + 1 < len(c) and not any(o.startswith(('LC', 'beq', 'bar')) for o in c[i:i + 2]) and '.relaxed.gpu r' not in op and '.acquire' not in op:
            c[i], c[i + 1] = c[i + 1], c[i]
        elif kind == 'add':
            v = rng.choice('xy')
            if not (i and c[i - 1].startswith('LC')) and not op.startswith('beq'):   # not inside a spin
                c.insert(i, f'ld.weak {r(t)}, {v}' if rng.random() < .5 else f'st.weak {v}, 9')
    return render(name, cta, code, reg)


def relay(rng, name):
    """A handoff through 3 or 4 threads on at most 3 blocks in any order, so that it can come back to a block it left (Jan 1: that was
    reported when correct), and with a thread's fence sometimes hoisted above its acquire (which hid a race)."""
    n = rng.choice([3, 3, 4, 4]); cta = [0]
    while len(cta) < n: cta.append(rng.choice(sorted({0, 1, max(cta) + 1} & {0, 1, 2})))
    p = handoff(rng, name, cta)
    if not p or rng.random() > .3: return p
    head, body = p.split('}\n', 1); rows = [l.rstrip(' ;').split('|') for l in body.split('\n') if '|' in l]
    code = [[c.strip() for c in col if c.strip()] for col in zip(*[r + [''] * (n - len(r)) for r in rows])]
    t = rng.randrange(1, n); f = [k for k, o in enumerate(code[t]) if o.startswith('fence')]
    if f: code[t].insert(1, code[t].pop(f[-1]))            # the first row is the placement
    w = [max(map(len, c)) for c in code]; m = max(map(len, code))
    return head + '}\n' + ''.join(' ' + ' | '.join((c[k] if k < len(c) else '').ljust(w[j]) for j, c in enumerate(code)) + ' ;\n' for k in range(m)) + 'exists (0 == 0)\n'


def leader(rng, name):
    nb = rng.choice([2, 2, 3]); cta, code = [], []
    per = [rng.choice([1, 2, 2]) for _ in range(nb)]
    if sum(per) == nb: per[0] = 2
    per = per if sum(per) <= 5 else [2, 2, 1]
    for b, k in enumerate(per): cta += [b] * k; code += [[] for _ in range(k)]
    n = len(cta); reg = [0] * n; lead = [cta.index(b) for b in range(nb)]; bar = [0] * nb; lab = [0] * n
    style = rng.choice(['op', 'fence', 'count']); f = rng.choice(['sc', 'acq_rel'])

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'

    def barrier(b):
        if per[b] > 1:
            for t in range(n):
                if cta[t] == b: code[t].append(f'bar.cta.sync {bar[b]}')
            bar[b] += 1
    for rnd in range(rng.choice([1, 1, 2])):
        for t in range(n):
            if rng.random() < .75: code[t].append(f'st.weak d{t}, {rnd + 1}')
        for b in range(nb): barrier(b)
        # every leader (now and then another thread) publishes for its block, then waits for the others
        pub = [rng.choice([t for t in range(n) if cta[t] == b]) if rng.random() < .3 else lead[b] for b in range(nb)]
        for b in range(nb):
            c = code[pub[b]]
            if style == 'op': c.append(f'st.release.gpu f{rnd}{b}, 1')
            elif style == 'fence': c += [f'fence.{f}.gpu', f'st.relaxed.gpu f{rnd}{b}, 1']
            else: c.append(f'atom.release.gpu.add {r(pub[b])}, g{rnd}, 1')
        for b in range(nb):
            t = pub[b]; c = code[t]
            for o in ([x for x in range(nb) if x != b] if style != 'count' else [0]):
                q, k = r(t), f'LC{t}{lab[t]}'; lab[t] += 1
                w, op, end = (f'g{rnd}', 'bne', nb) if style == 'count' else (f'f{rnd}{o}', 'beq', 0)
                c += [k + ':', f'ld.{"relaxed" if style == "fence" else "acquire"}.gpu {q}, {w}', f'{op} {q}, {end}, {k}']
            if style == 'fence': c.append(f'fence.{f}.gpu')
        for b in range(nb): barrier(b)
        for t in range(n):
            for o in rng.sample(range(n), rng.choice([1, 1, 2])): code[t].append(f'ld.weak {r(t)}, d{o}')
        if rng.random() < .5:   # a round boundary: the next round's writes come after every read only if this is synchronized
            for b in range(nb): barrier(b)
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        t = rng.randrange(n); c = code[t]; i = rng.randrange(len(c)); op = c[i]; kind = rng.choice(['order', 'scope', 'drop', 'swap', 'add', 'bar'])
        spin = op.startswith(('LC', 'beq', 'bne')) or (i and c[i - 1].startswith('LC'))
        if kind == 'order': c[i] = op.replace('.release', '.relaxed').replace('ld.acquire.gpu', 'ld.relaxed.gpu')
        elif kind == 'scope' and 'ld.relaxed' not in op: c[i] = op.replace('.gpu', '.cta')
        elif kind == 'drop' and op.startswith('fence'): del c[i]
        elif kind == 'swap' and i + 1 < len(c) and not spin and not c[i + 1].startswith(('LC', 'beq', 'bne', 'bar')) and not op.startswith('bar'): c[i], c[i + 1] = c[i + 1], c[i]
        elif kind == 'add' and not spin: c.insert(i, f'ld.weak {r(t)}, d{rng.randrange(n)}' if rng.random() < .5 else f'st.weak d{rng.randrange(n)}, 9')
        elif kind == 'bar' and op.startswith('bar'):   # one barrier phase gone from the whole block
            for u in range(n):
                if cta[u] == cta[t] and op in code[u]: code[u].remove(op)
    return render(name, cta, code, reg)


def counter(rng, name):
    nb, w = rng.choice([(1, 2), (1, 3), (2, 2), (2, 2), (2, 1), (3, 1), (2, 1)]); n = nb * w
    cta = [t // w for t in range(n)]; C = rng.choice([1, 1, 2]); code = [[] for _ in range(n)]; reg = [0] * n
    rel = rng.choice(['op', 'fence']); f = rng.choice(['sc', 'acq_rel']); data = rng.choice(['sum', 'own']); wait = rng.random() < .35

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'
    for k in range(C):
        order = list(range(n))
        for t in order:
            c = code[t]
            c.append(f'atom.relaxed.gpu.add {r(t)}, d{k}, 1' if data == 'sum' else f'st.weak d{3 * k + t}, {k + 1}')
            q = r(t); reads = [f'd{k}'] if data == 'sum' else [f'd{3 * k + o}' for o in rng.sample(range(n), rng.choice([1, min(2, n)]))]
            if rel == 'fence': c += [f'fence.{f}.gpu', f'atom.relaxed.gpu.add {q}, g{k}, 1']
            else: c.append(f'atom.{"release" if wait else "acq_rel"}.gpu.add {q}, g{k}, 1')
            lab = f'LC{t}{k}'
            if wait:   # everyone waits for the count; otherwise only the last to arrive reads on
                c += [lab + ':', f'ld.{"relaxed" if rel == "fence" else "acquire"}.gpu {q}, g{k}', f'bne {q}, {n}, {lab}']
            else: c.append(f'bne {q}, {n - 1}, {lab}')
            if rel == 'fence': c.append(f'fence.{f}.gpu')
            c += [f'ld.weak {r(t)}, {v}' for v in reads]
            if not wait and data == 'sum' and rng.random() < .4: c.append(f'st.weak d{k}, 0')
            if not wait: c.append(lab + ':')
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
        t = rng.randrange(n); c = code[t]; i = rng.randrange(len(c)); op = c[i]; kind = rng.choice(['order', 'scope', 'drop', 'swap'])
        edge = ('LC', 'beq', 'bne')
        if kind == 'order': c[i] = op.replace('.acq_rel.gpu.add', rng.choice(['.relaxed.gpu.add', '.release.gpu.add', '.acquire.gpu.add'])).replace('.release', '.relaxed').replace('ld.acquire.gpu', 'ld.relaxed.gpu') if not op.startswith('fence') else op
        elif kind == 'scope' and 'ld.relaxed' not in op: c[i] = op.replace('.gpu', '.cta')
        elif kind == 'drop' and op.startswith('fence'): del c[i]
        elif kind == 'swap' and i + 1 < len(c) and not op.startswith(edge) and not c[i + 1].startswith(edge) and not (i and c[i - 1].startswith('LC')) and '.add' not in c[i + 1][:0]:
            if not (i + 2 < len(c) and c[i + 2].startswith('bne')): c[i], c[i + 1] = c[i + 1], c[i]
    return render(name, cta, code, reg)


def place(rng, lo=2, hi=4):
    n = rng.randint(lo, hi); nb = rng.randint(1, min(3, n)); c = sorted([0] + [rng.randrange(nb) for _ in range(n - 1)])
    return [sorted(set(c)).index(x) for x in c]


def weaken(rng, code, edits):
    for _ in range(edits):
        t = rng.randrange(len(code)); c = code[t]; i = rng.randrange(len(c)); op = c[i]; kind = rng.choice(['order', 'scope', 'drop', 'order'])
        if kind == 'order': c[i] = re.sub(r'\.(acq_rel|acquire|release)\.gpu', '.relaxed.gpu', op) if not op.startswith('fence') else op
        elif kind == 'scope' and 'ld.relaxed' not in op: c[i] = op.replace('.gpu', '.cta')
        elif kind == 'drop' and op.startswith('fence'): del c[i]


def lock(rng, name):
    cta = place(rng); n = len(cta); code = [[] for _ in range(n)]; reg = [0] * n; two = rng.random() < .3
    style = rng.choice(['op', 'fence']); f = rng.choice(['sc', 'acq_rel'])

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'
    for t in range(n):
        for k in range(rng.choice([1, 1, 2])):
            c = code[t]; l = rng.randrange(2) if two else 0; q, lab = r(t), f'LC{t}{k}'
            c.append(lab + ':')
            c += [f'atom.{"acquire" if style == "op" else "relaxed"}.gpu.cas {q}, g{l}, 0, 1', f'bne {q}, 0, {lab}']
            if style == 'fence': c.append(f'fence.{f}.gpu')
            for _ in range(rng.randint(1, 2)):
                v = f'd{l if rng.random() < .93 else 1 - l}'
                if rng.random() < .6: c.append(f'ld.weak {r(t)}, {v}')
                if rng.random() < .7: c.append(f'st.weak {v}, {t + 1}')
            if style == 'op': c.append(f'st.release.gpu g{l}, 0')
            else: c += [f'fence.{f}.gpu', f'{rng.choice(["st.relaxed.gpu g%d, 0" % l, "atom.relaxed.gpu.exch %s, g%d, 0" % (r(t), l)])}']
    weaken(rng, code, rng.choice([0, 0, 1, 1, 2]))
    return render(name, cta, code, reg)


def slot(rng, name):
    cta = place(rng); n = len(cta); code = [[] for _ in range(n)]; reg = [0] * n; S = rng.choice([1, 1, 2]); f = rng.choice(['sc', 'acq_rel'])
    pub = rng.choice(['fence', 'op']); get = rng.choice(['op', 'op', 'fence'])

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'
    for t in range(n):
        for k in range(S):   # claim the slot, or wait until whoever did has published it
            c = code[t]; a, b = r(t), r(t); A, B = f'LC{t}{2 * k}', f'LC{t}{2 * k + 1}'
            c += [f'atom.{rng.choice(["relaxed", "relaxed", "acquire"])}.gpu.cas {a}, g{k}, 0, 1', f'bne {a}, 0, {A}', f'st.weak d{k}, {k + 5}']
            c += [f'fence.{f}.gpu', f'atom.relaxed.gpu.exch {r(t)}, g{k}, 2'] if pub == 'fence' else [f'st.release.gpu g{k}, 2']
            c += [f'goto {B}', A + ':', f'ld.{"acquire" if get == "op" else "relaxed"}.gpu {b}, g{k}', f'bne {b}, 2, {A}']
            if get == 'fence': c.append(f'fence.{f}.gpu')
            c += [f'ld.weak {r(t)}, d{k}']
            c.append(B + ':')
            if rng.random() < .4: c.append(f'atom.relaxed.gpu.add {r(t)}, h{k}, 1')
    weaken(rng, code, rng.choice([0, 0, 1, 1, 2]))
    return render(name, cta, code, reg)


def reset(rng, name):
    """A grid barrier from a ticket counter that the last block to arrive sets back with a plain store, then a generation word."""
    nb = rng.choice([2, 2, 2, 3]); per = [1] * nb
    if nb == 2 and rng.random() < .6: per = [2, rng.choice([1, 2])]
    cta = [b for b in range(nb) for _ in range(per[b])]; n = len(cta); code = [[] for _ in range(n)]; reg = [0] * n; bar = [0] * nb
    style = rng.choice(['op', 'fence', 'fence']); f = rng.choice(['sc', 'acq_rel']); rounds = rng.choice([1, 1, 2]); own = rng.random() < .3

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'

    def barrier(b):
        if per[b] > 1:
            for t in range(n):
                if cta[t] == b: code[t].append(f'bar.cta.sync {bar[b]}')
            bar[b] += 1
    for k in range(rounds):
        for t in range(n):
            if rng.random() < .75: code[t].append(f'st.weak d{t}, {k + 1}')
        for b in range(nb): barrier(b)
        for b in range(nb):
            t = cta.index(b); c = code[t]; q, a = r(t), r(t); W, E = f'LC{t}{2 * k}', f'LC{t}{2 * k + 1}'
            if style == 'fence': c.append(f'fence.{f}.gpu')
            if own: c.append(f'ld.relaxed.gpu {r(t)}, g0')           # a peek at the count
            c += [f'atom.{"acq_rel" if style == "op" else "relaxed"}.gpu.add {a}, g0, 1', f'bne {a}, {nb - 1}, {W}', 'st.weak g0, 0']
            c += [f'st.release.gpu f0, {k + 1}'] if style == 'op' else [f'fence.{f}.gpu', rng.choice([f'st.relaxed.gpu f0, {k + 1}', f'atom.relaxed.gpu.add {r(t)}, f0, 1'])]
            c += [f'goto {E}', W + ':', f'ld.{"acquire" if style == "op" else "relaxed"}.gpu {q}, f0', f'bne {q}, {k + 1}, {W}']
            if style == 'fence': c.append(f'fence.{f}.gpu')
            c.append(E + ':')
        for b in range(nb): barrier(b)
        for t in range(n):
            for o in rng.sample(range(n), rng.choice([1, 1, 2])): code[t].append(f'ld.weak {r(t)}, d{o}')
        if k + 1 < rounds and rng.random() < .3:   # the readers have no barrier before the next round's writes otherwise
            for b in range(nb): barrier(b)
    weaken(rng, code, rng.choice([0, 0, 1, 1, 2]))
    return render(name, cta, code, reg)


def ring(rng, name):
    """A producer and a consumer pass items through one or two slots; the consumer gives the slots back."""
    S = rng.choice([1, 1, 2]); items = rng.choice([2, 2, 3]); same = rng.random() < .35; third = rng.random() < .35
    cta = ([0, 0] if same else [0, 1]) + ([rng.choice([0, 1]) if not same else 1] if third else [])
    code = [[] for _ in cta]; reg = [0] * len(cta); f = rng.choice(['sc', 'acq_rel']); style = rng.choice(['op', 'fence', 'mixed'])
    if cta != sorted(cta): third = False; cta = cta[:2]; code = code[:2]; reg = reg[:2]

    def r(t):
        reg[t] += 1; return f'r{reg[t] - 1}'

    def give(t, w, v):
        if style == 'op' or (style == 'mixed' and t == 0): code[t].append(f'st.release.gpu {w}, {v}')
        else: code[t] += [f'fence.{f}.gpu', f'st.relaxed.gpu {w}, {v}']

    def wait(t, w, v, lab):
        q = r(t); a = style == 'op' or (style == 'mixed' and t == 1)
        code[t] += [lab + ':', f'ld.{"acquire" if a else "relaxed"}.gpu {q}, {w}', f'blt {q}, {v}, {lab}'] + ([] if a else [f'fence.{f}.gpu'])
    for k in range(items):
        if k >= S: wait(0, 'g0', k - S + 1, f'LC0{k}')
        code[0].append(f'st.weak d{k % S}, {k + 1}'); give(0, 'f0', k + 1)
        wait(1, 'f0', k + 1, f'LC1{k}')
        code[1].append(f'ld.weak {r(1)}, d{k % S}')
        if rng.random() < .2: code[1].append(f'st.weak d{k % S}, 0')
        if k + S < items or rng.random() < .3: give(1, 'g0', k + 1)
    if third:                                          # a late reader of the last item
        wait(2, 'f0', items, 'LC20'); code[2].append(f'ld.weak {r(2)}, d{(items - 1) % S}')
    weaken(rng, code, rng.choice([0, 0, 1, 1, 2]))
    return render(name, cta, code, reg)


GEN = {'reset': (reset, 'fr'), 'ring': (ring, 'fg'), 'lock': (lock, 'fk'), 'slot': (slot, 'fs'), 'counter': (counter, 'fc'), 'leader': (leader, 'fl'), 'random': (program, 'fz'), 'handoff': (handoff, 'fh'), 'relay': (relay, 'fy')}
make, tag = GEN[sys.argv[1]]
seed, count, out = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
rng, seen, i = random.Random(seed), set(), 0
while i < count:
    name = f'{tag}{seed}_{i:05d}'; p = make(rng, name)
    body = p and p.split('\n', 2)[2]
    if not p or body in seen: continue
    seen.add(body); (out / f'{name}.litmus').write_text(p); i += 1
