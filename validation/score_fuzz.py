"""Score the fuzz programs: python3 -I validation/score_fuzz.py REPLAY.tsv RACE.log REACH.log [--list]

RACE.log and REACH.log are Dartagnan's output over the same programs (PTX 7.5, cat_spec and program_spec, bound 4). Scored:
programs with a complete execution whose replay finished. Everything left out is counted.
"""
import csv, re, sys
from collections import Counter


def dartagnan(path):
    out, t = {}, None
    for l in open(path, errors='replace'):
        if l.startswith('Test:'): t = re.search(r'([^/]+)\.litmus', l)[1]; assert t not in out, t
        elif l.startswith('Result:') and t: out[t] = [l.split()[1], '']
        elif l.startswith('Reason:') and t in out: out[t][1] = l[7:].strip()
    return out


race, reach = dartagnan(sys.argv[2]), dartagnan(sys.argv[3])
n, lists, every, scheds = Counter(), {}, 0, 0
for r in csv.DictReader(open(sys.argv[1]), delimiter='\t'):
    t = r['test']; done, hit = int(r['schedules']), int(r['reporting'])
    if t not in race or t not in reach: n['no verdict'] += 1; continue
    if reach[t][0] != 'PASS': n['no complete execution'] += 1; continue
    if not done: n['no schedule finished'] += 1; continue
    res, why = race[t]
    # UNKNOWN is a pass up to the unrolling bound (the programs' spins); anything else unexpected is not scored
    v = 'racy' if res == 'FAIL' and 'CAT specification' in why else 'clean' if res == 'PASS' or (res == 'UNKNOWN' and 'unrolled' in why) else None
    if not v: n[f'other: {res} {why}'] += 1; continue
    k = (v, 'reported' if hit else 'silent'); n[k] += 1; lists.setdefault(k, []).append(t)
    if v == 'clean': scheds += done
    elif hit == done: every += 1
for k, c in sorted(n.items(), key=str): print(k if isinstance(k, str) else ' '.join(k), c)
print(f"racy caught: {n[('racy','reported')]} of {n[('racy','reported')] + n[('racy','silent')]} ({every} in every schedule); "
      f"false alarms: {n[('clean','reported')]} of {n[('clean','reported')] + n[('clean','silent')]} race-free programs, {scheds} schedules")
if '--list' in sys.argv: print('missed:', *lists.get(('racy', 'silent'), [])); print('false alarms:', *lists.get(('clean', 'reported'), []))
