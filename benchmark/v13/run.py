"""Labeled benchmark v0.14 (one-to-one matching): precision, recall, F1, coverage, false findings, tokens, time.

Usage:
  python benchmark/v13/run.py                       # rules only (no API calls)
  python benchmark/v13/run.py --llm                 # configured models from .env (spends quota)
  python benchmark/v13/run.py --output results.json
A finding matches a labeled defect when its type is compatible and all anchors occur in its quotes;
one finding can match only one label (maximum bipartite matching).
Findings that match no label count as false positives (labels may be incomplete: precision is a lower bound).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def one_to_one(labels, findings, fits):
    """Maximum bipartite matching: one finding can satisfy at most one label (Kuhn's augmenting paths)."""
    owner = {}

    def take(lab, seen):
        for f in findings:
            if f['id'] in seen or not fits(lab, f):
                continue
            seen.add(f['id'])
            if f['id'] not in owner or take(owner[f['id']], seen):
                owner[f['id']] = lab
                return True
        return False
    for lab in labels:
        take(lab, set())
    return {lab['id']: fid for fid, lab in owner.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', action='store_true', help='use configured models (spends API quota)')
    ap.add_argument('--output', default=None)
    a = ap.parse_args(argv)
    if not a.llm:
        os.environ['FORCE_OFFLINE'] = '1'
    from types import SimpleNamespace
    from tz_agent.competition import audit
    from tz_agent.evidence import normalize
    from tz_agent.llm import LLM
    here = Path(__file__).parent
    labels = json.loads((here / 'labels.json').read_text(encoding='utf8'))
    kinds = labels['kinds']
    rows, tot = [], {'tp': 0, 'fp': 0, 'fn': 0, 'labels': 0, 'detected': 0, 'false_rejected': 0, 'unresolved': 0,
                  'confirmed': 0, 'false_confirmed': 0, 'tokens': 0, 'seconds': 0.0}
    for case in labels['cases']:
        path = here / case['doc']
        if not path.exists():
            if case.get('optional'):
                continue
            raise FileNotFoundError(path)
        llm = LLM() if a.llm else LLM(routes=[])
        t = time.monotonic()
        try:
            d = audit(path, orch=SimpleNamespace(llm=llm))
        finally:
            llm.close()
        seconds = time.monotonic() - t
        pool = [f for f in d['findings'] if f['tier'] in ('confirmed', 'candidate', 'rejected')]
        active = [f for f in pool if f['tier'] != 'rejected']
        texts = {r['id']: r['text'] for r in d['requirements']}

        def body(f):
            quotes = [e['quote'] for e in f['evidence']] + [texts[r] for r in f['requirement_ids'] if r in texts]
            return normalize(' '.join(quotes))

        def fits(lab, f):
            return f['category'] in kinds[lab['kind']] and all(normalize(x) in body(f) for x in lab['anchors'])

        matched = one_to_one(case['defects'], active, fits)            # label id -> finding id, one finding per label
        detected = one_to_one(case['defects'], pool, fits)             # candidate detection incl. rejected findings
        tier = {f['id']: f['tier'] for f in pool}
        tp = len(matched)
        fn = [l['id'] for l in case['defects'] if l['id'] not in matched]
        used = set(matched.values())
        fp = [f['id'] + ' ' + f['title'] for f in active if f['id'] not in used]
        false_rejected = [l for l, fid in detected.items() if l not in matched and tier[fid] == 'rejected']
        unresolved = [l for l, fid in matched.items() if tier[fid] == 'candidate']
        conf = [f for f in active if f['tier'] == 'confirmed']
        false_confirmed = [f['id'] for f in conf if f['id'] not in used]
        cov = d['coverage']
        rows.append({'doc': case['doc'], 'labels': len(case['defects']), 'tp': tp, 'fn': fn, 'fp': fp,
                     'detected': len(detected), 'false_rejected': false_rejected, 'unresolved': unresolved,
                     'confirmed': len(conf), 'false_confirmed': false_confirmed,
                     'findings': len(active), 'coverage': f"{cov['individual_checked']}/{cov['individual_total']}",
                     'decision': d['decision']['code'], 'tokens': d['passport']['tokens'], 'calls': d['passport']['llm_attempts'],
                     'seconds': round(seconds, 2), 'mode': d['passport']['mode'], 'holdout': bool(case.get('holdout'))})
        tot['tp'] += tp
        tot['fn'] += len(fn)
        tot['fp'] += len(fp)
        tot['detected'] += len(detected)
        tot['labels'] += len(case['defects'])
        tot['false_rejected'] += len(false_rejected)
        tot['unresolved'] += len(unresolved)
        tot['confirmed'] += len(conf)
        tot['false_confirmed'] += len(false_confirmed)
        tot['tokens'] += d['passport']['tokens']
        tot['seconds'] += seconds
    p = tot['tp'] / (tot['tp'] + tot['fp']) if tot['tp'] + tot['fp'] else 1.0
    r = tot['tp'] / (tot['tp'] + tot['fn']) if tot['tp'] + tot['fn'] else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    metrics = {
        'candidate_detection_recall': round(tot['detected'] / tot['labels'], 3) if tot['labels'] else 1.0,
        'reviewer_confirmation_precision': round((tot['confirmed'] - tot['false_confirmed']) / tot['confirmed'], 3) if tot['confirmed'] else None,
        'falsely_rejected_real_defects': tot['false_rejected'],
        'falsely_confirmed_findings': tot['false_confirmed'],
        'unresolved_candidates': tot['unresolved']}
    out = {'mode': 'llm' if a.llm else 'rules-only', 'precision': round(p, 3), 'recall': round(r, 3), 'f1': round(f1, 3),
           'metrics': metrics,
           'totals': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tot.items()}, 'cases': rows}
    print(f"mode={out['mode']} precision={out['precision']} recall={out['recall']} f1={out['f1']} "
          f"TP={tot['tp']} FP={tot['fp']} FN={tot['fn']}")
    print('  ' + ', '.join(f'{k}={v}' for k, v in metrics.items()))
    for row in rows:
        print(f"  {row['doc']}: TP {row['tp']}/{row['labels']}, FP {len(row['fp'])}, FN {row['fn']}, решение {row['decision']}")
        for x in row['fp']:
            print('     FP:', x)
    if a.output:
        Path(a.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    return out


if __name__ == '__main__':
    main()
