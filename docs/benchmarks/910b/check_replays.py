#!/usr/bin/env python3
"""Validate the paired 910B2 replay tables and summarize shape-level timings."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent / '910b2'
# Shape count, recorded rounds per shape, forwards per sample, variants.
RUNS = {
    'cmb1': (13, 22, 10, ['stock', 'short', 'combine', 'combine_keep_pad']),
    'cmb2': (14, 24, 12, ['stock', 'short', 'combine_12_96']),
    'ex5a': (16, 16, 9, ['stock', 'short', 'vector', 'sparse', 'sparse_trim']),
    'ex5b': (14, 16, 9, ['stock', 'short', 'vector', 'vector_trim']),
}


def check_graphs():
    samples = defaultdict(dict)
    digests = {}
    for name in ('combine', 'vector'):
        with (ROOT / f'deepseek_{name}_graph.csv').open() as stream:
            for row in csv.DictReader(stream):
                run, variant = row['run'], row['variant']
                shape = tuple(int(row[k]) for k in ('batch', 'query', 'context'))
                _, rounds, replays, variants = RUNS[run]
                trial, ms = int(row['trial']), float(row['ms_per_forward'])
                assert run.startswith('cmb' if name == 'combine' else 'ex5')
                assert variant in variants and int(row['replays']) == replays
                assert 0 < trial <= rounds and math.isfinite(ms) and ms > 0
                assert not run.startswith('cmb') or shape[2] == 64
                digest = row['precheck_digest']
                assert len(digest) == 16 and digests.setdefault((run, shape), digest) == digest
                result = samples[run, shape, trial]
                assert variant not in result
                result[variant] = ms

    print('run,reference,candidate,shapes,faster,median_ratio,geomean_ratio')
    for run, (count, rounds, _, variants) in RUNS.items():
        shapes = sorted(s for r, s in digests if r == run)
        assert len(shapes) == count
        for s in shapes:
            for trial in range(1, rounds + 1):
                assert set(samples[run, s, trial]) == set(variants)
        for candidate in variants[1:]:
            for ref in ['stock', 'short']:
                if ref == candidate:
                    continue
                ratios = []
                for s in shapes:
                    # The second restoration experiment changes the operator
                    # only for 12..96 gathered rows after TP padding.
                    if run == 'cmb2' and s[0] * s[1] <= 8:
                        continue
                    pairs = (samples[run, s, i] for i in range(1, rounds + 1))
                    ratios.append(median(p[ref] / p[candidate] for p in pairs))
                print(f'{run},{ref},{candidate},{len(ratios)},{sum(x > 1 for x in ratios)},'
                      f'{median(ratios):.5f},{geometric_mean(ratios):.5f}')


def check_glm():
    print('chip,dp,tp,shapes,faster,median_ratio,geomean_ratio')
    for chip in ('910b1', '910b2'):
        times = defaultdict(dict)
        with (ROOT.parent / chip / 'glm_fixture.csv').open() as stream:
            for row in csv.DictReader(stream):
                dp, tp, run, trial = map(int, (row['dp'], row['tp'], row['run'], row['trial']))
                shape = tuple(int(row[k]) for k in ('batch_per_dp', 'query', 'context'))
                assert (dp, tp) in ((1, 8), (2, 4))
                assert 1 <= run <= 4 and 1 <= trial <= 15 and int(row['iters']) == 11
                arm = 'stock' if run in (1, 4) else 'optimized'
                assert row['variant'] == arm
                v = float(row['ms_per_forward'])
                series = times[dp, shape, arm]
                assert math.isfinite(v) and v > 0 and (run, trial) not in series
                series[run, trial] = v
        for dp in (1, 2):
            shapes = sorted({s for d, s, arm in times if dp == d})
            assert len(shapes) == 9
            ratios = []
            for s in shapes:
                a, b = [times[dp, s, key].values() for key in ('stock', 'optimized')]
                assert len(a) == len(b) == 30
                ratios.append(median(a) / median(b))
            print(f'{chip},{dp},{8//dp},9,{sum(x > 1 for x in ratios)},'
                  f'{median(ratios):.5f},{geometric_mean(ratios):.5f}')


if __name__ == '__main__':
    check_graphs()
    check_glm()
