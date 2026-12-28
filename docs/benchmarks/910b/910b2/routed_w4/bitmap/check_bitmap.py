"""Recalculate the GLM one-token and longer-sequence selections from CSV."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median, geometric_mean


def read(name):
    with Path(__file__).with_name(name + '.csv').open() as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert abs(float(a) - float(b)) < 1e-6, (a, b)


def verify_dispatch():
    for run in ('plain', 'dispatch'):
        rows = read(run)
        assert len(rows) == 288
        assert sum(r['local'] == '32' for r in rows) == 96
        assert all(int(r['output_bytes']) > 0 for r in rows)
    rows = read('gemm')
    assert len(rows) == 86
    for k in ['6144', '2048']:
        per_k = [r for r in rows if r['k'] == k]
        assert len(per_k) == 43
        assert sum(r['counts'] == 'one' for r in per_k) == 32
        assert {int(r['rows']) for r in per_k} == set(range(9))
        for r in per_k:
            assert int(r['rows']) == int(r['experts'])
            assert int(r['bytes']) == int(r['n']) * int(r['rows']) * 2


def verify_decode():
    times = defaultdict(dict)
    for r in read('samples'):
        if r['run'] == 'xag243' and int(r['trial']):
            bucket = times[int(r['context']), int(r['trial'])]
            assert r['arm'] not in bucket
            bucket[r['arm']] = float(r['ms'])
    assert len(times) == 12 * 24
    assert all(set(bucket) == {'1', '5', '17', '21'} for bucket in times.values())
    for r in read('summary'):
        if r['run'] != 'xag243':
            continue
        ratio = [s[r['control']] / s[r['candidate']] for s in times.values()]
        close(median(ratio), r['ratio'])
        close(geometric_mean(ratio), r['geomean'])
        assert sum(x > 1 for x in ratio) == int(r['wins'])
    for run, size in [('gp268', 91165096), ('gt268', 182327120)]:
        runs = [r for r in read('glm_check') if r['prefix'] == run]
        assert [r['variant'] for r in runs] == ['baseline', 'candidate', 'candidate', 'baseline']
        assert all(int(r['bytes']) == size and len(r['sha256']) == 64 for r in runs)
        assert len({r['sha256'] for r in runs}) == 1
        checks = [r for r in read('glm_replay') if r['prefix'] == run]
        assert len(checks) == 9
        for r in checks:
            assert abs(float(r['base_ms']) / float(r['new_ms']) - float(r['speedup'])) < 1e-5
            assert r['sha256'] == runs[0]['sha256']
    assert all(r['matches_direct'] == 'true' for r in read('glm_generation'))


def verify_prefill():
    times = defaultdict(dict)
    rows = read('dynamic_samples')
    assert len(rows) == 2 * 7 * 4 * 18
    for r in rows:
        assert r['compared_full'] == '1'
        arm = times[r['run'], r['case'], r['arm']]
        ix = int(r['trial'])
        assert ix not in arm
        arm[ix] = float(r['ms'])
    assert len(times) == 56
    assert all(set(d) == set(range(18)) for d in times.values())
    summary = read('dynamic_summary')
    assert len(summary) == len(times)
    for r in summary:
        base, new = ([times[r['run'], r['case'], a][i] for i in range(1, 17)]
                     for a in (r['base'], r['arm']))
        close(median(base) / median(new), r['speedup'])
        close(sum(base) / sum(new), r['total_speedup'])


if __name__ == '__main__':
    verify_dispatch()
    verify_decode()
    verify_prefill()
    print("Checked dispatch, paired decode, four processes per mode and 1,008 full-output checks.")
