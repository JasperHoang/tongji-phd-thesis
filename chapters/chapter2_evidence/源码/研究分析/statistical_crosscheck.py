"""Independently check published sign counts, exact p values, and fixed Holm families."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

O = Path(__file__).resolve().parent
H = O.parent
checks = []


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    checks.append({'check': label, 'passed': bool(condition)})


def exact(left, right):
    n = left + right
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(left, right)+1)) / 2**n) if n else None


def same(left, right):
    return left is right if left is None or right is None else math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15)


def holm_family(tests, label, pfield='p', adjusted='holm_p'):
    family = [(float(row[pfield]), i) for i, row in enumerate(tests) if row[pfield] is not None]
    running = 0.
    for rank, (p, index) in enumerate(sorted(family)):
        running = min(1., max(running, (len(family)-rank)*p))
        check(same(running, float(tests[index][adjusted])), f'{label} Holm {index}')


for task in ('h1_2', 'h1_4'):
    output = rows(H / task / 'subsets_summary.csv')
    for row in output:
        check(same(exact(int(row['effect']), int(row['against'])), float(row['sign_p_two_sided'])),
              f'{task} {row["subset"]} {row["test"]} exact p')
        check(int(row['n_cases']) == int(row['effect'])+int(row['against'])+int(row['ties']),
              f'{task} {row["subset"]} {row["test"]} case count')
    if task == 'h1_4':
        family = [row for row in output if row['role'] == 'secondary']
        check(len(family) == 7, 'H1-4 prespecified seven secondary tests')
        holm_family(family, 'H1-4', 'sign_p_two_sided')

contact = read(H / 'h1_1/results_contact.json')['tests']['primary|kc']
check(same(exact(*contact['case_sign_effect_vs_against']), contact['case_sign_p_two_sided']), 'H1 contact exact p')

for task in ('h2_1', 'h2_2'):
    parents = rows(H / task / f'{task}_parents.csv')
    cells = rows(H / task / f'{task}_cells.csv')
    results = read(H / task / f'{task}_tests.json')
    groups = defaultdict(list)
    for cell in cells:
        groups[(cell['run_id'], cell['comparison'])].append(cell)
    unique_cells = {(row['run_id'], row['comparison'], row['cell_id']) for row in cells}
    check(len(unique_cells) == len(cells), f'{task} first failure cell unique per comparison')
    check(all(int(row['n_control']) >= 3 and float(row['pbar']) > 0 for row in cells), f'{task} controls and pressure admissible')
    check(len({(row['case'], row['comparison']) for row in parents}) == len(parents), f'{task} one parent per case/comparison')
    for result in results['tests']:
        comparison, metric = result['comparison'], result['metric']
        selected = [row for row in parents if row['comparison'] == comparison]
        values = [float(row[f'median_pct_{metric}']) for row in selected]
        low, high, ties = [sum(test(value) for value in values) for test in (lambda v:v<.5, lambda v:v>.5, lambda v:v==.5)]
        check((low, high, ties) == (result['below'], result['above'], result['ties']), f'{task} {comparison} {metric} counts')
        check(result['n'] == low+high and result['n_total'] == len(values), f'{task} {comparison} {metric} sample sizes')
        check(same(exact(low, high), result['p']), f'{task} {comparison} {metric} exact p')
        for row in selected:
            observed = statistics.median(float(cell[f'pct_{metric}']) for cell in groups[(row['run_id'], comparison)])
            check(same(observed, float(row[f'median_pct_{metric}'])), f'{task} {comparison} {row["run_id"]} {metric} median')
    for comparison in ('rise', 'all'):
        family = [row for row in results['tests'] if row['comparison'] == comparison and row['metric'] != 'K_over_halfwidth_bound']
        check(len(family) == 11, f'{task} {comparison} fixed eleven secondary tests')
        holm_family(family, f'{task} {comparison}')

destination = O / 'statistical_crosscheck.json'
with destination.open('x', encoding='utf-8') as stream:
    json.dump({'source_type':'derived', 'passed':all(row['passed'] for row in checks), 'check_count':len(checks),
               'method':'integer binomial coefficients, direct CSV medians, independent Holm rank calculation',
               'checks':checks}, stream, ensure_ascii=False, indent=2)
failed = [row for row in checks if not row['passed']]
print(json.dumps({'checks':len(checks), 'failed':failed}, ensure_ascii=False))
if failed:
    raise SystemExit(1)
