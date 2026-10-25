"""Exact paired detection comparisons; BH correction across six pairs per task."""
from pathlib import Path
from itertools import combinations
import pandas as pd
from scipy.stats import binomtest, false_discovery_control

root = Path(__file__).resolve().parents[2] / 'results/inference'
data = pd.read_csv(root / 'paired_filter_results.csv')
rows = []
for task, group in data.groupby('task'):
    wide = group.pivot(index='subject', columns='method', values='permutation_p') <= .05
    task_rows = []
    for first, second in combinations(wide.columns, 2):
        a, b = wide[first], wide[second]
        ab, ba = int((a & ~b).sum()), int((b & ~a).sum())
        p = binomtest(ab, ab + ba, .5).pvalue if ab + ba else 1.
        task_rows.append(dict(task=task, first=first, second=second,
                              first_count=int(a.sum()), second_count=int(b.sum()),
                              first_only=ab, second_only=ba, p=p))
    for row, q in zip(task_rows, false_discovery_control([r['p'] for r in task_rows])):
        row['q'] = q
    rows.extend(task_rows)
pd.DataFrame(rows).to_csv(root / 'paired_filter_method_comparisons.csv', index=False)
