import json
import pathlib
import unittest
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


class PublicAggregateTests(unittest.TestCase):
    def test_individual_detection_counts(self):
        data = pd.read_csv(ROOT / 'results/individual_detection.csv')
        self.assertEqual(len(data), 8)
        expected = {
            ('Active semantic judgment', 'Fixed-window amplitude test'): 14,
            ('Active semantic judgment', 'Latency-adaptive amplitude test'): 11,
            ('Active semantic judgment', 'Combined permutation test'): 12,
            ('Active semantic judgment', 'Spatiotemporal matched filter'): 3,
            ('Ignored speech', 'Fixed-window amplitude test'): 2,
            ('Ignored speech', 'Latency-adaptive amplitude test'): 5,
            ('Ignored speech', 'Combined permutation test'): 6,
            ('Ignored speech', 'Spatiotemporal matched filter'): 2,
        }
        got = {(r.task, r.method): int(r.detected) for r in data.itertuples()}
        self.assertEqual(got, expected)

    def test_stage4c_224_aggregate_rows_reconcile(self):
        public = pd.read_csv(ROOT / 'results/simulation_participant_bootstrap.csv')
        stage4c = pd.read_csv(ROOT / 'results/stage4c_power_summary.csv')
        model_map = {
            'M0': 'Fixed-window amplitude test',
            'M1': 'Latency-adaptive amplitude test',
            'M01': 'Combined permutation test',
            'M2-P100': 'Spatiotemporal matched filter',
            'M2-P75': 'Mixed spatial template 75 percent',
            'M2-P50': 'Mixed spatial template 50 percent',
            'M2-ADAPT': 'Adaptive spatial template',
        }
        stage4c = stage4c.copy()
        stage4c['task'] = stage4c.task.map({'N400Active': 'Active semantic judgment', 'N400Passive': 'Ignored speech'})
        stage4c['method'] = stage4c.model.map(model_map)
        merged = public.merge(stage4c[['task', 'scenario_id', 'method', 'calibrated_power']],
                              left_on=['task', 'scenario', 'method'],
                              right_on=['task', 'scenario_id', 'method'], validate='one_to_one')
        self.assertEqual(len(merged), 224)
        self.assertLess(float((merged.detection_probability - merged.calibrated_power).abs().max()), 5e-10)

    def test_release_reconciliation_record_passes(self):
        checks = json.loads((ROOT / 'provenance/reconciliation_checks.json').read_text())
        for key in ['stage4c_power_reconciliation', 'stage5a_archive',
                    'main_table_1_reconciliation', 'supplementary_s12_rows',
                    'supplementary_s13_rows', 'supplementary_s15_rows',
                    'supplementary_s17_rows',
                    'supplementary_s17_reconciles_public_component_summary',
                    'machine_readable_tables']:
            self.assertTrue(checks[key]['passed'], key)

    def test_s12_s13_s15_s17_match_recomputed_archived_values(self):
        s12 = pd.read_csv(ROOT / 'manuscript_tables/supplementary_table_s12.csv')
        self.assertEqual(len(s12), 8)
        active = s12[s12.Task == 'Active semantic judgment'].set_index('Method')
        self.assertEqual(active.loc['Fixed-window amplitude test', 'Raw p ≤ .025'], '10/21')
        self.assertEqual(active.loc['Combined permutation test', 'Raw p ≤ .025'], '11/21')
        self.assertEqual(active.loc['Spatiotemporal matched filter', 'Raw p ≤ .025'], '1/21')

        s13 = pd.read_csv(ROOT / 'manuscript_tables/supplementary_table_s13.csv')
        self.assertEqual(len(s13), 12)
        target = s13[(s13.Task == 'Active semantic judgment') &
                     (s13['Comparison (A vs B)'].str.startswith('Combined permutation test vs Spatiotemporal'))].iloc[0]
        self.assertAlmostEqual(float(target['Exact p']), 0.001953125, places=12)
        self.assertAlmostEqual(float(target['BH q']), 0.01171875, places=12)

        s15 = pd.read_csv(ROOT / 'manuscript_tables/supplementary_table_s15.csv')
        self.assertEqual(len(s15), 12)
        target = s15[(s15.Task == 'Active semantic judgment') &
                     (s15['First method'] == 'Fixed-window amplitude test') &
                     (s15['Second method'] == 'Spatiotemporal matched filter')].iloc[0]
        self.assertAlmostEqual(float(target['BH q (12)']), 0.0234375, places=12)
        self.assertAlmostEqual(float(target['Bonferroni p (12)']), 0.041015625, places=12)

        s17 = pd.read_csv(ROOT / 'manuscript_tables/supplementary_table_s17.csv')
        self.assertEqual(len(s17), 4)
        self.assertEqual(s17[s17.Task == 'Active semantic judgment']['All recordings'].tolist(), ['12/21', '9/21'])

    def test_public_stage4c_and_stage5a_smoke_tests(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            s4c = ROOT / 'analysis/stage4c/run_stage4c_synthetic_smoke.py'
            s5a = ROOT / 'analysis/stage5a/run_stage5a_synthetic_smoke.py'
            for script, folder in [(s4c, 's4c'), (s5a, 's5a')]:
                output = pathlib.Path(tmp) / folder
                result = __import__('subprocess').run(
                    [__import__('sys').executable, '-B', str(script), '--output-dir', str(output)],
                    cwd=ROOT, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stdout + '\n' + result.stderr)
                summary_files = list(output.glob('*.json'))
                self.assertTrue(summary_files)
                summary = json.loads(summary_files[0].read_text())
                self.assertEqual(summary.get('technical_status'), 'PASS')


if __name__ == '__main__':
    unittest.main()
