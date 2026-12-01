import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

from pypdf import PdfReader

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAT = re.compile(r"sub-[0-9]{3}|participant\s+[0-9]{3}|/home/|/Users/|C:\\Users\\", re.I)
TEXT_EXT = {'.md', '.txt', '.json', '.csv', '.py', '.yml', '.yaml', '.cff', '.toml', '.ini', '.rst'}


class PublicReleaseTests(unittest.TestCase):
    def test_no_participant_ids_or_local_paths_in_public_text(self):
        manifest = json.loads((ROOT / 'provenance/public_release_sha256.json').read_text())
        for rel in manifest:
            path = ROOT / rel
            if path == pathlib.Path(__file__):
                continue
            if path.suffix.lower() in TEXT_EXT:
                text = path.read_text(errors='ignore')
                self.assertIsNone(PAT.search(text), rel)
            elif path.suffix.lower() == '.docx':
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        if name.endswith(('.xml', '.rels')):
                            text = archive.read(name).decode('utf-8', 'ignore')
                            self.assertIsNone(PAT.search(text), f'{rel}!{name}')
            elif path.suffix.lower() == '.pdf':
                text = '\n'.join((page.extract_text() or '') for page in PdfReader(str(path)).pages)
                self.assertIsNone(PAT.search(text), rel)

    def test_public_manifest(self):
        manifest = json.loads((ROOT / 'provenance/public_release_sha256.json').read_text())
        for rel, expected in manifest.items():
            path = ROOT / rel
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, rel)
        self.assertNotIn('provenance/public_release_sha256.json', manifest)
        self.assertFalse(any('__pycache__' in rel or rel.endswith(('.pyc', '.pyo')) for rel in manifest))

    def test_no_private_or_compiled_artifacts_in_release_manifest(self):
        manifest = json.loads((ROOT / 'provenance/public_release_sha256.json').read_text())
        forbidden = {'.npz', '.npy', '.fif', '.set', '.mat', '.pyo', '.pyc'}
        for rel in manifest:
            path = pathlib.Path(rel)
            self.assertNotIn('__pycache__', path.parts, rel)
            self.assertNotIn('data', path.parts, rel)
            self.assertNotIn(path.suffix.lower(), forbidden, rel)
            self.assertNotIn('private_validation_inputs', path.parts, rel)

    def test_external_scripts_require_safe_input_and_output_paths(self):
        scripts = [
            ROOT / 'analysis' / 'reproduce_results.py',
            ROOT / 'analysis' / 'robustness_diagnostics.py',
            ROOT / 'analysis' / 'render_publication_figures.py',
            ROOT / 'analysis' / 'inference' / 'reproduce_permutations.py',
            ROOT / 'analysis' / 'inference' / 'paired_filter_audit.py',
        ]
        for script in scripts:
            result = subprocess.run([sys.executable, '-B', str(script), '--help'], cwd=ROOT,
                                    capture_output=True, text=True, check=True)
            self.assertIn('--input-dir', result.stdout, script.name)
            self.assertIn('--output-dir', result.stdout, script.name)

    def test_stage5a_driver_has_external_output_and_lock(self):
        script = ROOT / 'analysis' / 'stage5a' / 'run_stage5a_unified_locked_real.py'
        result = subprocess.run([sys.executable, '-B', str(script), '--help'], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        self.assertIn('--output-dir', result.stdout)
        self.assertTrue((ROOT / 'provenance/reference/n400_stage5a/n400_unified_stage5a/model_lock_stage5a.json').is_file())

    def test_manuscript_table_coverage(self):
        table_dir = ROOT / 'manuscript_tables'
        self.assertTrue((table_dir / 'main_table_1.csv').is_file())
        self.assertTrue((table_dir / 'main_table_2.csv').is_file())
        self.assertTrue((table_dir / 'main_table_3.csv').is_file())
        for number in range(1, 18):
            self.assertTrue((table_dir / f'supplementary_table_s{number:02d}.csv').is_file())
        self.assertTrue((table_dir / 'table_status.csv').is_file())


if __name__ == '__main__':
    unittest.main()
