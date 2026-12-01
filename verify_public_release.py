"""Verify the sanitized public code-and-aggregate-output release.

Participant-level derived inputs are intentionally excluded; see docs/external_input_contract.md.
"""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    manifest_path = ROOT / 'provenance/public_release_sha256.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest:
        raise RuntimeError('The public release manifest is empty.')

    for rel, expected in manifest.items():
        path = ROOT / rel
        if not path.is_file():
            raise RuntimeError(f'Missing public release file: {rel}')
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != expected:
            raise RuntimeError(f'Hash mismatch: {rel}')
        if '__pycache__' in Path(rel).parts or path.suffix.lower() in {'.pyc', '.pyo'}:
            raise RuntimeError(f'Compiled Python artifact must not be published: {rel}')

    required = [
        'results/individual_detection.csv',
        'results/paired_item_sensitivity.csv',
        'results/alpha_threshold_sensitivity.csv',
        'results/waveform_template_summary.csv',
        'results/stage4c_power_summary.csv',
        'manuscript_tables/main_table_1.csv',
        'manuscript_tables/main_table_2.csv',
        'manuscript_tables/main_table_3.csv',
        'manuscript_tables/table_status.csv',
        'figures/supplementary_channel_resolved_waveforms.png',
        'figures/supplementary_channel_resolved_waveforms.pdf',
    ]
    for rel in required:
        if not (ROOT / rel).is_file():
            raise RuntimeError(f'Missing required public release asset: {rel}')

    cff = (ROOT / 'CITATION.cff').read_text(encoding='utf-8')
    match = re.search(r'^version:\s*"([^"]+)"\s*$', cff, flags=re.MULTILINE)
    if not match:
        raise RuntimeError('CITATION.cff does not declare a valid quoted version.')
    release_version = match.group(1)

    subprocess.run(
        [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-v'],
        cwd=ROOT,
        check=True,
    )
    print(f'Public release v{release_version} integrity verified: {len(manifest)} files')
    print('Participant-level derived inputs are excluded; see docs/external_input_contract.md and docs/reproducibility_matrix.md.')


if __name__ == '__main__':
    main()
