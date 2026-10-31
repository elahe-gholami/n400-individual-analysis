"""Verify the sanitized public v1.2.2 code-and-aggregate-output release.

Participant-level derived inputs are intentionally excluded; see docs/external_input_contract.md.
"""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parent
def main():
    manifest=json.loads((ROOT/'provenance/public_release_sha256.json').read_text())
    for rel,expected in manifest.items():
        p=ROOT/rel
        if not p.is_file(): raise RuntimeError(f'Missing public release file: {rel}')
        got=hashlib.sha256(p.read_bytes()).hexdigest()
        if got!=expected: raise RuntimeError(f'Hash mismatch: {rel}')
    required=['results/individual_detection.csv','results/paired_item_sensitivity.csv','results/alpha_threshold_sensitivity.csv','results/waveform_template_summary.csv']
    for rel in required:
        if not (ROOT/rel).is_file(): raise RuntimeError(f'Missing aggregate result: {rel}')
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,check=True)
    print(f'Public release integrity verified: {len(manifest)} files')
    print('Participant-level derived inputs are not included; see docs/external_input_contract.md for scope.')
if __name__=='__main__': main()
