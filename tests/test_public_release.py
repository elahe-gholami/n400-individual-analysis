import unittest, pathlib, json, hashlib, re, zipfile
from pypdf import PdfReader
ROOT=pathlib.Path(__file__).resolve().parents[1]
PAT=re.compile(r"sub-[0-9]{3}|participant\s+[0-9]{3}|/home/|/Users/|C:\\Users\\", re.I)
TEXT_EXT={'.md','.txt','.json','.csv','.py','.yml','.yaml','.cff','.toml','.ini','.rst'}
class PublicReleaseTests(unittest.TestCase):
    def test_no_participant_ids_or_local_paths_in_textual_content(self):
        for p in ROOT.rglob('*'):
            if not p.is_file() or p == pathlib.Path(__file__):
                continue
            if p.suffix.lower() in TEXT_EXT:
                txt=p.read_text(errors='ignore')
                self.assertIsNone(PAT.search(txt), str(p))
            elif p.suffix.lower() == '.docx':
                with zipfile.ZipFile(p) as z:
                    for name in z.namelist():
                        if name.endswith('.xml') or name.endswith('.rels'):
                            txt=z.read(name).decode('utf-8','ignore')
                            self.assertIsNone(PAT.search(txt), f'{p}!{name}')
            elif p.suffix.lower() == '.pdf':
                pdf_text='\n'.join((page.extract_text() or '') for page in PdfReader(str(p)).pages)
                self.assertIsNone(PAT.search(pdf_text), str(p))
    def test_public_manifest(self):
        m=json.loads((ROOT/'provenance/public_release_sha256.json').read_text())
        for rel,expected in m.items():
            p=ROOT/rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),expected,rel)
if __name__=='__main__': unittest.main()
