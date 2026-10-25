# Upload to the existing repository

Target: https://github.com/elahe-gholami/n400-individual-analysis

Extract the delivered ZIP first. Copy the **contents** of its `n400-individual-analysis` folder into the repository root, so that `README.md`, `reproduce.py`, `analysis/` and `data/` appear directly at the top level. Uploading only the ZIP does not create a browsable or executable repository structure.

## Recommended route on Linux

Use a fresh clone in a new working folder. This preserves the remote history and allows review on a separate branch. Change the first variable to the actual location where you extracted the package.

```bash
package_dir="$HOME/Downloads/n400-individual-analysis"
git clone https://github.com/elahe-gholami/n400-individual-analysis.git n400-publication
cd n400-publication
git switch -c reproducible-release
cp -a "$package_dir"/. .
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
git status --short
git diff --stat
git add README.md reproduce.py requirements.txt CITATION.cff LICENSE_STATUS.md .gitignore .gitattributes .github analysis data docs provenance tests results figures
git diff --cached --stat
git commit -m "Add reproducible feature-level N400 analysis"
git push -u origin reproducible-release
```

Review the staged files before committing. Copying this package may replace same-named files in the clone; compare those changes against the existing repository. It does not contain a `.git` directory and does not replace a file named `LICENSE`. Review the new branch on GitHub and merge it after the reproduction workflow passes. If the repository has no initial commit, publishing this first branch can be used to initialize it; choose the desired default branch in the repository settings.

Git credentials must be handled through your own configured Git credential manager or GitHub login. Do not put passwords or tokens into scripts or project files. Do not use force-push to install this package.

## Browser upload

GitHub's browser upload permits up to 100 files at a time and 25 MiB per file. The package contains more than 100 files; upload in separate directory batches, or use Git/GitHub Desktop. Every individual input file is below the browser's per-file limit. Include `.github/`, `.gitignore` and `.gitattributes`, which some file managers hide. Source: https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository

## Before announcing a public release

Retain or select the applicable software license, check the author metadata in `CITATION.cff`, run the full workflow, and inspect the displayed README and figures. The manuscript is not published and has no paper DOI. A future tagged release can receive an archival identifier, but none is asserted here.
