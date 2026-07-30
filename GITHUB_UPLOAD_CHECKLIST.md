# GitHub upload checklist

## Before making the repository public

- [ ] Select a software licence and add its complete text as `LICENSE`.
- [ ] Add the Zenodo software DOI and manuscript/preprint identifier to
      `CITATION.cff`.
- [ ] Confirm author names, affiliations, ORCIDs and funding metadata.
- [ ] Run `./scripts/test_public_source.sh`.
- [ ] Run the cpg0012 source tests:
      `python -m pytest -q tests/test_cpg0012_self_blind_pipeline.py tests/test_target_calibrated_v3.py`.
- [ ] Confirm `git status` contains no generated outputs, credentials, seeds or
      third-party raw data.

## Create the repository

Create an empty GitHub repository without an automatically generated README,
licence or `.gitignore`, then run:

```bash
cd /path/to/github_code
git init
git add .
git commit -m "Initial public release of OPAL"
git branch -M main
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

After pushing, enable GitHub Actions and confirm that the `source tests`
workflow passes.
