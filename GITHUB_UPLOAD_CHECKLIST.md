# GitHub upload checklist

## Before treating this release as open-source

- [ ] Select a software licence and add its complete text as `LICENSE`.
- [x] Add the current evidence-record DOI, `10.5281/zenodo.21859443`, to
      `CITATION.cff` and `DATA_AVAILABILITY.md`.
- [ ] Confirm author names, affiliations, ORCIDs and funding metadata.
- [ ] Run `./scripts/test_public_source.sh`.
- [ ] Run the cpg0012 source tests:
      `python -m pytest -q tests/test_cpg0012_self_blind_pipeline.py tests/test_target_calibrated_v3.py`.
- [ ] Rebuild all seven main figures:
      `python manuscript/figure_code/build_nc_main_figures.py`.
- [ ] Rebuild the risk--value and cost-sensitivity figures:
      `python manuscript/figure_code/build_frontier_story_figures.py`.
- [ ] Rebuild the 80-block plate-map sensitivity analysis:
      `python manuscript/analysis/cpg0012_plate_cluster_sensitivity/run_plate_cluster_sensitivity.py --output-dir <new-output-directory>`.
- [ ] Confirm `git status` contains no generated outputs, credentials, seeds or
      third-party raw data.

## Update the existing repository

The public remote already has history. Start from a fresh checkout of that
repository, currently audited at commit
`282e02b07ea8e4062fcd5f2f02e0695de62c5dc4`, and review the update before any
push:

```bash
git clone https://github.com/JIABI/mard_autonomous.git
cd mard_autonomous
git pull --ff-only
# Copy the incremental package contents into this checkout.
git rm --ignore-unmatch .DS_Store
git status --short
git diff --check
git diff --stat
git add --all
git commit -m "Update OPAL v1.2.0 reproducibility sources"
# Push only after the authors select a licence and approve the diff.
git push origin main
```

After pushing, confirm that the `source tests` workflow passes. Do not publish
until the licence item above has been resolved by the authors. The prepared
packages do not initialize a repository or perform any remote write.
