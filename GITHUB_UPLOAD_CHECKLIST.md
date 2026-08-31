# GitHub upload checklist

## Before publishing this open-source release

- [x] Add the selected MIT software licence as the top-level `LICENSE` file.
- [x] Add the current evidence-record DOI, `10.5281/zenodo.21859443`, to
      `CITATION.cff` and `DATA_AVAILABILITY.md`.
- [ ] Confirm author names, affiliations, ORCIDs and funding metadata.
- [ ] Run `./scripts/test_public_source.sh`.
- [ ] Run the cpg0012 source tests:
      `python -m pytest -q tests/test_cpg0012_self_blind_pipeline.py tests/test_target_calibrated_v3.py`.
- [ ] Rebuild the risk--value and cost-sensitivity figures:
      `python manuscript/figure_code/build_frontier_story_figures.py`.
- [ ] Rebuild the 80-block plate-map sensitivity analysis:
      `python manuscript/analysis/cpg0012_plate_cluster_sensitivity/run_plate_cluster_sensitivity.py`.
- [ ] Rebuild the current six-figure manuscript release:
      `./scripts/rebuild_current_manuscript_figures.sh`.
- [ ] Confirm `git status` contains no generated outputs, credentials, seeds or
      third-party raw data.

## Update the existing repository

The public remote already has history. Start from a fresh checkout of that
repository, currently audited at commit
`bf69e5693b18cf461ac39c3a695077705a432c1e`, and review the update before any
push:

```bash
git clone https://github.com/JIABI/mard_autonomous.git
cd mard_autonomous
git pull --ff-only
# Create a recoverable local reference to the pre-release tree.
git tag pre-v1.3.0-public-tree HEAD
# Replace the tracked working tree with the audited clean release directory.
# Run this from the fresh clone and substitute the real release-directory path.
rsync -a --delete --exclude='.git/' /path/to/GITHUB_RELEASE_READY_OPAL_20260831/ ./
git status --short
git diff --check
git diff --stat
git add --all
git commit -m "Release OPAL v1.3.0 submission sources"
# Push only after the authors approve the licence and the complete diff.
git push origin main
```

After pushing, confirm that the `source tests` workflow passes and that GitHub
displays the repository licence as MIT. The prepared packages do not
initialize a repository or perform any remote write.
