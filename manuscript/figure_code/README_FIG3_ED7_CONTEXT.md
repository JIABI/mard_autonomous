# Main Fig. 3 and Extended Data Fig. 7 reconstruction

`build_fig3_ed7_context.py` rebuilds the exact finite-campaign boundary and the
CTRP target-misalignment figure from the compact records in
`../figure_source_data/`. It requires Python 3, NumPy, pandas, matplotlib,
Pillow and RDKit 2026.3.5 (pinned by the repository's optional `figures`
dependency).

Run from the manuscript directory:

```bash
python figure_code/build_fig3_ed7_context.py
```

The program writes the publication PDFs to `figs_v2/` and the SVG, PNG and
grayscale previews to `working/auxiliary_figure_formats/`. It does not access
the frozen CTRP archive or download data at plot time.

Main Fig. 3 uses a fixed crop of the real OSCAR modular robotic-platform setup
published as Fig. 6 of Pivin et al., *ACS Synthetic Biology* (2026), DOI
10.1021/acssynbio.5c00733 (CC BY 4.0; source SHA-256 and crop recorded in
`figure_assets/licensed_photos/PHOTO_LICENSES.md`) as contemporary apparatus
context; the analytic phase map and boundary are computed independently of the
image. Extended Data Fig. 7 renders the four
structures from pinned CTRP SMILES, displays the complete seven-family by
four-compound corrected-AUC matrix in a separate full-width band, and connects the 64 deposited measured
viability summaries for the deterministic post-lock NCIH1563 exemplar. Lines
in the response panel guide the eye and are not fitted response curves.
