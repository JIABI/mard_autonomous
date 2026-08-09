# Figure 2 image-context source records

These compact files support the image-context reconstruction for Main Fig. 2.
The two examples were selected after the final lock by minimum absolute
distance to the exact within-group gain median, with lexical `unit_id` as the
exact-tie breaker. The selection is descriptive and is not an inferential
sample.

Run from the repository root:

```bash
python manuscript/figure_code/build_fig2_image_quant_candidate.py
```

The script reads this directory by default. `--source-dir` and `--build-dir`
may be used to choose different locations. It downloads the exact public
cpg0012 objects pinned by URL and SHA-256 in the asset manifest, then applies
the deposited common five-channel transform. Raw TIFF files and derived image
outputs are written only to the selected build directory and are not included
in this repository.

The population-level contract and comparator tables are included as
`main_fig2a_cpg0012_final_contract.csv` and
`main_fig2b_cpg0012_comparators.csv`. The model used derived morphology
profiles; the raw TIFF composites provide image context only.

`main_fig2_image_context_figure_qa.json` records the final 183-mm layout,
1.515 structure-to-microscopy width ratio, font and image inventory, clipping
check, and hashes for the PDF/SVG/PNG/grayscale deliverables.

The cpg0012 archive is CC0 1.0. Cite Wawer et al. (2014), Bray et al. (2017)
and Weisbart et al. (2024), as described in the companion evidence record.

## Main Fig. 3 and Extended Data Fig. 7

The `main_fig4a_*`, `main_fig4b_*` and `main_fig4c_*` files contain the exact
finite-population phase map and selected boundaries. The
`extended_data_fig7*` files contain the frozen calibration and locked summary,
the pinned four-compound structures, the complete seven-by-four corrected-AUC
matrix, the unique median-headroom exemplar rule and the 64 measured
NCIH1563 viability summaries. These are compact derived source records; the
third-party CTRP archive is not redistributed.

Rebuild both figures from the repository root with:

```bash
python manuscript/figure_code/build_fig3_ed7_context.py
```

The script requires NumPy, pandas, matplotlib, Pillow and RDKit; the optional
figure environment pins RDKit in `requirements-figures.txt` and the
`figures` extra in `pyproject.toml`. The Main Fig. 3 photograph is adapted from
Pivin et al., *ACS Synthetic Biology* (2026), Fig. 6, under CC BY 4.0. Its
source, checksum, crop and credit are recorded under
`manuscript/figure_assets/licensed_photos/`. The photograph supplies
contemporary apparatus context and is not hardware or validation data from the
reported study.
