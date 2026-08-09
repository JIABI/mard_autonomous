# Rebuilding the Figure 2 image-context panels

`build_fig2_image_quant_candidate.py` rebuilds the image-linked version of
Main Figure 2 from compact deposited source records and public Cell Painting
Gallery assets. It does not require the private working tree or the full local
cpg0012 profile archive.

From the repository root, install the pinned dependencies and run:

```bash
python -m pip install -r requirements.txt
python manuscript/figure_code/build_fig2_image_quant_candidate.py
```

The default source directory is `manuscript/figure_source_data/`. Use
`--source-dir` and `--build-dir` to supply different locations. The program
downloads only the 40 TIFF objects and two structure renders listed in the
deposited manifest, verifies every SHA-256 value, applies the deposited common
five-channel display transform, and writes PDF, SVG, colour PNG and greyscale
PNG outputs under `manuscript/figure_code/fig2_image_quant_build/`.

The two compounds were selected after the final result was fixed by a declared
median-nearest rule. They provide descriptive assay context, not an additional
inferential sample. The OPAL model used derived per-well morphology profiles,
not the displayed RGB composites. Raw third-party TIFFs are downloaded from the
CC0 Cell Painting Gallery and are not included in this repository.
