# Third-party notices

The top-level MIT License applies only to author-generated OPAL software.
External datasets, photographs and software dependencies retain their own
terms.

## Included Cell Painting image subset

The repository includes 40 raw fluorescence-channel TIFFs used to reconstruct
the two microscopy examples in the manuscript. They come from
`cpg0012-wawer-bioactivecompoundprofiling` in the Cell Painting Gallery.

- Data license: CC0 1.0 Universal
- Official license and citation page:
  <https://github.com/broadinstitute/cellpainting-gallery#citationlicense>
- AWS Open Data registry:
  <https://registry.opendata.aws/cellpainting-gallery/>
- File-level provenance:
  `manuscript/figure_source_data/main_fig2_selected_raw_asset_manifest.csv`

The manifest records the source URL, S3 key, object metadata, local relative
path and SHA-256 for every redistributed TIFF. Users should cite the Cell
Painting Gallery and the cpg0012 publications identified on its citation page.
The complete image collection and the cpg0012 profile archive are not included.

## Included photographs

The three contextual photographs under
`manuscript/figure_assets/licensed_photos/` retain the individual public-domain
or Creative Commons terms and attribution records stated in
`manuscript/figure_assets/licensed_photos/PHOTO_LICENSES.md` and
`PHOTO_ASSET_MANIFEST.csv`.

## External datasets not redistributed

The repository does not include the complete LINCS, CTRP, cpg0012 or Causal
Chambers raw archives. Their sources, pinned identifiers and redistribution
boundaries are documented in `DATA_AVAILABILITY.md`.

## Software dependencies

Python dependencies are installed from their upstream distributions and are
not vendored. Their versions are specified in `pyproject.toml` and the
requirements files; each dependency remains under its upstream license.
