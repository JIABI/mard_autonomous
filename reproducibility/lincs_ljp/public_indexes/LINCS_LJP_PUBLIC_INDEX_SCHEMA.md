# LINCS--LJP public episode and component indexes

These two tables reconstruct the public identity and partition layer of the
LINCS--LJP analysis. They were generated after the independent evaluation had
finished, using the issued V1.5 frame-building code and the four public source
files listed in `LINCS_LJP_PUBLIC_INDEX_VALIDATION.json`.

The reconstruction does not read the Level-5 expression matrix, decode the GR
outcome values, fit or evaluate a model, select a decision rule, or open any
certification or FINAL outcome. It therefore cannot alter the reported
qualification result. No GR outcome, expression vector, model prediction,
calibration statistic, certification value, or FINAL value appears in either
table.

## `lincs_ljp_episode_index.csv`

One row per complete-case episode in the frozen primary frame.

- `episode_index`: deterministic 1-based row number after sorting by the
  canonical serialized episode key.
- `episode_key_sha256`: SHA-256 of the canonical episode-key serialization.
- `batch`: LJP batch (`LJP005` or `LJP006`).
- `cell_id`: public LINCS cell identifier.
- `pert_id`: public LINCS perturbagen identifier.
- `pert_iname`: public perturbagen name from the GSE70138 metadata.
- `dose_um`: canonical dose in micromolar units.
- `x_sig_id`: public 3-hour LINCS signature identifier.
- `z_sig_id`: public 24-hour LINCS signature identifier.
- `component_id`: SHA-256 identifier linking to the component table.
- `partition`: frozen component-disjoint partition (`LEARN`, `CALIBRATION`,
  `CERTIFICATION`, or `FINAL_LOCK`).

## `lincs_ljp_component_map.csv`

One row per retained perturbation-identity component. All retained components
are singletons under the issued identity graph.

- `component_id`: SHA-256 of the issued canonical component serialization.
- `pert_id`: sole public LINCS perturbagen identifier in the component.
- `pert_iname`: public perturbagen name.
- `canonical_smiles`: public GSE70138 canonical SMILES value.
- `inchi_key`: public GSE70138 InChIKey.
- `partition`: frozen deterministic partition.
- `episode_count`: number of complete-case episodes assigned to the component.

## Fixed validation targets

- 105 components: 42/21/21/21 across
  LEARN/CALIBRATION/CERTIFICATION/FINAL_LOCK.
- 4,049 episodes: 1,649/750/790/860 across the same partitions.

Run `build_lincs_public_indexes.py` with the public source directory, the
included `base_pipeline` directory, and this directory as the output. Exact
source hashes and output commitments are recorded in the validation JSON and
SHA-256 manifest.
