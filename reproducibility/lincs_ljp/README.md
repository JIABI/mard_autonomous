# LINCS–LJP aggregate evidence and code provenance

This directory contains the publication-facing evidence available for the
LINCS–LJP evaluation:

- `lincs_calibration_candidates_publication.csv`: all 29 calibration
  candidates shown in the external-regime figure;
- `lincs_partition_aggregates_publication.json`: calibration, certification,
  and FINAL aggregates reported in the manuscript;
- `public_indexes/lincs_ljp_episode_index.csv`: one row for each of the 4,049
  complete-case episodes, with public identifiers, component membership and
  the frozen partition assignment;
- `public_indexes/lincs_ljp_component_map.csv`: the 105 perturbation-identity
  components, public structure identifiers, frozen partitions and episode
  counts;
- `public_indexes/build_lincs_public_indexes.py`, the schema, validation JSON
  and checksum manifest: deterministic reconstruction and verification of the
  two publication indexes from public metadata;
- `final_aggregate_return/`: final rule, aggregate return, access receipts,
  artifact bindings, status, report, and the public-release sanitation note;
  and
- `base_pipeline/`: source acquisition, frame construction, component-disjoint
  splitting, modeling, calibration, evaluation, return-contract code and the
  issued data, model, science and statistical freeze contracts.

The evaluation used 4,049 complete-case episodes from 105 perturbation-identity
components, partitioned by whole component into 42 LEARN, 21 CALIBRATION, 21
CERTIFICATION, and 21 FINAL components. The final rule selected all 860 FINAL
episodes. Component-equal FDP was 0.3991737098879956 under the final point
criterion of 0.45, and component-equal mean value was 0.042949006074458625.

The two indexes were reconstructed after the independently executed evaluation
from the cited public metadata and the issued deterministic matching and
partition rules. They contain no L1000 expression values, growth-response
outcomes, predictions, calibration statistics, certification values or FINAL
values. Their construction did not refit a model, select a rule or recompute
an outcome aggregate.

Third-party source files and the remote host's 5.8-GB GCTX are not included.
Reanalysis from episode-level values therefore requires reacquiring the cited
public inputs and running the deposited workflow. The archived
final-continuation runner contains a public placeholder for its original
remote-host path and is retained as execution provenance.
