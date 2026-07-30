#!/usr/bin/env python3
"""Outcome-blind public-design audit for the cpg0012 OPAL adapter.

This program is intentionally limited to S3 object metadata, published plate
maps, compound annotations and documentation. It refuses to fetch images,
profiles, single-cell features, quality-control results or other morphology-
derived objects.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable


BUCKET_ENDPOINT = "https://cellpainting-gallery.s3.amazonaws.com/"
DATASET_PREFIX = "cpg0012-wawer-bioactivecompoundprofiling/broad/"
PLATEMAP_PREFIX = DATASET_PREFIX + "workspace/metadata/platemaps/CDRP/platemap/"
BARCODE_KEY = (
    DATASET_PREFIX
    + "workspace/metadata/platemaps/CDRP/barcode_platemap.csv"
)
COMPOUND_KEY = (
    DATASET_PREFIX
    + "workspace/metadata/external_metadata/cdrp_compounds.tsv"
)
README_KEY = DATASET_PREFIX + "workspace/gigascience_profiles/README"
PROFILE_FILE_LIST_KEY = (
    DATASET_PREFIX + "workspace/gigascience_profiles/CDRP_file_list.txt"
)
PROFILE_ARCHIVE_PREFIX = DATASET_PREFIX + "workspace/gigascience_profiles/"
REPROFILE_PREFIX = DATASET_PREFIX + "workspace/profiles/CDRP/"

FORBIDDEN_DOWNLOAD_TOKENS = (
    "/images/",
    "/profiles/",
    "/analysis/",
    "/backend/",
    "/load_data_csv/",
    "/qc/",
    "quality_control",
    "single_cell",
    "sqlite",
    ".parquet",
    ".h5",
    ".hdf",
)
FORBIDDEN_TABULAR_COLUMNS = (
    "auc",
    "ic50",
    "viability",
    "response",
    "outcome",
    "gain",
    "truth",
    "retrieval",
    "phenotype",
    "profile_available",
    "qc_pass",
)


class AuditError(RuntimeError):
    """Raised when the outcome-blind audit boundary is violated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def request_bytes(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "OPAL-cpg0012-design-audit/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def list_objects(
    prefix: str,
    *,
    delimiter: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    objects: list[dict[str, Any]] = []
    common_prefixes: list[str] = []
    continuation: str | None = None
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        query: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if delimiter is not None:
            query["delimiter"] = delimiter
        if continuation is not None:
            query["continuation-token"] = continuation
        url = BUCKET_ENDPOINT + "?" + urllib.parse.urlencode(query)
        root = ET.fromstring(request_bytes(url))
        for item in root.findall("s3:Contents", namespace):
            objects.append(
                {
                    "key": item.findtext("s3:Key", default="", namespaces=namespace),
                    "size": int(
                        item.findtext("s3:Size", default="0", namespaces=namespace)
                    ),
                    "etag": item.findtext(
                        "s3:ETag", default="", namespaces=namespace
                    ).strip('"'),
                    "last_modified": item.findtext(
                        "s3:LastModified", default="", namespaces=namespace
                    ),
                    "storage_class": item.findtext(
                        "s3:StorageClass", default="", namespaces=namespace
                    ),
                }
            )
        common_prefixes.extend(
            item.findtext("s3:Prefix", default="", namespaces=namespace)
            for item in root.findall("s3:CommonPrefixes", namespace)
        )
        if root.findtext("s3:IsTruncated", default="false", namespaces=namespace) != "true":
            break
        continuation = root.findtext(
            "s3:NextContinuationToken", default="", namespaces=namespace
        )
        if not continuation:
            raise AuditError("truncated S3 listing has no continuation token")
    return objects, common_prefixes


def allowed_design_key(key: str) -> bool:
    exact = {BARCODE_KEY, COMPOUND_KEY, README_KEY, PROFILE_FILE_LIST_KEY}
    if key in exact:
        return True
    return key.startswith(PLATEMAP_PREFIX) and key.endswith(".txt")


def assert_download_allowed(key: str) -> None:
    lowered = key.lower()
    if not allowed_design_key(key):
        raise AuditError(f"not an allowlisted design object: {key}")
    if any(token in lowered for token in FORBIDDEN_DOWNLOAD_TOKENS):
        raise AuditError(f"forbidden outcome-bearing object: {key}")


def download_design_object(key: str, destination: Path) -> dict[str, Any]:
    assert_download_allowed(key)
    payload = request_bytes(BUCKET_ENDPOINT + urllib.parse.quote(key, safe="/"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {
        "key": key,
        "local_path": str(destination.resolve()),
        "size": len(payload),
        "sha256": sha256_file(destination),
    }


def sniff_delimiter(path: Path) -> str:
    if path.suffix.lower() == ".tsv" or path.suffix.lower() == ".txt":
        sample = path.read_text(encoding="utf-8-sig", errors="replace")[:8192]
        if sample.count("\t") >= sample.count(","):
            return "\t"
    return ","


def audit_table(path: Path) -> dict[str, Any]:
    delimiter = sniff_delimiter(path)
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            header = [value.strip() for value in next(reader)]
        except StopIteration as error:
            raise AuditError(f"empty design table: {path}") from error
        row_count = sum(1 for row in reader if any(value.strip() for value in row))
    lowered = [column.lower() for column in header]
    forbidden = sorted(
        {
            column
            for column in lowered
            if any(token in column for token in FORBIDDEN_TABULAR_COLUMNS)
        }
    )
    if forbidden:
        raise AuditError(
            f"design table contains forbidden outcome-like columns: "
            f"{path.name}: {forbidden}"
        )
    return {
        "path": str(path.resolve()),
        "delimiter": "TAB" if delimiter == "\t" else "COMMA",
        "row_count": row_count,
        "columns": header,
        "forbidden_columns": forbidden,
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def relative_design_path(key: str) -> Path:
    if key == BARCODE_KEY:
        return Path("platemaps/barcode_platemap.csv")
    if key == COMPOUND_KEY:
        return Path("compound_annotations/cdrp_compounds.tsv")
    if key == README_KEY:
        return Path("documentation/gigascience_profiles_README.txt")
    if key == PROFILE_FILE_LIST_KEY:
        return Path("documentation/CDRP_file_list.txt")
    if key.startswith(PLATEMAP_PREFIX):
        return Path("platemaps/templates") / key.removeprefix(PLATEMAP_PREFIX)
    raise AuditError(f"no local mapping for {key}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    design_dir = output / "design_metadata"

    platemap_objects, _ = list_objects(PLATEMAP_PREFIX)
    profile_archive_objects, _ = list_objects(PROFILE_ARCHIVE_PREFIX)
    _, reprofile_plate_prefixes = list_objects(REPROFILE_PREFIX, delimiter="/")
    exact_keys = [
        BARCODE_KEY,
        COMPOUND_KEY,
        README_KEY,
        PROFILE_FILE_LIST_KEY,
    ]
    download_keys = exact_keys + [
        item["key"]
        for item in platemap_objects
        if item["key"].endswith(".txt")
    ]
    if len(download_keys) != len(set(download_keys)):
        raise AuditError("duplicate design-object key")
    if len(platemap_objects) < 90:
        raise AuditError(
            f"unexpectedly few platemap templates: {len(platemap_objects)}"
        )

    downloads = []
    table_audits = []
    for key in sorted(download_keys):
        destination = design_dir / relative_design_path(key)
        record = download_design_object(key, destination)
        downloads.append(record)
        if (
            destination.suffix.lower() in {".csv", ".tsv", ".txt"}
            and key not in {README_KEY, PROFILE_FILE_LIST_KEY}
        ):
            table_audits.append(audit_table(destination))

    remote_inventory = [
        {
            "scope": "PLATEMAP_TEMPLATE",
            **item,
        }
        for item in platemap_objects
    ]
    remote_inventory.extend(
        {
            "scope": "PROFILE_ARCHIVE_OBJECT_METADATA_ONLY",
            **item,
        }
        for item in profile_archive_objects
    )
    write_csv(
        output / "remote_object_inventory.csv",
        remote_inventory,
        ["scope", "key", "size", "etag", "last_modified", "storage_class"],
    )
    write_csv(
        output / "download_manifest.csv",
        downloads,
        ["key", "local_path", "size", "sha256"],
    )
    write_json(output / "table_schema_audit.json", table_audits)

    archive = next(
        (
            item
            for item in profile_archive_objects
            if item["key"].endswith("/CDRP.tar.gz")
        ),
        None,
    )
    result = {
        "schema": "OPAL_CPG0012_PUBLIC_DESIGN_AUDIT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": "cpg0012-wawer-bioactivecompoundprofiling",
        "dataset_prefix": DATASET_PREFIX,
        "audit_boundary": {
            "s3_object_metadata_read": True,
            "published_platemaps_read": True,
            "compound_annotations_read": True,
            "profiles_downloaded_or_read": False,
            "images_downloaded_or_read": False,
            "morphology_qc_downloaded_or_read": False,
            "outcome_values_used": False,
        },
        "counts": {
            "platemap_template_objects": len(platemap_objects),
            "downloaded_design_objects": len(downloads),
            "reprofile_plate_prefixes_metadata_only": len(reprofile_plate_prefixes),
        },
        "profile_archive_metadata_only": archive,
        "published_design_facts": {
            "unique_tested_compounds_reported": 30616,
            "planned_replicates_per_compound_reported": 4,
            "plates_reported": 406,
            "plate_format": 384,
            "fields_per_well_reported": 6,
            "channels_reported": 5,
            "source": "Bray et al., GigaScience 2017, doi:10.1093/gigascience/giw014",
        },
        "stage_a_status": "DESIGN_METADATA_ACQUIRED__PROFILES_REMAIN_UNOPENED",
    }
    write_json(output / "design_audit.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
