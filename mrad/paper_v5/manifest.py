"""Release manifest generated last from existing staged artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from .config import PaperConfig
from .ledger_io import LedgerStore, sha256_file
from .seeds import short_hash


def _tree_hash(paths: list[Path]) -> str:
    digest = sha256()
    for path in sorted(paths):
        digest.update(str(path.name).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_manifest(
    config: PaperConfig,
    store: LedgerStore,
    package_root: str | Path,
    mode: str,
) -> pd.DataFrame:
    root = Path(package_root).resolve()
    code_files = list((root / "mrad" / "paper_v5").glob("*.py"))
    reduction = root / "analysis_code" / "build_summaries.py"
    plot = root / "plot_code" / "revised_figures.py"
    now = datetime.now(timezone.utc).isoformat()
    return pd.DataFrame([
        dict(
            code_commit_hash=_tree_hash(code_files)[:16],
            config_hash=config.hash,
            fold_assignment_hash=short_hash("folds", 52, 26, 26, config.hash, length=16),
            generator_version=str(config.get("release.generator_version")),
            aggregate_target_constraint=False,
            post_generation_rebalancing=False,
            alpha_grid=",".join(str(a) for a in config.alpha_grid),
            action_normalization=str(config.get("release.action_normalization")),
            J_normalization=str(config.get("release.J_normalization")),
            g_model_id=str(config.get("transport.g_model_id")),
            g_fit_split=str(config.get("transport.g_fit_split")),
            g_derivative_method=str(config.get("transport.g_derivative_method")),
            g_prime_units=str(config.get("transport.g_prime_units")),
            g_prime_lower=float(config.get("transport.g_prime_lower")),
            g_prime_upper=float(config.get("transport.g_prime_upper")),
            freeze_timestamp=now,
            generated_files_sha256=json.dumps(store.numbered_hashes(), sort_keys=True),
            analysis_release_version="v5.2_complete_code",
            analysis_release_timestamp=now,
            reduction_code_sha256=sha256_file(reduction) if reduction.exists() else "unavailable",
            plot_code_sha256=sha256_file(plot) if plot.exists() else "unavailable",
            file_roles="files 1-11 source; file 12 manifest; files 13-19 derived summaries",
            mode=mode,
        )
    ])
