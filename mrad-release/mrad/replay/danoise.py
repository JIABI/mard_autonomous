"""real-replay — DANOISE operando XAS: fully-automated download -> parse -> normalize ->
landmark extraction -> segment labeling -> validation.

Dataset (hardcoded, decided): Zenodo 10.5281/zenodo.14922524 (DANOISE operando XAS,
CC-BY 4.0; related paper 10.1039/D5JA00155B). Fe K-edge XANES time series during
(de)lithiation; the edge position E0 shifts with oxidation state.

Everything is deterministic and logged; the real-validate gate (not an assumption)
decides whether the ~4-5 eV Fe K-edge shift clears 3x the per-frame E0 localization
uncertainty.
"""
from __future__ import annotations
import hashlib, io, json, re, sys, urllib.request, zipfile
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

DOWNLOAD_URL = "https://zenodo.org/records/14922524/files/data.zip?download=1"
MD5 = "d944463bb9aefb253459126aa012da0d"
DOI_DATA = "10.5281/zenodo.14922524"
DOI_PAPER = "10.1039/D5JA00155B"
LICENSE = "CC-BY 4.0"
PARSER_VERSION = "danoise-1.0"

ROOT = Path("data/real/danoise")
PROC = ROOT / "processed"


# ---------------------------------------------------------------------------
# download (idempotent, md5-verified)
# ---------------------------------------------------------------------------

def _md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(force=False, timeout=120) -> dict:
    """Download+unzip once; skip if the zip exists and md5 matches. Returns a
    manifest of the extracted tree. Network failures raise with a clear message."""
    ROOT.mkdir(parents=True, exist_ok=True)
    zip_path = ROOT / "data.zip"
    have = zip_path.exists() and _md5(zip_path) == MD5
    if force or not have:
        print(f"[download] fetching {DOWNLOAD_URL}")
        try:
            with urllib.request.urlopen(DOWNLOAD_URL, timeout=timeout) as r:
                data = r.read()
        except Exception as e:
            raise SystemExit(f"[download] FAILED ({e}). Manually download {DOWNLOAD_URL} "
                             f"to {zip_path} (md5 {MD5}) and re-run.")
        zip_path.write_bytes(data)
        got = _md5(zip_path)
        if got != MD5:
            raise SystemExit(f"[download] md5 mismatch: got {got} expected {MD5}")
        print(f"[download] md5 OK ({MD5})")
    else:
        print(f"[download] cached zip md5 OK -> skip")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(ROOT)
    files = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file())
    manifest = dict(url=DOWNLOAD_URL, md5=MD5, doi_data=DOI_DATA, doi_paper=DOI_PAPER,
                    license=LICENSE, n_files=len(files), files=files[:200])
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[download] extracted {len(files)} files -> {ROOT}")
    return manifest


# ---------------------------------------------------------------------------
# robust .dat parser (first col energy, remaining cols = successive spectra)
# ---------------------------------------------------------------------------

def parse_dat(path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (energy[E], spectra[T,E], log). Refuses silently-wrong shapes:
    requires >=2 columns, strictly increasing energy, finite values."""
    rows = []
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if not s or s[0] in "#%;":
                continue
            parts = re.split(r"[\s,]+", s)
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"{path}: no numeric rows parsed")
    ncols = {len(r) for r in rows}
    if len(ncols) != 1:
        # ragged: keep the modal column count, drop others (logged)
        from collections import Counter
        modal = Counter(len(r) for r in rows).most_common(1)[0][0]
        rows = [r for r in rows if len(r) == modal]
    arr = np.asarray(rows, float)
    if arr.shape[1] < 2:
        raise ValueError(f"{path}: need >=2 columns (energy + >=1 spectrum), got {arr.shape[1]}")
    energy = arr[:, 0]; spectra = arr[:, 1:].T          # [T, E]
    if not np.isfinite(energy).all():
        raise ValueError(f"{path}: non-finite energy axis")
    if not np.all(np.diff(energy) > 0):
        order = np.argsort(energy); energy = energy[order]; spectra = spectra[:, order]
        if not np.all(np.diff(energy) > 0):
            raise ValueError(f"{path}: energy axis not strictly monotonic after sort")
    # real detector data has scattered masked points (NaN/inf): repair each spectrum
    # by linear interpolation over energy; refuse only a wholly non-finite spectrum.
    n_repaired = 0
    for k in range(spectra.shape[0]):
        bad = ~np.isfinite(spectra[k])
        if bad.all():
            raise ValueError(f"{path}: spectrum {k} is entirely non-finite")
        if bad.any():
            n_repaired += int(bad.sum())
            spectra[k, bad] = np.interp(energy[bad], energy[~bad], spectra[k, ~bad])
    log = dict(path=str(path), n_energy=len(energy), n_spectra=spectra.shape[0],
               e_lo=float(energy[0]), e_hi=float(energy[-1]),
               e_step=float(np.median(np.diff(energy))),
               n_masked_points_repaired=n_repaired)
    print(f"[parse] {Path(path).name}: {spectra.shape[0]} spectra x {len(energy)} energy "
          f"pts [{energy[0]:.1f},{energy[-1]:.1f}] eV")
    return energy, spectra, log


def to_common_grid(energy, spectra, grid=None):
    """Interpolate all spectra onto a common energy grid (identity if already common)."""
    if grid is None:
        grid = energy
    if np.array_equal(grid, energy):
        return grid, spectra
    out = np.vstack([np.interp(grid, energy, s) for s in spectra])
    return grid, out


# ---------------------------------------------------------------------------
# XANES normalization + landmark (E0) extraction
# ---------------------------------------------------------------------------

def _savgol(y, win=9, poly=3):
    try:
        from scipy.signal import savgol_filter
        w = min(win, len(y) - (1 - len(y) % 2)); w = max(5, w | 1)
        return savgol_filter(y, w, min(poly, w - 1))
    except Exception:
        k = np.ones(5) / 5.0
        return np.convolve(y, k, mode="same")


def normalize_xanes(energy, mu, e0_guess):
    """Athena-style flatten: subtract a pre-edge line, divide by the edge step.
    Returns (mu_norm, fit_log). Windows are relative to a rough E0 guess."""
    pre = (energy >= e0_guess - 50) & (energy <= e0_guess - 15)
    post = (energy >= e0_guess + 30) & (energy <= e0_guess + 120)
    log = dict(pre_win=[float(e0_guess - 50), float(e0_guess - 15)],
               post_win=[float(e0_guess + 30), float(e0_guess + 120)])
    if pre.sum() < 3 or post.sum() < 3:
        m = mu - np.median(mu[:5]); step = np.percentile(m, 95) or 1.0
        return m / step, dict(log, fallback=True)
    pc = np.polyfit(energy[pre], mu[pre], 1)
    pre_line = np.polyval(pc, energy)
    qc = np.polyfit(energy[post], mu[post], 1)
    post_line = np.polyval(qc, energy)
    step = float(np.polyval(qc, e0_guess) - np.polyval(pc, e0_guess)) or 1.0
    mu_norm = (mu - pre_line) / step
    return mu_norm, dict(log, edge_step=step, fallback=False)


def _parabolic_peak(x, y, j):
    """Sub-grid peak location by parabolic interpolation around index j (so E0 is a
    continuous value, not quantized to the energy grid -> a flat static block reads
    ~0 drift instead of one spurious grid step)."""
    if 0 < j < len(y) - 1:
        denom = (y[j - 1] - 2 * y[j] + y[j + 1])
        if abs(denom) > 1e-12:
            d = 0.5 * (y[j - 1] - y[j + 1]) / denom
            return float(x[j] + d * (x[j + 1] - x[j]))
    return float(x[j])


def extract_e0(energy, mu, n_boot=24, seed=0, search=None):
    """E0 = energy of maximum dmu/dE (smoothed, SUB-GRID refined). The derivative-max
    search is restricted to `search`=(lo,hi) around the expected edge -- essential for
    wide EXAFS-range scans (6404-8408 eV) where boundary/EXAFS features would otherwise
    win the global argmax. White-line = post-edge max; sigma via residual bootstrap."""
    ys = _savgol(mu)
    dmu = np.gradient(ys, energy)
    band = (np.where((energy >= search[0]) & (energy <= search[1]))[0]
            if search is not None else np.arange(len(energy)))
    if len(band) < 3:
        band = np.arange(len(energy))
    j = int(band[int(np.argmax(dmu[band]))])
    e0 = _parabolic_peak(energy, dmu, j)
    wl_region = np.where((energy > e0 + 2) & (energy < e0 + 30))[0]
    wl = _parabolic_peak(energy, ys, int(wl_region[int(np.argmax(ys[wl_region]))])) \
        if len(wl_region) else e0
    resid = mu - ys
    sd = float(np.std(resid)) or 1e-6
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        db = np.gradient(_savgol(mu + rng.normal(0, sd, size=len(mu))), energy)
        jb = int(band[int(np.argmax(db[band]))])
        boots.append(_parabolic_peak(energy, db, jb))
    return dict(e0=e0, white_line=wl, e0_sigma=float(np.std(boots) + 1e-9),
                edge_step_snr=float(np.ptp(ys) / sd))


# ---------------------------------------------------------------------------
# segment labeling: Excel index->state (+ potential-profile / self fallbacks)
# ---------------------------------------------------------------------------

_STATE_KEYS = {"charge": "charge", "discharge": "discharge", "rest": "rest",
               "ocv": "rest", "relax": "rest"}


_RANGE_RE = re.compile(r"0*(\d+)\s*[-–]\s*0*(\d+)")


def _state_of(v):
    s = str(v).lower()
    # longest keyword first so "discharge" is not swallowed by the "charge" substring
    for k in sorted(_STATE_KEYS, key=len, reverse=True):
        if k in s:
            return _STATE_KEYS[k]
    return None


def load_segments_excel(path, n_spectra) -> tuple[np.ndarray, dict]:
    """Parse the DANOISE spectra-assignment sheet, which lists SEGMENTS (one row per
    charge/rest/discharge block) with a spectrum-index RANGE column ("001-107"), not
    one row per spectrum. Expand ranges to per-spectrum labels. The correct binning
    column (1x vs 3x) is auto-selected by which range-max is closest to n_spectra.
    Defensive + fully logged; raises if it cannot map."""
    import pandas as pd
    df = pd.read_excel(path) if str(path).endswith((".xlsx", ".xls")) else pd.read_csv(path)
    # state column = the column whose values most often match a state keyword
    fracs = {c: float(df[c].map(lambda v: _state_of(v) is not None).mean()) for c in df.columns}
    state_col = max(fracs, key=fracs.get)
    if fracs[state_col] < 0.2:
        raise ValueError(f"{path}: no state (charge/rest/discharge) column; cols={list(df.columns)}")
    # range columns = any column with 'lo-hi' entries; pick the one whose max index
    # best matches n_spectra (distinguishes 1xBinning vs 3xBinning columns)
    def col_ranges(c):
        return [(int(m.group(1)), int(m.group(2))) for v in df[c]
                if (m := _RANGE_RE.search(str(v)))]
    cand = [(c, col_ranges(c)) for c in df.columns if c != state_col]
    cand = [(c, r) for c, r in cand if r]
    if not cand:
        raise ValueError(f"{path}: no spectrum-index range column found; cols={list(df.columns)}")
    range_col, _ = min(cand, key=lambda cr: abs(max(h for _, h in cr[1]) - n_spectra))
    labels = np.array(["rest"] * n_spectra, dtype=object)
    for _, row in df.iterrows():
        st = _state_of(row[state_col]); m = _RANGE_RE.search(str(row[range_col]))
        if st is None or m is None:
            continue
        lo, hi = int(m.group(1)), int(m.group(2))
        labels[max(0, lo - 1):min(hi, n_spectra)] = st        # 1-indexed inclusive ranges
    log = dict(source="excel", state_col=str(state_col), range_col=str(range_col),
               n=int(n_spectra),
               counts={k: int(np.sum(labels == k)) for k in ("charge", "rest", "discharge")})
    return labels.astype(object), log


def segments_from_landmark(e0_track, sigma) -> tuple[np.ndarray, dict]:
    """Fallback labeler: |dE0/dt| large -> dynamic (charge/discharge); flat -> rest.
    Used only if the Excel mapping is unavailable; clearly logged as a fallback."""
    grad = np.abs(np.gradient(e0_track))
    pos = grad[grad > 0]
    thr = max(2 * float(np.median(sigma)), 0.5 * float(np.median(pos) if pos.size else 0.0))
    labels = np.where(grad > thr, "charge", "rest").astype(object)
    return labels, dict(source="landmark_fallback", threshold=float(thr),
                        counts={k: int(np.sum(labels == k)) for k in ("charge", "rest", "discharge")})


def robust_drift(e0_seg):
    """Systematic landmark drift across a segment, robust to per-frame extraction
    noise: |median(last quartile) − median(first quartile)|. (Raw peak-to-peak of N
    noisy points grows ~sqrt(N)·σ and would spuriously flag a flat static block.)"""
    x = np.asarray(e0_seg, float)
    if len(x) < 4:
        return float(abs(x[-1] - x[0])) if len(x) else 0.0
    k = max(2, len(x) // 4)
    return float(abs(np.median(x[-k:]) - np.median(x[:k])))


def _blocks_of(labels):
    """Contiguous [lo,hi) blocks of constant dynamic/static class."""
    cls = np.array(["static" if l == "rest" else "dynamic" for l in labels])
    out = []; i = 0
    while i < len(cls):
        j = i
        while j < len(cls) and cls[j] == cls[i]:
            j += 1
        out.append((int(i), int(j), cls[i])); i = j
    return out


# ---------------------------------------------------------------------------
# process one sample -> processed npz + provenance
# ---------------------------------------------------------------------------

@dataclass
class Processed:
    name: str
    energy: np.ndarray
    frames: np.ndarray          # [T, E] normalized
    e0: np.ndarray              # [T] landmark track
    e0_sigma: np.ndarray        # [T]
    white_line: np.ndarray      # [T]
    labels: np.ndarray          # [T] charge/rest/discharge
    provenance: dict = field(default_factory=dict)


def process_sample(name, dat_path, excel_path=None, seed=0) -> Processed:
    energy, spectra, plog = parse_dat(dat_path)
    energy, spectra = to_common_grid(energy, spectra)
    # robust edge guess: largest mean-spectrum derivative over the INTERIOR (exclude
    # the outer 8% of the wide EXAFS range, where boundary artifacts live)
    lo_i, hi_i = int(0.08 * len(energy)), int(0.92 * len(energy))
    dmean = np.gradient(_savgol(spectra.mean(0)), energy)
    e0_guess = float(energy[lo_i + int(np.argmax(dmean[lo_i:hi_i]))])
    search = (e0_guess - 25.0, e0_guess + 25.0)     # edge search window per frame
    frames = np.zeros_like(spectra); e0 = np.zeros(len(spectra)); sig = np.zeros(len(spectra))
    wl = np.zeros(len(spectra)); norm_logs = []
    for i, mu in enumerate(spectra):
        mn, nlog = normalize_xanes(energy, mu, e0_guess)
        frames[i] = mn
        ex = extract_e0(energy, mn, seed=seed + i, search=search)
        e0[i] = ex["e0"]; sig[i] = ex["e0_sigma"]; wl[i] = ex["white_line"]
        if i < 2:
            norm_logs.append(nlog)
    # segment labels. A MISSING openpyxl is a HARD error (silently relabelling every
    # frame 'rest' would fake a substitutable series -> admit=False). Only a genuine
    # PARSE failure (ValueError) falls back to landmark labeling, loudly.
    if excel_path is not None and Path(excel_path).exists():
        try:
            labels, slog = load_segments_excel(excel_path, len(spectra))
        except ImportError as e:
            raise SystemExit(
                "[preprocess] reading .xlsx spectra-assignment sheets requires openpyxl. "
                "Install it: `pip install openpyxl` (or `conda install openpyxl`). "
                f"({e})") from e
        except ValueError as e:
            print(f"[preprocess] excel PARSE failed ({e}); falling back to landmark "
                  "labeling (LOUD: segment labels are now heuristic, not ground-truth)")
            labels, slog = segments_from_landmark(e0, sig)
    else:
        print(f"[preprocess] no excel for {name}; landmark-based segment labeling "
              "(heuristic, not ground-truth)")
        labels, slog = segments_from_landmark(e0, sig)
    prov = dict(parser_version=PARSER_VERSION, source_dat=str(dat_path),
                source_excel=str(excel_path) if excel_path else None,
                doi_data=DOI_DATA, doi_paper=DOI_PAPER, license=LICENSE, md5=MD5,
                parse_log=plog, e0_guess=e0_guess, norm_logs=norm_logs, segment_log=slog)
    return Processed(name, energy, frames, e0, sig, wl, labels, prov)


def save_processed(p: Processed):
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / f"{p.name}.npz"
    np.savez(out, energy=p.energy, frames=p.frames, e0=p.e0, e0_sigma=p.e0_sigma,
             white_line=p.white_line, labels=p.labels.astype(str),
             timestamps=np.arange(len(p.e0), dtype=float))
    (PROC / f"{p.name}.provenance.json").write_text(json.dumps(p.provenance, indent=2, default=float))
    return out


def load_processed(name) -> Processed:
    d = np.load(PROC / f"{name}.npz", allow_pickle=True)
    prov = json.loads((PROC / f"{name}.provenance.json").read_text())
    return Processed(name, d["energy"], d["frames"], d["e0"], d["e0_sigma"],
                     d["white_line"], d["labels"].astype(object), prov)


# ---------------------------------------------------------------------------
# validation gate
# ---------------------------------------------------------------------------

def validate_series(p: Processed, seed=0) -> dict:
    """Pre-registered qualification: mobility ratio >= 3 AND >= 50 usable frames AND a
    static (rest) block of >= 8 frames. mobility ratio = total dynamic-segment E0 drift
    / median per-frame E0 localization uncertainty."""
    blocks = _blocks_of(p.labels)
    dyn = [(a, b) for a, b, c in blocks if c == "dynamic"]
    stat = [(a, b) for a, b, c in blocks if c == "static"]
    total_drift = float(sum(robust_drift(p.e0[a:b]) for a, b in dyn if b - a >= 2))
    med_sigma = float(np.median(p.e0_sigma)) or 1e-9
    ratio = total_drift / med_sigma
    static_ok = any((b - a) >= 8 for a, b in stat)
    n_ok = int(len(p.e0))
    # dynamic-vs-static drift-rate contrast, bootstrap over frames
    def _rate(seg):
        r = []
        for a, b in seg:
            if b - a >= 2:
                r.extend(np.abs(np.diff(p.e0[a:b])).tolist())
        return np.array(r) if r else np.array([0.0])
    dr, sr = _rate(dyn), _rate(stat)
    rng = np.random.default_rng(seed)
    contrast = float(dr.mean() - sr.mean())
    bs = [rng.choice(dr, len(dr), True).mean() - rng.choice(sr, len(sr), True).mean()
          for _ in range(2000)] if len(dr) and len(sr) else [0.0]
    qualified = bool(ratio >= 3.0 and n_ok >= 50 and static_ok)
    return dict(name=p.name, mobility_ratio=ratio, total_dynamic_drift=total_drift,
                median_e0_sigma=med_sigma, n_frames=n_ok, has_static_block=static_ok,
                n_dynamic_blocks=len(dyn), n_static_blocks=len(stat),
                drift_contrast=dict(mean=contrast, ci_lo=float(np.quantile(bs, .025)),
                                    ci_hi=float(np.quantile(bs, .975))),
                qualified=qualified)


# ---------------------------------------------------------------------------
# smoke fixtures (synthetic .dat + .csv, same formats; no network)
# ---------------------------------------------------------------------------

def make_fixtures(out_dir, T=60, seed=0):
    """A tiny synthetic Fe K-edge series (edge shifts during 'charge', flat in 'rest')
    written in the DANOISE column formats, so the parser+preprocessor+validate+replay
    wire-check without any network."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    energy = np.arange(7080.0, 7180.0, 0.5)
    e0 = np.empty(T); labels = []
    pre, react = T // 4, T // 2
    # physically realistic charge: a plateau then a SHARP LATE swing (two-region-like),
    # so the fastest oxidation-state swing sits AWAY from the median -> a fixed window
    # at the median misses the transient onset while a tracker catches it.
    for i in range(T):
        if i < pre:
            e0[i] = 7112.0; labels.append("rest")
        elif i < pre + react:
            frac = (i - pre) / react
            e0[i] = 7112.0 + 4.5 / (1 + np.exp(-5 * (frac - 0.3)))   # EARLY, gradual swing then plateau
            labels.append("charge")
        else:
            e0[i] = 7116.5; labels.append("rest")
    spectra = []
    for i in range(T):
        edge = 0.5 * (1 + (2 / np.pi) * np.arctan((energy - e0[i]) / 1.5))
        wl = 0.6 * np.exp(-0.5 * ((energy - (e0[i] + 5)) / 3) ** 2)
        pre_bkg = 0.02 * (energy - energy[0]) / 100.0
        mu = pre_bkg + edge + wl + 0.01 * rng.standard_normal(len(energy))
        spectra.append(mu)
    spectra = np.array(spectra)
    # inject scattered masked points (NaN), as in real detector data, to exercise the
    # parser's repair path
    nmask = rng.integers(0, len(energy), size=(T, max(1, len(energy) // 40)))
    for i in range(T):
        spectra[i, nmask[i]] = np.nan
    # .dat: '# energy_eV 001 002 ...' header then col0 energy + one col per spectrum,
    # matching the real DANOISE format
    dat = out_dir / "SMOKE_unbinned.dat"
    hdr = "energy_eV\t" + "\t".join(f"{i+1:03d}" for i in range(T))
    np.savetxt(dat, np.column_stack([energy, spectra.T]), fmt="%.4f",
               header=hdr, comments="# ", delimiter="\t")
    # segment map in the REAL DANOISE RANGE format (state + 'lo-hi' index column),
    # not one row per spectrum
    import csv
    xls = out_dir / "SMOKE_segments.csv"
    segs = []
    i = 0
    while i < T:
        j = i
        while j < T and labels[j] == labels[i]:
            j += 1
        segs.append((labels[i], f"{i+1:03d}-{j:03d}")); i = j
    with open(xls, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["state", "seconds total", "1xBinning spectra"])
        for st, rng_str in segs:
            w.writerow([st, 0, rng_str])
    return dict(dat=str(dat), excel=str(xls), T=T, true_e0=e0.tolist())
