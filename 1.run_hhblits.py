"""
1.run_hhblits.py — Run hhblits + hhsearch for all CiliaCarta genes.

Reads genes from CiliaCarta.csv, fetches sequences from UniProt,
runs hhblits (MSA) + hhsearch (PDB70) for each gene, and stores:

    hhpred_results/<ENSG>.json.gz        — hit list (parsed .hhr) [optional]
    hhpred_results/<job_id>.hhr          — raw hhsearch output [optional]
    hhpred_query_proteins.json           — query sequence / UniProt metadata
    hhpred_checkpoint.json               — progress checkpoint (resume-safe)
    hhblits_combined_results_with_info.pkl — combined annotated DataFrame

Run:
    python 1.run_hhblits.py
    python 1.run_hhblits.py --concurrency 4   # parallel genes
    python 1.run_hhblits.py --iters 3          # deeper MSA (default is 1)

Outputs used by the next step:
    → 3.uniprot.py
"""

import argparse
import csv
import glob
import glob as _glob
import gzip
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

import pandas as pd

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.rule import Rule
from rich.text import Text


class MofNCommaColumn(ProgressColumn):
    """M of N progress column with comma-separated thousands."""

    def render(self, task: Task) -> Text:
        completed = int(task.completed)
        total = int(task.total) if task.total is not None else None
        if total is not None:
            return Text(f"{completed:,}/{total:,}", style="progress.download")
        return Text(f"{completed:,}", style="progress.download")


class GenesPerSecondColumn(ProgressColumn):
    """Shows processing speed in genes/s."""

    def render(self, task: Task) -> Text:
        speed = task.speed
        if speed is None:
            return Text("— genes/s", style="progress.data.speed")
        return Text(f"{speed:.2f} genes/s", style="progress.data.speed")

# ── Configuration ─────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent

CILIACARTA_CSV: Path = SCRIPT_DIR / "CiliaCarta.csv"
SKIP_GENES: set[str] = {"ENSG00000161574"}

UNIREF30_DIR: Path = Path(os.getenv("HHSUITE_UNIREF30_DIR",
                                     str(SCRIPT_DIR / "databases" / "UniRef30")))
UNIREF50_DIR: Path = Path(os.getenv("HHSUITE_UNIREF50_DIR",
                                     str(SCRIPT_DIR / "databases" / "UniRef50")))
UNIREF70_DIR: Path = Path(os.getenv("HHSUITE_UNIREF70_DIR",
                                     str(SCRIPT_DIR / "databases" / "UniRef70")))
PDB70_DIR: Path    = Path(os.getenv("HHSUITE_PDB70_DIR",
                                     str(SCRIPT_DIR / "databases" / "pdb70")))
PFAM_DIR: Path     = Path(os.getenv("HHSUITE_PFAM_DIR",
                                     str(SCRIPT_DIR / "databases" / "pfam")))
SCOP70_DIR: Path   = Path(os.getenv("HHSUITE_SCOP70_DIR",
                                     str(SCRIPT_DIR / "databases" / "scop70")))

ACTIVE_TEMPLATE_DB_DIR: Path = PDB70_DIR
ACTIVE_MSA_DB_DIR: Path      = UNIREF30_DIR

RESULTS_DIR: Path = SCRIPT_DIR / os.getenv("HHPRED_RESULTS_DIR", "hhpred_results")
CHECKPOINT_FILE: Path = SCRIPT_DIR / "hhpred_checkpoint.json"
QUERY_INFO_JSON: Path = SCRIPT_DIR / "hhpred_query_proteins.json"
OUTPUT_PKL: Path = SCRIPT_DIR / "hhblits_combined_results_with_info.pkl"

_SYSTEM_CPUS: int = os.cpu_count() or 1


def _total_ram_mb_host() -> int:
    with open("/proc/meminfo") as _f:
        for _line in _f:
            if _line.startswith("MemTotal:"):
                return int(_line.split()[1]) // 1024
    return 0


def _meminfo_mb(key: str) -> int:
    with open("/proc/meminfo") as _f:
        for _line in _f:
            if _line.startswith(f"{key}:"):
                return int(_line.split()[1]) // 1024
    return 0


def _read_int_file(path: str) -> int | None:
    try:
        raw = Path(path).read_text().strip()
        if raw.isdigit():
            return int(raw)
    except Exception:
        pass
    return None


def _cgroup_limit_mb() -> int | None:
    # cgroup v2
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw and raw != "max" and raw.isdigit():
            limit_bytes = int(raw)
            if 0 < limit_bytes < (1 << 60):
                return limit_bytes // (1024 ** 2)
    except Exception:
        pass

    # cgroup v1
    limit_bytes = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit_bytes is not None and 0 < limit_bytes < (1 << 60):
        return limit_bytes // (1024 ** 2)

    return None


def _cgroup_available_mb() -> int | None:
    limit_mb = _cgroup_limit_mb()
    if limit_mb is None:
        return None

    # cgroup v2
    current_bytes = _read_int_file("/sys/fs/cgroup/memory.current")
    if current_bytes is not None:
        return max(0, limit_mb - (current_bytes // (1024 ** 2)))

    # cgroup v1
    current_bytes = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if current_bytes is not None:
        return max(0, limit_mb - (current_bytes // (1024 ** 2)))

    return None


_HOST_RAM_MB: int = _total_ram_mb_host()
_CGROUP_LIMIT_MB: int | None = _cgroup_limit_mb()
_SYSTEM_RAM_MB: int = min(_HOST_RAM_MB, _CGROUP_LIMIT_MB) if _CGROUP_LIMIT_MB else _HOST_RAM_MB


def _parse_maxhits(value: str | int | None) -> int | None:
    """Parse max-hits value, accepting positive ints or 'all'."""
    if value is None:
        return None
    if isinstance(value, int):
        if value < 1:
            raise ValueError("max hits must be >= 1")
        return value

    raw = str(value).strip().lower()
    if raw in {"all", "none", "unlimited", "*"}:
        return None
    n = int(raw)
    if n < 1:
        raise ValueError("max hits must be >= 1")
    return n

HHBLITS_ITERS: int = int(os.getenv("HHBLITS_ITERS", "1"))
HHSUITE_CPUS: int = min(int(os.getenv("HHSUITE_CPUS", "1")), _SYSTEM_CPUS)
HHSEARCH_EVALUE: str = os.getenv("HHSEARCH_EVALUE", "1e-3")
HHSEARCH_MAXHITS: int | None = _parse_maxhits(os.getenv("HHSEARCH_MAXHITS", "all"))
HHSUITE_TMPDIR: str = os.getenv("HHSUITE_TMPDIR", "")
HHSUITE_KEEP_TMP: bool = os.getenv("HHSUITE_KEEP_TMP", "0").strip().lower() in {"1", "true", "yes"}
HHPRED_KEEP_JSON: bool = os.getenv("HHPRED_KEEP_JSON", "0").strip().lower() in {"1", "true", "yes"}
HHPRED_KEEP_HHR: bool = os.getenv("HHPRED_KEEP_HHR", "0").strip().lower() in {"1", "true", "yes"}
JOB_CONCURRENCY: int = max(1, int(os.getenv("HHPRED_JOB_CONCURRENCY", "1")))
RAM_LIMIT_FRAC: float = float(os.getenv("HHSUITE_RAM_LIMIT_FRAC", "0.4"))

# ── Database registry ─────────────────────────────────────────────────────────
# Mirrors the database choices available on https://toolkit.tuebingen.mpg.de/tools/hhpred

# Each entry: key -> (label, dest_dir, download_url, local_tarball)
TEMPLATE_DBS: dict[str, tuple[str, Path, str, Path]] = {
    "pdb70": (
        "PDB70  — PDB structures clustered at 70% identity (~27 GB)",
        PDB70_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/pdb70_from_mmcif_latest.tar.gz",
        SCRIPT_DIR / "pdb70_from_mmcif_latest.tar.gz",
    ),
    "pfam": (
        "Pfam   — Protein family HMM profiles, Pfam 35.0 (~2 GB)",
        PFAM_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/pfamA_35.0.tar.gz",
        SCRIPT_DIR / "pfamA_35.0.tar.gz",
    ),
    "scop70": (
        "SCOPe70 — Structural Classification of Proteins, 70% id (~6 GB)",
        SCOP70_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/scop70_1.75_hhsuite3.tar.gz",
        SCRIPT_DIR / "scop70_1.75_hhsuite3.tar.gz",
    ),
}

MSA_DBS: dict[str, tuple[str, Path, str, Path]] = {
    "uniref30": (
        "UniRef30 2023_02 — clustered UniProt for MSA building (~66 GB)",
        UNIREF30_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/uniclust/2023_02/UniRef30_2023_02_hhsuite.tar.gz",
        SCRIPT_DIR / "UniRef30_2023_02_hhsuite.tar.gz",
    ),
    "uniref50": (
        "UniRef50 — UniProt 50% identity clusters for MSA building (~170 GB)",
        UNIREF50_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/uniref50_hhsuite.tar.gz",
        SCRIPT_DIR / "uniref50_hhsuite.tar.gz",
    ),
    "uniref70": (
        "UniRef70 — UniProt 70% identity clusters for MSA building (~320 GB)",
        UNIREF70_DIR,
        "https://wwwuser.gwdguser.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/uniref70_hhsuite.tar.gz",
        SCRIPT_DIR / "uniref70_hhsuite.tar.gz",
    ),
}

DB_REQUIRED_PATTERNS = [
    "*_a3m.ffindex",
    "*_hhm.ffdata",
    "*_hhm.ffindex",
    "*_cs219.ffdata",
    "*_cs219.ffindex",
]

# ── UniProt helpers ───────────────────────────────────────────────────────────

_HTTP_HEADERS = {"Accept": "application/json", "User-Agent": "hhpred-script/1.0"}

_UNIPROT_RE_1 = re.compile(r'^[OPQ][0-9][A-Z0-9]{3}[0-9](?:-\d+)?$', re.IGNORECASE)
_UNIPROT_RE_2 = re.compile(r'^[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:-\d+)?$', re.IGNORECASE)

_uniprot_cache: dict[str, dict] = {}


def is_uniprot_accession(value: str) -> bool:
    text = str(value or "").strip().upper()
    return bool(_UNIPROT_RE_1.match(text) or _UNIPROT_RE_2.match(text))


def fetch_uniprot_info(uniprot_id: str, timeout: int = 20) -> dict:
    """Return metadata dict for a UniProt accession (sequence, organism, Ensembl ID, …)."""
    base_uid = str(uniprot_id).strip().split("-")[0].upper()
    if not base_uid:
        return {}
    if base_uid in _uniprot_cache:
        return _uniprot_cache[base_uid]

    info: dict = {
        "accession": base_uid,
        "ensembl_id": "",
        "sequence": "",
        "organism": "Unknown",
        "reviewed": False,
        "gene_name": "",
    }
    if not requests:
        return info

    try:
        resp = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{base_uid}.json",
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        if resp.ok:
            data = resp.json()
            info["sequence"]  = str((data.get("sequence") or {}).get("value", "")).strip()
            info["accession"] = str(data.get("primaryAccession", base_uid)).strip()
            info["organism"]  = str((data.get("organism") or {}).get("scientificName", "Unknown")).strip()
            info["reviewed"]  = "reviewed" in str(data.get("entryType", "")).lower()

            for gene in data.get("genes", []) or []:
                name = (gene.get("geneName") or {}).get("value")
                if name:
                    info["gene_name"] = str(name)
                    break

            for ref in data.get("uniProtKBCrossReferences", []):
                if str(ref.get("database", "")).strip().upper() == "ENSEMBL":
                    info["ensembl_id"] = str(ref.get("id", "")).split(".")[0]
                    break
    except Exception:
        pass

    _uniprot_cache[base_uid] = info
    return info


def _ensembl_to_uniprot_ids(ensembl_id: str, timeout: int = 30) -> list[str]:
    """Resolve an Ensembl ID to a list of UniProt accessions."""
    if not ensembl_id or not requests:
        return []
    ids: list[str] = []
    try:
        resp = requests.get(
            f"https://rest.ensembl.org/xrefs/id/{ensembl_id}",
            params={"content-type": "application/json"},
            timeout=timeout,
        )
        if resp.ok:
            for entry in resp.json():
                if "uniprot" in (entry.get("dbname") or "").lower():
                    uid = entry.get("primary_id")
                    if uid and uid not in ids:
                        ids.append(uid)
    except Exception:
        pass
    return ids


def fetch_protein_info(ensembl_or_uniprot_id: str, timeout: int = 30) -> dict:
    """
    Resolve either an Ensembl ID or a UniProt accession and return full protein info.
    Returns the first candidate that has a non-empty sequence.
    """
    query = str(ensembl_or_uniprot_id).strip()
    if not query:
        return {}

    candidates = (
        [query] if is_uniprot_accession(query)
        else _ensembl_to_uniprot_ids(query, timeout)
    )

    for uid in candidates:
        info = dict(fetch_uniprot_info(uid, timeout=timeout))
        if info.get("sequence"):
            info["resolved_uniprot_id"] = uid
            if not info.get("ensembl_id") and query.upper().startswith("ENS"):
                info["ensembl_id"] = query
            return info
    return {}


# ── RAM watchdog ──────────────────────────────────────────────────────────────

def _compute_ram_limit_mb() -> int:
    frac = min(max(RAM_LIMIT_FRAC, 0.0), 1.0)
    return int(_SYSTEM_RAM_MB * frac)


def _available_ram_mb() -> int:
    # Match the `top`/`free` "free" column instead of MemAvailable so the
    # displayed number reflects immediately usable free pages.
    host_free_mb = _meminfo_mb("MemFree")

    cgroup_available_mb = _cgroup_available_mb()
    if cgroup_available_mb is None:
        return host_free_mb
    return min(host_free_mb, cgroup_available_mb)


def _free_ram_pct_now() -> float:
    if _SYSTEM_RAM_MB <= 0:
        return 100.0
    free_mb = max(0, _available_ram_mb())
    return min(100.0, (100.0 * free_mb) / _SYSTEM_RAM_MB)


def _safe_default_ram_frac(free_ram_mb_now: int) -> float:
    """
    Suggest a safe default RAM fraction (0..1) for interactive prompt.

    Uses the configured default but caps it to 90% of currently free RAM
    as a guard against immediate watchdog triggers after launch.
    """
    configured = min(max(RAM_LIMIT_FRAC, 0.0), 1.0)
    if _SYSTEM_RAM_MB <= 0:
        return configured
    free_frac = min(1.0, max(0.0, free_ram_mb_now / _SYSTEM_RAM_MB))
    guarded = 0.90 * free_frac
    return min(configured, guarded)


_RAM_LIMIT_MB: int = _compute_ram_limit_mb()
_oom_triggered = threading.Event()
_watchdog_armed = threading.Event()
_active_procs: list[subprocess.Popen] = []
_procs_lock = threading.Lock()


def _ram_watchdog(poll_sec: float = 2.0) -> None:
    while True:
        time.sleep(poll_sec)
        if not _watchdog_armed.is_set() or _oom_triggered.is_set():
            continue

        with _procs_lock:
            has_active_jobs = bool(_active_procs)
        if not has_active_jobs:
            continue

        if _available_ram_mb() < _RAM_LIMIT_MB:
            _oom_triggered.set()
            print(
                f"\n[RAM watchdog] Only {_available_ram_mb()} MB free "
                f"(limit {_RAM_LIMIT_MB} MB) — terminating all active jobs.",
                flush=True,
            )
            with _procs_lock:
                for proc in _active_procs:
                    try:
                        proc.terminate()
                    except Exception:
                        pass


threading.Thread(target=_ram_watchdog, daemon=True, name="ram-watchdog").start()


def _check_ram(gene: str) -> None:
    if _oom_triggered.is_set():
        raise RuntimeError(
            f"[{gene}] Blocked: RAM watchdog triggered "
            f"({_available_ram_mb()} MB available, limit {_RAM_LIMIT_MB} MB)."
        )


# ── Database auto-detection ───────────────────────────────────────────────────

def _find_db_prefix(db_dir: str) -> str:
    """Auto-detect the HH-suite database prefix inside a directory."""
    if not os.path.isdir(db_dir):
        raise FileNotFoundError(f"Database directory not found: {db_dir}")

    candidates: set[str] = set()
    for pattern in ["*_a3m.ffdata", "*_a3m.ffindex", "*_cs219.ffdata", "*_cs219.ffindex"]:
        for path in _glob.glob(os.path.join(db_dir, pattern)):
            prefix = re.sub(
                r'_(a3m|hhm|cs219|ss|a3m_db|hhm_db)\.(ffdata|ffindex|ff)$',
                '', os.path.basename(path),
            )
            if prefix:
                candidates.add(os.path.join(db_dir, prefix))

    for path in _glob.glob(os.path.join(db_dir, "*_a3m_db")):
        prefix = re.sub(r'_a3m_db$', '', os.path.basename(path))
        if prefix:
            candidates.add(os.path.join(db_dir, prefix))

    if not candidates:
        for path in _glob.glob(os.path.join(db_dir, "*.ffdata")):
            prefix = re.sub(r'_[^_]+\.ffdata$', '', os.path.basename(path))
            if prefix:
                candidates.add(os.path.join(db_dir, prefix))

    if not candidates:
        raise FileNotFoundError(
            f"Could not auto-detect HH-suite database prefix in {db_dir}. "
            f"Contents: {os.listdir(db_dir)[:20]}"
        )
    return sorted(candidates, key=len)[0]


# ── HHsuite runner ────────────────────────────────────────────────────────────

def submit_and_poll_hhpred(
    gene: str,
    seq: str,
    *,
    msa_iters: int = HHBLITS_ITERS,
    cpus: int = HHSUITE_CPUS,
    timeout_min: int = 120,
    status_callback=None,
    **_extra,
) -> tuple[str, str, str]:
    """
    Run hhblits → hhsearch for *gene* and return (gene, hhr_text, job_id).
    """
    job_id = f"local_{gene}_{int(time.time())}"

    uniref30 = _find_db_prefix(str(ACTIVE_MSA_DB_DIR))
    pdb70    = _find_db_prefix(str(ACTIVE_TEMPLATE_DB_DIR))

    if HHSUITE_TMPDIR:
        work_dir = HHSUITE_TMPDIR
        os.makedirs(work_dir, exist_ok=True)
        cleanup = False
    else:
        work_dir = tempfile.mkdtemp(prefix=f"hhsuite_{gene}_")
        cleanup = not HHSUITE_KEEP_TMP

    lines   = seq.strip().splitlines()
    raw_seq = "".join(ln.strip() for ln in lines if not ln.startswith(">"))

    fa  = os.path.join(work_dir, f"{gene}.fa")
    a3m = os.path.join(work_dir, f"{gene}.a3m")
    hhr = os.path.join(work_dir, f"{gene}.hhr")

    with open(fa, "w") as f:
        f.write(f">{gene}\n{raw_seq}\n")

    try:
        # Step 1: hhblits — build MSA
        if status_callback:
            _emit(status_callback, gene, event="hhblits_start", job_id=job_id, cpus=cpus, iters=msa_iters)

        _check_ram(gene)
        t0 = time.time()
        proc = subprocess.Popen(
            ["hhblits", "-i", fa, "-d", uniref30, "-oa3m", a3m,
             "-n", str(msa_iters), "-cpu", str(cpus), "-v", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        with _procs_lock:
            _active_procs.append(proc)
        try:
            _, stderr = proc.communicate(timeout=timeout_min * 60)
        finally:
            with _procs_lock:
                _active_procs.remove(proc)
        hhblits_sec = time.time() - t0
        if status_callback:
            _emit(status_callback, gene, event="hhblits_done", job_id=job_id, elapsed_sec=hhblits_sec)

        if _oom_triggered.is_set():
            raise RuntimeError(f"[{gene}] hhblits killed by RAM watchdog.")
        if proc.returncode != 0:
            raise RuntimeError(f"[{gene}] hhblits failed (exit {proc.returncode}):\n{stderr[-2000:]}")
        if not os.path.exists(a3m) or os.path.getsize(a3m) == 0:
            raise RuntimeError(f"[{gene}] hhblits produced no/empty a3m file")

        # Step 1b: addss.pl — annotate query with predicted secondary structure
        if status_callback:
            _emit(status_callback, gene, event="addss_start", job_id=job_id)
        proc = subprocess.Popen(
            ["addss.pl", a3m, a3m, "-a3m"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        with _procs_lock:
            _active_procs.append(proc)
        try:
            _, stderr = proc.communicate(timeout=timeout_min * 60)
        finally:
            with _procs_lock:
                _active_procs.remove(proc)
        if proc.returncode != 0:
            raise RuntimeError(f"[{gene}] addss.pl failed (exit {proc.returncode}):\n{stderr[-2000:]}")

        # Step 2: hhsearch — search PDB70
        if status_callback:
            _emit(status_callback, gene, event="hhsearch_start", job_id=job_id, cpus=cpus)

        _check_ram(gene)
        t0 = time.time()
        hhsearch_cmd = [
            "hhsearch", "-i", a3m, "-d", pdb70, "-o", hhr,
            "-cpu", str(cpus), "-v", "1",
            "-e", str(HHSEARCH_EVALUE),
        ]
        if HHSEARCH_MAXHITS is not None:
            hhsearch_cmd.extend(["-Z", str(HHSEARCH_MAXHITS), "-B", str(HHSEARCH_MAXHITS)])

        proc = subprocess.Popen(
            hhsearch_cmd,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        with _procs_lock:
            _active_procs.append(proc)
        try:
            _, stderr = proc.communicate(timeout=timeout_min * 60)
        finally:
            with _procs_lock:
                _active_procs.remove(proc)
        hhsearch_sec = time.time() - t0
        if status_callback:
            _emit(status_callback, gene, event="hhsearch_done", job_id=job_id, elapsed_sec=hhsearch_sec)

        if _oom_triggered.is_set():
            raise RuntimeError(f"[{gene}] hhsearch killed by RAM watchdog.")
        if proc.returncode != 0:
            raise RuntimeError(f"[{gene}] hhsearch failed (exit {proc.returncode}):\n{stderr[-2000:]}")
        if not os.path.exists(hhr) or os.path.getsize(hhr) < 50:
            raise RuntimeError(f"[{gene}] hhsearch produced no/empty .hhr file")

        with open(hhr) as f:
            hhr_text = f.read()

        if status_callback:
            _emit(status_callback, gene, event="done", job_id=job_id)

        return gene, hhr_text, job_id

    finally:
        if cleanup:
            import shutil
            try:
                shutil.rmtree(work_dir)
            except Exception:
                pass


def _emit(cb, gene: str, status_code: Any = None, job_id: str | None = None, **payload: Any):
    event = payload.pop("event", None)
    if event is None:
        if isinstance(status_code, str):
            event = status_code
        elif isinstance(status_code, int):
            event = {3: "running", 5: "done"}.get(status_code, "status")
        else:
            event = "status"

    data = {"gene": gene, "event": event, "job_id": job_id, **payload}

    try:
        cb(data)
    except TypeError:
        try:
            cb(gene, event, data)
        except Exception:
            try:
                cb(gene, event)
            except Exception:
                pass


# ── HHR parser ────────────────────────────────────────────────────────────────

def parse_hhr(text: str) -> list[dict]:
    """Parse an .hhr file into a list of hit dicts, sorted by rank."""

    def _split_accession(raw_accession: str) -> tuple[str, str]:
        accession_version = str(raw_accession or "").strip()
        accesion = re.sub(r"\.\d+$", "", accession_version)
        return accession_version, accesion

    def _fallback_accession(name_short):
        token = str(name_short or "").strip().split()[0] if str(name_short or "").strip() else ""
        if not token:
            return ""
        cleaned = token.strip().strip(">").strip(";").strip(",")
        parts = [p for p in cleaned.split("|") if p]
        if len(parts) >= 2 and parts[0].lower() in {"sp", "tr", "up"}:
            return parts[1]
        return parts[0] if parts else cleaned

    hits: dict[int, dict] = {}
    in_table = False
    summary_re = re.compile(
        r'^\s*(\d+)\s+(.{30})\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)'
        r'\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s*\((\d+)\)\s*$'
    )

    for line in text.splitlines():
        if line.startswith(" No "):
            in_table = True
            continue
        if in_table:
            if not line.strip():
                in_table = False
                continue
            m = summary_re.match(line)
            if m:
                rank = int(m.group(1))
                hits[rank] = {
                    "rank": rank, "name_short": m.group(2).strip(),
                    "prob": float(m.group(3)), "evalue": m.group(4),
                    "pvalue": m.group(5), "score": float(m.group(6)),
                    "ss_score": float(m.group(7)), "cols": int(m.group(8)),
                    "query_start": int(m.group(9)), "query_end": int(m.group(10)),
                    "template_start": int(m.group(11)), "template_end": int(m.group(12)),
                    "template_len": int(m.group(13)),
                    "accession_version": "", "accesion": "", "description": "", "identities_pct": "", "similarity": "",
                }

    block_re = re.compile(r'\nNo (\d+)\n')
    parts = block_re.split('\n' + text)
    for i in range(1, len(parts), 2):
        rank, block = int(parts[i]), parts[i + 1]
        name_m = re.match(r'^>(\S+)\s*(.*)', block, re.MULTILINE)
        if not name_m:
            continue
        h = hits.setdefault(rank, {"rank": rank})
        accession_version, accesion = _split_accession(name_m.group(1))
        h["accession_version"] = accession_version
        h["accesion"] = accesion
        h["description"] = name_m.group(2).strip()
        stats_m = re.search(
            r'Probab=(\S+)\s+E-value=(\S+)\s+Score=(\S+)\s+'
            r'Aligned_cols=(\d+)\s+Identities=(\d+)%\s+Similarity=(\S+)',
            block,
        )
        if stats_m:
            h.update({
                "prob": float(stats_m.group(1)), "evalue": stats_m.group(2),
                "score": float(stats_m.group(3)), "cols": int(stats_m.group(4)),
                "identities_pct": int(stats_m.group(5)), "similarity": float(stats_m.group(6)),
            })

    for h in hits.values():
        if not str(h.get("accession_version") or "").strip():
            fallback = _fallback_accession(h.get("name_short"))
            accession_version, accesion = _split_accession(fallback)
            h["accession_version"] = accession_version
            h["accesion"] = accesion
        elif not str(h.get("accesion") or "").strip():
            _, accesion = _split_accession(str(h.get("accession_version") or ""))
            h["accesion"] = accesion

    return sorted(hits.values(), key=lambda x: x["rank"])


# ── Pipeline ──────────────────────────────────────────────────────────────────

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
console = Console(stderr=True)

def _resolve_pdb_to_uniprot(pdb_ids: list[str]) -> dict[str, str]:
    """Resolve a list of 4-char PDB IDs to UniProt accessions via RCSB REST API.

    Returns a dict mapping pdb_id (uppercase) → first UniProt accession found.
    PDB IDs that cannot be resolved are omitted from the result.
    """
    if not pdb_ids or not requests:
        return {}
    mapping: dict[str, str] = {}
    unique = list(dict.fromkeys(p.upper() for p in pdb_ids if p))
    console.print(f"  [bold cyan]Resolving {len(unique):,} PDB IDs → UniProt via RCSB…[/bold cyan]")
    for pdb_id in unique:
        try:
            resp = requests.get(
                f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}",
                timeout=15,
                headers=_HTTP_HEADERS,
            )
            if resp.status_code != 200:
                continue
            entity_ids = (
                resp.json()
                .get("rcsb_entry_container_identifiers", {})
                .get("polymer_entity_ids", [])
            )
            for eid in entity_ids:
                r2 = requests.get(
                    f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id.lower()}/{eid}",
                    timeout=15,
                    headers=_HTTP_HEADERS,
                )
                if r2.status_code != 200:
                    continue
                uids = (
                    r2.json()
                    .get("rcsb_polymer_entity_container_identifiers", {})
                    .get("uniprot_ids", [])
                )
                if uids:
                    mapping[pdb_id] = uids[0]
                    break
        except Exception:
            pass
    console.print(f"  [green]✓[/green] Resolved {len(mapping):,} / {len(unique):,} PDB IDs")
    return mapping


def atomic_pickle_dump(obj, path: Path) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, str(path))


_HIT_FIELDS = [
    "query_ensembl_id", "query_uniprot_id",
    "rank", "accession_version", "accesion", "target_accession_type",
    "description", "prob", "evalue", "pvalue",
    "score", "ss_score", "cols", "query_start", "query_end",
    "template_start", "template_end", "template_len", "identities_pct", "similarity",
    "target_uniprot_id",
]

# ── RefSeq → UniProt mapping ──────────────────────────────────────────────────

REFSEQ_UNIPROT_URL = (
    "https://ftp.ncbi.nlm.nih.gov/refseq/uniprotkb/gene_refseq_uniprotkb_collab.gz"
)
REFSEQ_UNIPROT_LOCAL: Path = SCRIPT_DIR / "gene_refseq_uniprotkb_collab.gz"
REFSEQ_UNIPROT_PKL:   Path = SCRIPT_DIR / "gene_refseq_uniprotkb_collab.pkl"

_refseq_to_uniprot: dict[str, list[str]] | None = None  # lazy-loaded


def _load_refseq_uniprot_map() -> dict[str, list[str]]:
    """Load (and cache) a dict mapping RefSeq accession → [UniProt IDs].

    On first use the .gz is parsed and the result is saved as a pickle for
    faster loading on subsequent runs.
    """
    global _refseq_to_uniprot
    if _refseq_to_uniprot is not None:
        return _refseq_to_uniprot

    # Fast path: pickle already exists
    if REFSEQ_UNIPROT_PKL.exists():
        try:
            with open(REFSEQ_UNIPROT_PKL, "rb") as fh:
                _refseq_to_uniprot = pickle.load(fh)
            console.print(
                f"  [green]✓[/green] RefSeq→UniProt map loaded from cache "
                f"({len(_refseq_to_uniprot):,} entries)"
            )
            return _refseq_to_uniprot
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not load pickle cache, re-parsing: {exc}")

    if not REFSEQ_UNIPROT_LOCAL.exists():
        console.print(
            f"  [bold cyan]Downloading RefSeq→UniProt map[/bold cyan] from NCBI …"
        )
        try:
            urllib.request.urlretrieve(REFSEQ_UNIPROT_URL, REFSEQ_UNIPROT_LOCAL)
            console.print(f"  [green]✓[/green] Downloaded to {REFSEQ_UNIPROT_LOCAL.name}")
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not download RefSeq→UniProt map: {exc}")
            _refseq_to_uniprot = {}
            return _refseq_to_uniprot

    mapping: dict[str, list[str]] = {}
    try:
        with gzip.open(REFSEQ_UNIPROT_LOCAL, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                refseq_acc = parts[0].strip()
                uniprot_acc = parts[1].strip()
                if not refseq_acc or not uniprot_acc:
                    continue
                # Strip version suffix for the key (e.g. NP_001234.2 → NP_001234)
                refseq_base = re.sub(r"\.\d+$", "", refseq_acc)
                mapping.setdefault(refseq_base, [])
                if uniprot_acc not in mapping[refseq_base]:
                    mapping[refseq_base].append(uniprot_acc)
                # Also index with version
                mapping.setdefault(refseq_acc, [])
                if uniprot_acc not in mapping[refseq_acc]:
                    mapping[refseq_acc].append(uniprot_acc)
    except Exception as exc:
        console.print(f"  [yellow]Warning:[/yellow] could not parse RefSeq→UniProt map: {exc}")
        mapping = {}

    _refseq_to_uniprot = mapping
    console.print(f"  [green]✓[/green] RefSeq→UniProt map loaded ({len(mapping):,} entries)")

    # Save pickle for fast loading on future runs, then remove the .gz
    try:
        with open(REFSEQ_UNIPROT_PKL, "wb") as fh:
            pickle.dump(mapping, fh, protocol=pickle.HIGHEST_PROTOCOL)
        console.print(f"  [green]✓[/green] Cached to {REFSEQ_UNIPROT_PKL.name}")
        REFSEQ_UNIPROT_LOCAL.unlink()
        console.print(f"  [green]✓[/green] Removed {REFSEQ_UNIPROT_LOCAL.name}")
    except Exception as exc:
        console.print(f"  [yellow]Warning:[/yellow] could not save pickle cache: {exc}")

    return _refseq_to_uniprot


_PDB_CHAIN_RE = re.compile(r'^([0-9][A-Za-z0-9]{3})_([A-Za-z0-9]+)$')
_REFSEQ_RE    = re.compile(r'^(NP|XP|WP|YP)_', re.IGNORECASE)
_PFAM_RE      = re.compile(r'^PF\d+', re.IGNORECASE)


def _classify_and_resolve_accession(accesion: str, refseq_map: dict[str, list[str]]) -> tuple[str, str, list[str]]:
    """
    Given a raw accession string return (clean_accession, kind, uniprot_ids).

    kind:        'pdb' | 'refseq' | 'pfam' | 'uniprot' | 'other'
    clean_accession: PDB accession without chain (e.g. '9IJJ' from '9IJJ_4J'),
                     or the original accession for other types.
    uniprot_ids: list of resolved UniProt IDs (empty for pdb/pfam/other).
    """
    acc = str(accesion or "").strip()
    if not acc:
        return acc, "other", []

    # PDB STRUCTURE_CHAIN → keep only structure ID
    pdb_m = _PDB_CHAIN_RE.match(acc)
    if pdb_m:
        return pdb_m.group(1).upper(), "pdb", []

    # RefSeq NP / XP
    if _REFSEQ_RE.match(acc):
        base = re.sub(r"\.\d+$", "", acc)
        ids = refseq_map.get(base) or refseq_map.get(acc) or []
        return acc, "refseq", ids

    # Pfam PF…
    if _PFAM_RE.match(acc):
        return acc, "pfam", []

    # Already a UniProt accession
    if is_uniprot_accession(acc):
        return acc, "uniprot", [acc]

    return acc, "other", []


def load_genes(csv_path: Path = CILIACARTA_CSV) -> list[str]:
    """Read Ensembl Gene IDs from CiliaCarta.csv, skipping known bad entries."""
    genes: list[str] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            gene_id = row.get("Ensembl Gene ID", "").strip()
            if gene_id and gene_id not in SKIP_GENES:
                genes.append(gene_id)
    return genes


def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"processed": {}, "query_info": {}}


def save_checkpoint(data: dict) -> None:
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(data, f, indent=2)


def fetch_sequences(ensembl_ids: list[str], checkpoint: dict) -> None:
    """Fetch and cache UniProt sequences for any IDs not already in checkpoint."""
    query_info = checkpoint.setdefault("query_info", {})
    missing = [eid for eid in ensembl_ids if eid not in query_info]
    if not missing:
        return

    console.print(f"  [bold cyan]Fetching UniProt sequences[/bold cyan] for [bold]{len(missing):,}[/bold] genes …")
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_protein_info, eid): eid for eid in missing}
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold magenta]UniProt[/bold magenta]"),
            BarColumn(bar_width=30),
            MofNCommaColumn(),
            TaskProgressColumn(),
            GenesPerSecondColumn(),
            TimeElapsedColumn(),
            TextColumn("[dim]eta[/dim]"),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("uniprot", total=len(missing))
            for future in as_completed(futures):
                eid = futures[future]
                progress.advance(task_id)
                try:
                    info = future.result()
                    query_info[eid] = {
                        "ensembl_id": eid,
                        "canonical_sequence": str(info.get("sequence") or ""),
                        "query_uniprot_id": str(info.get("accession") or ""),
                        "gene_name": str(info.get("gene_name") or ""),
                    }
                except Exception as exc:
                    console.print(f"[yellow]Warning:[/yellow] failed to fetch {eid}: {exc}")

    save_checkpoint(checkpoint)
    with open(QUERY_INFO_JSON, "w") as f:
        json.dump(query_info, f, indent=2)


def _run_gene(
    eid: str,
    seq: str,
    query_uniprot_id: str,
    checkpoint: dict,
    lock: threading.Lock,
    refseq_map: dict[str, list[str]],
    status_callback=None,
) -> bool:
    """Run HH-suite for one gene. Returns True if any Pfam hits were found."""
    if not seq:
        with lock:
            checkpoint["processed"][eid] = {"status": "FAILED", "error": "No sequence"}
            save_checkpoint(checkpoint)
        if status_callback:
            status_callback({"gene": eid, "event": "failed", "error": "No sequence"})
        return False

    has_pfam = False
    try:
        _, hhr_text, job_id = submit_and_poll_hhpred(
            eid,
            seq,
            msa_iters=HHBLITS_ITERS,
            cpus=HHSUITE_CPUS,
            status_callback=status_callback,
        )
        hits = parse_hhr(hhr_text)

        # Annotate each hit with ensembl/uniprot ids, clean accession, kind
        for h in hits:
            h["query_ensembl_id"] = eid
            h["query_uniprot_id"] = query_uniprot_id
            clean_acc, kind, uniprot_ids = _classify_and_resolve_accession(
                h.get("accesion", ""), refseq_map
            )
            h["accesion"] = clean_acc
            if kind == "pdb":
                av = str(h.get("accession_version") or "")
                pdb_m = _PDB_CHAIN_RE.match(av)
                if pdb_m:
                    h["accession_version"] = pdb_m.group(1).upper()
            if kind == "pfam":
                has_pfam = True
            h["target_accession_type"] = kind
            # Store first UniProt ID (PDB hits resolved later in bulk)
            h["target_uniprot_id"] = uniprot_ids[0] if uniprot_ids else None

        if HHPRED_KEEP_HHR:
            (RESULTS_DIR / f"{job_id}.hhr").write_text(hhr_text)

        if HHPRED_KEEP_JSON:
            with gzip.open(RESULTS_DIR / f"{eid}.json.gz", "wt", encoding="utf-8") as f:
                json.dump({"ensembl_id": eid, "hits": hits}, f)

        atomic_pickle_dump(hits, RESULTS_DIR / f"{eid}.pkl")

        with lock:
            checkpoint["processed"][eid] = {"status": "COMPLETE", "job_id": job_id}
            save_checkpoint(checkpoint)

        if status_callback:
            status_callback({"gene": eid, "event": "complete", "job_id": job_id, "hits": len(hits)})

        return has_pfam, hits

    except Exception as exc:
        with lock:
            checkpoint["processed"][eid] = {"status": "FAILED", "error": str(exc)}
            save_checkpoint(checkpoint)
        if status_callback:
            status_callback({"gene": eid, "event": "failed", "error": str(exc)})

    return has_pfam, []


def run_pipeline(concurrency: int = JOB_CONCURRENCY) -> None:
    if not CILIACARTA_CSV.exists():
        print(f"Error: {CILIACARTA_CSV} not found.", file=sys.stderr)
        sys.exit(1)

    genes = load_genes()
    console.print(f"  [green]✓[/green] Loaded [bold]{len(genes):,}[/bold] genes from {CILIACARTA_CSV.name}")

    checkpoint = load_checkpoint()
    fetch_sequences(genes, checkpoint)

    remaining = [
        eid for eid in genes
        if checkpoint["processed"].get(eid, {}).get("status") != "COMPLETE"
    ]

    # Load hits from per-gene pkls saved in previous (interrupted) runs
    all_hits: list[dict] = []
    for eid in genes:
        if checkpoint["processed"].get(eid, {}).get("status") == "COMPLETE":
            gene_pkl = RESULTS_DIR / f"{eid}.pkl"
            if gene_pkl.exists():
                try:
                    with open(gene_pkl, "rb") as fh:
                        all_hits.extend(pickle.load(fh))
                except Exception as exc:
                    console.print(f"  [yellow]Warning:[/yellow] could not load {gene_pkl.name}: {exc}")

    if not remaining:
        console.print("[green]✓[/green] All genes already processed.")
        if OUTPUT_PKL.exists() and not any(RESULTS_DIR.glob("*.pkl")):
            console.print(f"  [dim]{OUTPUT_PKL.name} already exists.[/dim]")
            return

    console.print(
        f"  [bold cyan]Processing[/bold cyan] [bold]{len(remaining)}[/bold] genes "
        f"([bold]{concurrency}[/bold] concurrent jobs) …"
    )

    # Load RefSeq→UniProt map once (downloads if not present)
    refseq_map = _load_refseq_uniprot_map()

    status_lock = threading.Lock()
    done_count = 0
    failed_count = 0
    any_pfam = False

    def on_status(payload: dict) -> None:
        nonlocal done_count, failed_count
        event = str(payload.get("event", "status"))
        with status_lock:
            if event == "complete":
                done_count += 1
            elif event == "failed":
                failed_count += 1

    checkpoint_lock = threading.Lock()
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold magenta]HH-suite[/bold magenta]"),
        BarColumn(bar_width=30),
        MofNCommaColumn(),
        TaskProgressColumn(),
        GenesPerSecondColumn(),
        TimeElapsedColumn(),
        TextColumn("[dim]eta[/dim]"),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[status]}[/dim]"),
        console=console,
        transient=False,
    )
    task_id = progress.add_task("hhsuite", total=len(remaining), status="starting…")

    console.print()
    with progress:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    _run_gene,
                    eid,
                    checkpoint["query_info"].get(eid, {}).get("canonical_sequence", ""),
                    checkpoint["query_info"].get(eid, {}).get("query_uniprot_id", ""),
                    checkpoint,
                    checkpoint_lock,
                    refseq_map,
                    on_status,
                ): eid
                for eid in remaining
            }

            for future in as_completed(futures):
                eid = futures[future]
                try:
                    gene_had_pfam, hits = future.result()
                    if gene_had_pfam:
                        with status_lock:
                            any_pfam = True
                    with status_lock:
                        all_hits.extend(hits)
                except Exception as exc:  # safety net
                    on_status({"gene": eid, "event": "failed", "error": str(exc)})
                progress.advance(task_id)
                with status_lock:
                    progress.update(
                        task_id,
                        status=f"[red]failed {failed_count:,}[/red]",
                    )

    console.print()
    console.print(Rule("[bold green]Pipeline complete[/bold green]"))
    console.print(
        f"  [green]✓[/green] done [bold]{done_count:,}[/bold]"
        + (f"   [red]✗[/red] failed [bold]{failed_count:,}[/bold]" if failed_count else "")
    )
    if any_pfam:
        console.print(
            "[yellow]Note:[/yellow] Some hits have Pfam (PF…) accessions. "
            "Pfam accessions are not mapped to UniProt IDs and are stored as-is. "
            "[bold]3.uniprot.py cannot be used for Pfam-based hits.[/bold]"
        )

    # ── Build combined pkl (merge new hits with any existing pkl) ─────────────
    query_info = checkpoint.get("query_info", {})
    for h in all_hits:
        qinfo = query_info.get(h.get("query_ensembl_id", ""), {})
        h.setdefault("query_gene_name", qinfo.get("gene_name", ""))
        h.setdefault("query_canonical_sequence", qinfo.get("canonical_sequence", ""))

    new_df = pd.DataFrame(all_hits) if all_hits else pd.DataFrame()

    # Load existing pkl and drop rows for genes we just re-processed
    if OUTPUT_PKL.exists():
        try:
            existing_df = pd.read_pickle(str(OUTPUT_PKL))
            if not new_df.empty and "query_ensembl_id" in existing_df.columns:
                new_eids = set(new_df["query_ensembl_id"].unique())
                existing_df = existing_df[~existing_df["query_ensembl_id"].isin(new_eids)]
            df = pd.concat([existing_df, new_df], ignore_index=True) if not new_df.empty else existing_df
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not load existing pkl ({exc}); using new hits only.")
            df = new_df
    else:
        df = new_df

    if df.empty:
        console.print("[yellow]No hits to save.[/yellow]")
        return

    # ── Resolve PDB → UniProt for rows still missing a target_uniprot_id ──────
    pdb_mask = (df.get("target_accession_type") == "pdb") & df["target_uniprot_id"].isna()
    pdb_ids = list(df.loc[pdb_mask, "accesion"].dropna().unique()) if pdb_mask.any() else []
    if pdb_ids:
        pdb_uniprot = _resolve_pdb_to_uniprot(pdb_ids)
        df.loc[pdb_mask, "target_uniprot_id"] = df.loc[pdb_mask, "accesion"].map(
            lambda a: pdb_uniprot.get(str(a).upper())
        )

    ordered = [c for c in _HIT_FIELDS if c in df.columns]
    extras = [c for c in df.columns if c not in _HIT_FIELDS]
    df = df[ordered + extras]

    atomic_pickle_dump(df, OUTPUT_PKL)
    console.print(f"  [green]✓[/green] Saved [bold]{len(df):,}[/bold] rows → {OUTPUT_PKL.name}")

    # ── Clean up per-gene pkls and results dir ────────────────────────────────
    for gene_pkl in RESULTS_DIR.glob("*.pkl"):
        try:
            gene_pkl.unlink()
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not delete {gene_pkl.name}: {exc}")
    try:
        RESULTS_DIR.rmdir()  # only removes if empty
        console.print(f"  [green]✓[/green] Removed {RESULTS_DIR.name}/")
    except OSError:
        pass  # not empty (e.g. .hhr or .json.gz files kept), leave it


# ── Database management ───────────────────────────────────────────────────────

def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _size_to_gb(size_bytes: int) -> float:
    return size_bytes / (1024 ** 3)


def _bytes_to_gb_ceil(size_bytes: int) -> int:
    return math.ceil(_size_to_gb(size_bytes))


def _quota_value_to_gb(val: str) -> float:
    """Convert values like '123G', '950M', '1.5T' to GB."""
    if not val:
        return 0.0
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)([KMGTP]?)\s*", val)
    if not m:
        return 0.0
    num = float(m.group(1))
    unit = m.group(2)
    factors = {
        "": 1 / (1024 ** 3),
        "K": 1 / (1024 ** 2),
        "M": 1 / 1024,
        "G": 1,
        "T": 1024,
        "P": 1024 ** 2,
    }
    return num * factors.get(unit, 0.0)


def _get_remote_size_bytes(url: str) -> int | None:
    """Return remote file size via HTTP Content-Length, or None if unavailable."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                return int(cl)
    except Exception as exc:
        _log(f"WARNING: could not fetch Content-Length for {url}: {exc}")
    return None


def _required_quota_headroom_gb(download_jobs: list[tuple[str, str, Path]]) -> int:
    """Compute required free GB from remote URL sizes minus existing tarball bytes."""
    remaining_total_bytes = 0

    for name, url, tarball in download_jobs:
        remote_size = _get_remote_size_bytes(url)
        if remote_size is None:
            _log(f"ERROR: {name} remote size unknown (missing/unreadable Content-Length): {url}")
            _log("Cannot predetermine required disk quota without remote size metadata.")
            sys.exit(1)

        local_size = tarball.stat().st_size if tarball.exists() else 0
        remaining = max(0, remote_size - local_size)
        remaining_total_bytes += remaining

        _log(
            f"{name}: remote={_size_to_gb(remote_size):.2f} GB, "
            f"local={_size_to_gb(local_size):.2f} GB, "
            f"remaining={_size_to_gb(remaining):.2f} GB"
        )

    return _bytes_to_gb_ceil(remaining_total_bytes)


def _check_disk_quota(required_headroom_gb: int) -> None:
    """Abort if free quota is less than required_headroom_gb."""
    result = subprocess.run(["quota", "-s"], capture_output=True, text=True)
    if result.returncode != 0:
        _log("WARNING: quota command unavailable, skipping quota check.")
        return

    used_raw = limit_raw = None
    for line in result.stdout.splitlines():
        if "/dev/" in line:
            parts = line.split()
            if len(parts) >= 4:
                used_raw, limit_raw = parts[1], parts[3]
            break

    if used_raw is None or limit_raw is None:
        _log("WARNING: could not parse quota output, skipping quota check.")
        return

    used_gb = _quota_value_to_gb(used_raw)
    limit_gb = _quota_value_to_gb(limit_raw)
    headroom_gb = limit_gb - used_gb
    _log(
        f"Disk quota: {used_gb:.2f} GB used / {limit_gb:.2f} GB hard limit "
        f"({headroom_gb:.2f} GB free)"
    )
    _log(f"Required free quota before download: {required_headroom_gb} GB")

    if headroom_gb < required_headroom_gb:
        _log(
            f"ERROR: Only {headroom_gb:.2f} GB of quota headroom — "
            f"need at least {required_headroom_gb} GB based on pending downloads."
        )
        _log("Free up space before running this script.")
        sys.exit(1)


def _db_present(dest_dir: Path) -> bool:
    """Return True if all required file patterns exist in dest_dir."""
    return all(glob.glob(str(dest_dir / p)) for p in DB_REQUIRED_PATTERNS)


def _download_and_extract(name: str, url: str, tarball: Path, dest_dir: Path) -> None:
    _log(f"=== {name} ===")
    if tarball.exists():
        _log(f"Tarball already present, attempting to resume: {tarball}")
    else:
        _log(f"Starting download: {url}")

    subprocess.run(["wget", "-c", "--progress=bar:force", "-O", str(tarball), url], check=True)
    _log(f"Download complete: {tarball}")

    _log(f"Extracting into {dest_dir} (skipping existing files)...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    extract_log = dest_dir / "extract.log"
    with open(extract_log, "a") as log_fh:
        subprocess.run(
            ["tar", "-xzvf", str(tarball), "-C", str(dest_dir), "--skip-old-files"],
            check=True, stdout=log_fh, stderr=subprocess.STDOUT,
        )
    _log("Extraction complete.")

    _log(f"Checking required files in {dest_dir}...")
    missing = False
    for pattern in DB_REQUIRED_PATTERNS:
        matches = glob.glob(str(dest_dir / pattern))
        if not matches:
            _log(f"  MISSING: {dest_dir}/{pattern}")
            missing = True
        else:
            for f in matches:
                size = Path(f).stat().st_size
                _log(f"  OK: {f} ({size // (1024**2)} MB)")

    if not missing:
        _log(f"{name}: all required files present.")
        _log(f"Removing tarball to free quota space: {tarball}")
        tarball.unlink(missing_ok=True)
    else:
        _log(f"WARNING: some files are still missing — check {extract_log}")


def ensure_databases(template_key: str, msa_key: str) -> None:
    """Download template DB and MSA DB if not already present."""
    t_label, t_dir, t_url, t_tarball = TEMPLATE_DBS[template_key]
    m_label, m_dir, m_url, m_tarball = MSA_DBS[msa_key]

    t_name = template_key.upper()
    m_name = msa_key.upper()

    need_template_db = not _db_present(t_dir)
    need_msa_db = not _db_present(m_dir)

    if not need_template_db and not need_msa_db:
        _log("Both databases already present, skipping download.")
        return

    download_jobs: list[tuple[str, str, Path]] = []
    if need_template_db:
        download_jobs.append((t_name, t_url, t_tarball))
    if need_msa_db:
        download_jobs.append((m_name, m_url, m_tarball))

    required_headroom_gb = _required_quota_headroom_gb(download_jobs)
    _check_disk_quota(required_headroom_gb)

    if need_template_db:
        _log(f"{t_name} database not found in {t_dir}, downloading...")
        _download_and_extract(t_name, t_url, t_tarball, t_dir)
    else:
        _log(f"{t_name} already present in {t_dir}.")

    if need_msa_db:
        _log(f"{m_name} database not found in {m_dir}, downloading...")
        _download_and_extract(m_name, m_url, m_tarball, m_dir)
    else:
        _log(f"{m_name} already present in {m_dir}.")


def _prompt_db_choice(label: str, options: dict[str, tuple]) -> str:
    """Present a numbered menu and return the chosen key."""
    keys = list(options.keys())
    present = {k: _db_present(options[k][1]) for k in keys}

    print(f"\n{'─'*60}")
    print(f"  Select {label}:")
    print(f"{'─'*60}")
    for i, k in enumerate(keys, 1):
        desc = options[k][0]
        status = "[already downloaded]" if present[k] else "[needs download]"
        print(f"  {i}) {desc}  {status}")
    print(f"{'─'*60}")

    while True:
        raw = input(f"  Choice [1-{len(keys)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            chosen = keys[int(raw) - 1]
            print(f"  → {chosen}")
            return chosen
        print(f"  Please enter a number between 1 and {len(keys)}.")


def _prompt_int_value(label: str, default: int, *, min_value: int | None = None, max_value: int | None = None) -> int:
    """Prompt user for an integer with bounds and default value."""
    bounds = []
    if min_value is not None:
        bounds.append(f"min {min_value}")
    if max_value is not None:
        bounds.append(f"max {max_value}")
    bounds_text = f" ({', '.join(bounds)})" if bounds else ""

    while True:
        raw = input(f"  {label}{bounds_text} [default: {default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  Please enter a valid integer.")
            continue
        if min_value is not None and value < min_value:
            print(f"  Value must be >= {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"  Value must be <= {max_value}.")
            continue
        return value


def _prompt_float_value(label: str, default: float, *, min_value: float | None = None, max_value: float | None = None) -> float:
    """Prompt user for a float with bounds and default value."""
    bounds = []
    if min_value is not None:
        bounds.append(f"min {min_value:g}")
    if max_value is not None:
        bounds.append(f"max {max_value:g}")
    bounds_text = f" ({', '.join(bounds)})" if bounds else ""

    while True:
        raw = input(f"  {label}{bounds_text} [default: {default:g}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("  Please enter a valid number.")
            continue
        if min_value is not None and value < min_value:
            print(f"  Value must be >= {min_value:g}.")
            continue
        if max_value is not None and value > max_value:
            print(f"  Value must be <= {max_value:g}.")
            continue
        return value


def _prompt_positive_float_str(label: str, default: str) -> str:
    """Prompt user for a positive floating-point value, returning normalized string."""
    while True:
        raw = input(f"  {label} [default: {default}]: ").strip()
        candidate = default if not raw else raw
        try:
            value = float(candidate)
            if value <= 0:
                print("  Value must be > 0.")
                continue
            return f"{value:g}"
        except ValueError:
            print("  Please enter a valid positive number (e.g., 1e-3).")


def _prompt_max_hits(default: int | None) -> int | None:
    """Prompt user for max hits, accepting positive int or 'all'."""
    default_text = "all" if default is None else str(default)
    while True:
        raw = input(f"  Max hits (integer or 'all') [default: {default_text}]: ").strip()
        candidate = default_text if not raw else raw
        try:
            return _parse_maxhits(candidate)
        except Exception:
            print("  Please enter a positive integer or 'all'.")


def _prompt_bool_value(label: str, default: bool) -> bool:
    """Prompt user for yes/no with boolean default."""
    default_text = "y" if default else "n"
    while True:
        raw = input(f"  {label} [y/n, default: {default_text}]: ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes", "1", "true", "t"}:
            return True
        if raw in {"n", "no", "0", "false", "f"}:
            return False
        print("  Please enter y/yes or n/no.")


# ── Entry point ───────────────────────────────────────────────────────────────

def _print_config(template_key: str, msa_key: str) -> None:
    from rich.table import Table
    t = Table(title="Run configuration", show_header=False, box=None, padding=(0, 2))
    t.add_column("Key",   style="bold cyan",  no_wrap=True)
    t.add_column("Value", style="white")

    t_label, t_dir, _, _ = TEMPLATE_DBS[template_key]
    m_label, m_dir, _, _ = MSA_DBS[msa_key]

    t.add_row("Template DB",    f"{template_key}  ({t_dir})")
    t.add_row("MSA DB",         f"{msa_key}  ({m_dir})")
    t.add_row("hhblits iters",  str(HHBLITS_ITERS))
    t.add_row("CPUs per job",   str(HHSUITE_CPUS))
    t.add_row("Concurrency",    str(JOB_CONCURRENCY))
    t.add_row("E-value cutoff", str(HHSEARCH_EVALUE))
    t.add_row("Max hits",       "all" if HHSEARCH_MAXHITS is None else str(HHSEARCH_MAXHITS))
    t.add_row("Results dir",    str(RESULTS_DIR))
    t.add_row("Checkpoint",     str(CHECKPOINT_FILE))
    t.add_row("RAM limit",      f"{RAM_LIMIT_FRAC:.3f} of total ({RAM_LIMIT_FRAC*100:.1f}% | {_RAM_LIMIT_MB} MB / {_SYSTEM_RAM_MB} MB)")
    t.add_row("Keep tmp files", str(HHSUITE_KEEP_TMP))
    t.add_row("Keep JSON",      str(HHPRED_KEEP_JSON))
    t.add_row("Keep HHR",       str(HHPRED_KEEP_HHR))

    console.print()
    console.print(t)
    console.print()


def main():
    global ACTIVE_TEMPLATE_DB_DIR, ACTIVE_MSA_DB_DIR, JOB_CONCURRENCY, HHBLITS_ITERS
    global HHSUITE_CPUS, RAM_LIMIT_FRAC, _RAM_LIMIT_MB
    global HHSEARCH_EVALUE, HHSEARCH_MAXHITS, HHSUITE_KEEP_TMP
    global HHPRED_KEEP_JSON, HHPRED_KEEP_HHR

    parser = argparse.ArgumentParser(
        description="Run hhblits+hhsearch for all CiliaCarta genes."
    )
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help=f"Number of genes processed in parallel (default: {JOB_CONCURRENCY})",
    )
    parser.add_argument(
        "--iters", type=int, default=None,
        help=f"Number of hhblits MSA-building iterations (default: {HHBLITS_ITERS})",
    )
    parser.add_argument(
        "--cpus", type=int, default=None,
        help=f"CPU threads per hhblits/hhsearch job (default: {HHSUITE_CPUS}, max: {_SYSTEM_CPUS})",
    )
    parser.add_argument(
        "--ram-limit-frac", type=float, default=None,
        help=f"RAM watchdog threshold as fraction of total RAM (0..1). Default: {RAM_LIMIT_FRAC:.3f}",
    )
    parser.add_argument(
        "--evalue", type=str, default=None,
        help=f"hhsearch E-value cutoff (default: {HHSEARCH_EVALUE})",
    )
    parser.add_argument(
        "--max-hits", type=str, default=None,
        help=(
            "Maximum hhsearch hits to keep (positive integer), "
            "or 'all' for unlimited (default: "
            f"{'all' if HHSEARCH_MAXHITS is None else HHSEARCH_MAXHITS})"
        ),
    )
    parser.add_argument(
        "--keep-tmp-files",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=f"Keep temporary HH-suite work directories (default: {HHSUITE_KEEP_TMP})",
    )
    parser.add_argument(
        "--keep-json",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=f"Keep per-gene compressed JSON results (default: {HHPRED_KEEP_JSON})",
    )
    parser.add_argument(
        "--keep-hhr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=f"Keep raw .hhr output files (default: {HHPRED_KEEP_HHR})",
    )
    parser.add_argument(
        "--template-db",
        choices=list(TEMPLATE_DBS.keys()),
        default=None,
        help="Template database for hhsearch (skip interactive prompt)",
    )
    parser.add_argument(
        "--msa-db",
        choices=list(MSA_DBS.keys()),
        default=None,
        help="Sequence database for hhblits MSA building (skip interactive prompt)",
    )
    args = parser.parse_args()

    console.print(Rule("[bold blue]HHpred Pipeline — CiliaCarta[/bold blue]"))

    console.print("\n[bold]Step 1/4[/bold]  Selecting runtime settings…")

    if args.concurrency is not None:
        if args.concurrency < 1:
            console.print(f"[yellow]Warning:[/yellow] --concurrency {args.concurrency} is invalid, clamped to 1.")
            JOB_CONCURRENCY = 1
        else:
            JOB_CONCURRENCY = args.concurrency
    else:
        JOB_CONCURRENCY = _prompt_int_value("Concurrency (genes in parallel)", JOB_CONCURRENCY, min_value=1)

    if args.iters is not None:
        if args.iters < 1:
            console.print(f"[yellow]Warning:[/yellow] --iters {args.iters} is invalid, clamped to 1.")
            HHBLITS_ITERS = 1
        else:
            HHBLITS_ITERS = args.iters
    else:
        HHBLITS_ITERS = _prompt_int_value("hhblits iterations", HHBLITS_ITERS, min_value=1)

    if args.cpus is not None:
        clamped = min(max(args.cpus, 1), _SYSTEM_CPUS)
        if clamped != args.cpus:
            console.print(
                f"[yellow]Warning:[/yellow] --cpus {args.cpus} out of range, "
                f"clamped to {clamped} (system CPUs: {_SYSTEM_CPUS})."
            )
        HHSUITE_CPUS = clamped
    else:
        HHSUITE_CPUS = _prompt_int_value("CPUs per job", HHSUITE_CPUS, min_value=1, max_value=_SYSTEM_CPUS)

    if args.evalue is not None:
        try:
            val = float(args.evalue)
            if val <= 0:
                raise ValueError
            HHSEARCH_EVALUE = f"{val:g}"
        except ValueError:
            console.print(
                f"[yellow]Warning:[/yellow] --evalue {args.evalue!r} is invalid; "
                f"keeping {HHSEARCH_EVALUE}."
            )
    else:
        HHSEARCH_EVALUE = _prompt_positive_float_str("hhsearch E-value cutoff", HHSEARCH_EVALUE)

    if args.max_hits is not None:
        try:
            HHSEARCH_MAXHITS = _parse_maxhits(args.max_hits)
        except Exception:
            console.print(
                f"[yellow]Warning:[/yellow] --max-hits {args.max_hits!r} is invalid; "
                f"keeping {'all' if HHSEARCH_MAXHITS is None else HHSEARCH_MAXHITS}."
            )
    else:
        HHSEARCH_MAXHITS = _prompt_max_hits(HHSEARCH_MAXHITS)

    if args.keep_tmp_files is not None:
        HHSUITE_KEEP_TMP = bool(args.keep_tmp_files)
    else:
        HHSUITE_KEEP_TMP = _prompt_bool_value("Keep temporary files", HHSUITE_KEEP_TMP)

    if args.keep_json is not None:
        HHPRED_KEEP_JSON = bool(args.keep_json)
    else:
        HHPRED_KEEP_JSON = _prompt_bool_value("Keep JSON output files", HHPRED_KEEP_JSON)

    if args.keep_hhr is not None:
        HHPRED_KEEP_HHR = bool(args.keep_hhr)
    else:
        HHPRED_KEEP_HHR = _prompt_bool_value("Keep HHR output files", HHPRED_KEEP_HHR)

    free_ram_mb_now = _available_ram_mb()
    free_ram_pct_now = _free_ram_pct_now()
    configured_ram_frac = min(max(RAM_LIMIT_FRAC, 0.0), 1.0)
    default_ram_frac = _safe_default_ram_frac(free_ram_mb_now)
    console.print(
        "  "
        f"[bold cyan]Current free RAM:[/bold cyan] {free_ram_mb_now:,} MB ({free_ram_mb_now / 1024:.1f} GB) "
        f"/ {_SYSTEM_RAM_MB:,} MB ({_SYSTEM_RAM_MB / 1024:.1f} GB) "
        f"([bold]{free_ram_pct_now:.1f}%[/bold] of total is currently free)"
    )
    if default_ram_frac < configured_ram_frac:
        console.print(
            "  "
            f"[dim]Default RAM fraction adjusted for safety: {default_ram_frac:.3f} "
            f"(configured {configured_ram_frac:.3f}).[/dim]"
        )

    if args.ram_limit_frac is not None:
        clamped = min(max(args.ram_limit_frac, 0.0), 1.0)
        if clamped != args.ram_limit_frac:
            console.print(
                f"[yellow]Warning:[/yellow] --ram-limit-frac {args.ram_limit_frac} is out of range, "
                f"clamped to {clamped:.3f} (allowed: 0..1)."
            )
        RAM_LIMIT_FRAC = clamped
    else:
        RAM_LIMIT_FRAC = _prompt_float_value(
            "RAM limit (fraction, out of 1)",
            default_ram_frac,
            min_value=0.0,
            max_value=1.0,
        )
    _RAM_LIMIT_MB = _compute_ram_limit_mb()

    if _RAM_LIMIT_MB > free_ram_mb_now:
        console.print(
            "  "
            f"[yellow]Warning:[/yellow] RAM limit is {_RAM_LIMIT_MB:,} MB "
            f"({RAM_LIMIT_FRAC*100:.1f}% of total), above current free RAM ({free_ram_mb_now:,} MB). "
            "The watchdog may trigger immediately."
        )

    # ── Interactive DB selection (if not specified on CLI) ─────────────────────
    console.print("\n[bold]Step 2/4[/bold]  Selecting databases…")
    template_key = args.template_db or _prompt_db_choice("template database for hhsearch", TEMPLATE_DBS)
    msa_key      = args.msa_db      or _prompt_db_choice("sequence database for hhblits", MSA_DBS)
    console.print(f"  [green]✓[/green] Template DB: [bold]{template_key}[/bold]")
    console.print(f"  [green]✓[/green] MSA DB:      [bold]{msa_key}[/bold]")

    # ── Wire chosen DBs into module globals so runner picks them up ────────────
    ACTIVE_TEMPLATE_DB_DIR = TEMPLATE_DBS[template_key][1]
    ACTIVE_MSA_DB_DIR      = MSA_DBS[msa_key][1]

    os.environ["HHPRED_JOB_CONCURRENCY"] = str(JOB_CONCURRENCY)
    os.environ["HHBLITS_ITERS"] = str(HHBLITS_ITERS)
    os.environ["HHSUITE_CPUS"] = str(HHSUITE_CPUS)
    os.environ["HHSEARCH_EVALUE"] = str(HHSEARCH_EVALUE)
    os.environ["HHSEARCH_MAXHITS"] = "all" if HHSEARCH_MAXHITS is None else str(HHSEARCH_MAXHITS)
    os.environ["HHSUITE_KEEP_TMP"] = "1" if HHSUITE_KEEP_TMP else "0"
    os.environ["HHPRED_KEEP_JSON"] = "1" if HHPRED_KEEP_JSON else "0"
    os.environ["HHPRED_KEEP_HHR"] = "1" if HHPRED_KEEP_HHR else "0"
    os.environ["HHSUITE_RAM_LIMIT_FRAC"] = f"{RAM_LIMIT_FRAC:g}"

    _print_config(template_key, msa_key)

    console.print("\n[bold]Step 3/4[/bold]  Verifying databases…")
    ensure_databases(template_key, msa_key)
    console.print("  [green]✓[/green] Databases ready.")

    # Arm RAM watchdog only after runtime settings are finalized and before
    # actual HH-suite jobs start.
    _oom_triggered.clear()
    _watchdog_armed.set()

    console.print("\n[bold]Step 4/4[/bold]  Running HH-suite pipeline…")
    run_pipeline(concurrency=JOB_CONCURRENCY)


if __name__ == "__main__":
    main()
