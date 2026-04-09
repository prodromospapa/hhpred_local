"""
1.run_hhblits.py — Run hhblits + hhsearch for all CiliaCarta genes.

Reads genes from CiliaCarta.csv, fetches sequences from UniProt,
runs hhblits (MSA) + hhsearch (PDB70) for each gene, and stores:

    hhpred_results/<ENSG>.pkl              — per-gene hit list
    hhpred_query_proteins.json             — query sequence / UniProt metadata
    hhpred_checkpoint.json                 — progress checkpoint (resume-safe)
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
import gzip
import json
import math
import os
import pickle
import re
import shutil
import sqlite3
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
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.rule import Rule
from rich.text import Text


# ── Rich columns ──────────────────────────────────────────────────────────────

class MofNCommaColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        completed = int(task.completed)
        total = int(task.total) if task.total is not None else None
        if total is not None:
            return Text(f"{completed:,}/{total:,}", style="progress.download")
        return Text(f"{completed:,}", style="progress.download")


class GenesPerSecondColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        speed = task.speed
        if speed is None:
            return Text("— genes/s", style="progress.data.speed")
        return Text(f"{speed:.2f} genes/s", style="progress.data.speed")


# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent

CILIACARTA_CSV  = SCRIPT_DIR / "CiliaCarta.csv"
RESULTS_DIR     = SCRIPT_DIR / os.getenv("HHPRED_RESULTS_DIR", "hhpred_results")
CHECKPOINT_FILE = SCRIPT_DIR / "hhpred_checkpoint.json"
QUERY_INFO_JSON = SCRIPT_DIR / "hhpred_query_proteins.json"
OUTPUT_PKL      = SCRIPT_DIR / "hhblits_combined_results_with_info.pkl"

UNIREF30_DIR     = Path(os.getenv("HHSUITE_UNIREF30_DIR",  str(SCRIPT_DIR / "databases" / "UniRef30")))
UNIREF50_DIR     = Path(os.getenv("HHSUITE_UNIREF50_DIR",  str(SCRIPT_DIR / "databases" / "UniRef50")))
UNIREF70_DIR     = Path(os.getenv("HHSUITE_UNIREF70_DIR",  str(SCRIPT_DIR / "databases" / "UniRef70")))
PDB70_DIR        = Path(os.getenv("HHSUITE_PDB70_DIR",     str(SCRIPT_DIR / "databases" / "pdb70")))
PFAM_DIR         = Path(os.getenv("HHSUITE_PFAM_DIR",      str(SCRIPT_DIR / "databases" / "pfam")))
SCOP70_DIR       = Path(os.getenv("HHSUITE_SCOP70_DIR",    str(SCRIPT_DIR / "databases" / "scop70")))
PROTEOMES_DIR    = Path(os.getenv("HHSUITE_PROTEOMES_DIR", str(SCRIPT_DIR / "databases" / "proteomes")))

ACTIVE_TEMPLATE_DB_DIR: Path = PDB70_DIR
ACTIVE_MSA_DB_DIR: Path      = UNIREF30_DIR

REFSEQ_UNIPROT_URL   = "https://ftp.ncbi.nlm.nih.gov/refseq/uniprotkb/gene_refseq_uniprotkb_collab.gz"
REFSEQ_UNIPROT_LOCAL = SCRIPT_DIR / "gene_refseq_uniprotkb_collab.gz"
REFSEQ_UNIPROT_PKL   = SCRIPT_DIR / "gene_refseq_uniprotkb_collab.pkl"
REFSEQ_UNIPROT_DB    = SCRIPT_DIR / "gene_refseq_uniprotkb_collab.db"

SKIP_GENES: set[str] = {"ENSG00000161574"}

# ── Runtime settings (overridden by CLI / interactive prompts) ─────────────────

_SYSTEM_CPUS: int = os.cpu_count() or 1

HHBLITS_ITERS:   int       = int(os.getenv("HHBLITS_ITERS",  "1"))
HHSUITE_CPUS:    int       = min(int(os.getenv("HHSUITE_CPUS", "1")), _SYSTEM_CPUS)
HHSEARCH_EVALUE: str       = os.getenv("HHSEARCH_EVALUE", "1e-3")
HHSUITE_TMPDIR:  str       = os.getenv("HHSUITE_TMPDIR", "")
HHSUITE_KEEP_TMP: bool     = os.getenv("HHSUITE_KEEP_TMP", "0").strip().lower() in {"1", "true", "yes"}
HHPRED_KEEP_JSON: bool     = os.getenv("HHPRED_KEEP_JSON", "0").strip().lower() in {"1", "true", "yes"}
HHPRED_KEEP_HHR:  bool     = os.getenv("HHPRED_KEEP_HHR",  "0").strip().lower() in {"1", "true", "yes"}
JOB_CONCURRENCY:  int      = max(1, int(os.getenv("HHPRED_JOB_CONCURRENCY", "1")))
RAM_LIMIT_FRAC:   float    = float(os.getenv("HHSUITE_RAM_LIMIT_FRAC", "0.4"))

console = Console(stderr=True)


# ── Database registry ─────────────────────────────────────────────────────────

def _parse_maxhits(value: str | int | None) -> int | None:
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

HHSEARCH_MAXHITS: int | None = _parse_maxhits(os.getenv("HHSEARCH_MAXHITS", "all"))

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
    "proteome": (
        "Proteome — Build HH-suite DB from a UniProt reference proteome (species picker)",
        PROTEOMES_DIR,
        "",
        Path(""),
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
    "*_a3m.ffindex", "*_hhm.ffdata", "*_hhm.ffindex",
    "*_cs219.ffdata", "*_cs219.ffindex",
]

_HIT_FIELDS = [
    "query_ensembl_id", "query_uniprot_id",
    "rank", "accession_version", "accesion", "target_accession_type",
    "description", "prob", "evalue", "pvalue",
    "score", "ss_score", "cols", "query_start", "query_end",
    "template_start", "template_end", "template_len", "identities_pct", "similarity",
    "target_uniprot_id",
]


# ── RAM helpers ───────────────────────────────────────────────────────────────

def _meminfo_mb(key: str) -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(f"{key}:"):
                return int(line.split()[1]) // 1024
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
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw and raw != "max" and raw.isdigit():
            limit = int(raw)
            if 0 < limit < (1 << 60):
                return limit // (1024 ** 2)
    except Exception:
        pass
    limit = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit is not None and 0 < limit < (1 << 60):
        return limit // (1024 ** 2)
    return None


def _cgroup_available_mb() -> int | None:
    limit_mb = _cgroup_limit_mb()
    if limit_mb is None:
        return None
    current = _read_int_file("/sys/fs/cgroup/memory.current")
    if current is not None:
        return max(0, limit_mb - current // (1024 ** 2))
    current = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if current is not None:
        return max(0, limit_mb - current // (1024 ** 2))
    return None


def _available_ram_mb() -> int:
    host = _meminfo_mb("MemAvailable")
    cgroup = _cgroup_available_mb()
    return min(host, cgroup) if cgroup is not None else host


def _system_ram_mb() -> int:
    host = _meminfo_mb("MemTotal")
    cgroup = _cgroup_limit_mb()
    return min(host, cgroup) if cgroup is not None else host


# ── RAM watchdog ──────────────────────────────────────────────────────────────

_oom_triggered  = threading.Event()
_watchdog_armed = threading.Event()
_active_procs:  list[subprocess.Popen] = []
_procs_lock     = threading.Lock()


def _ram_limit_mb() -> int:
    return int(_system_ram_mb() * min(max(RAM_LIMIT_FRAC, 0.0), 1.0))


def _ram_watchdog(poll_sec: float = 2.0) -> None:
    while True:
        time.sleep(poll_sec)
        if not _watchdog_armed.is_set() or _oom_triggered.is_set():
            continue
        with _procs_lock:
            if not _active_procs:
                continue
        if _available_ram_mb() < _ram_limit_mb():
            _oom_triggered.set()
            avail = _available_ram_mb()
            limit = _ram_limit_mb()
            print(
                f"\n[RAM watchdog] {avail:,} MB available < {limit:,} MB limit"
                " — killing all active jobs.",
                flush=True,
            )
            with _procs_lock:
                for proc in list(_active_procs):
                    try:
                        proc.kill()
                    except Exception:
                        pass


threading.Thread(target=_ram_watchdog, daemon=True, name="ram-watchdog").start()


def _check_ram(gene: str) -> None:
    if _oom_triggered.is_set():
        raise RuntimeError(
            f"[{gene}] Blocked: RAM watchdog triggered "
            f"({_available_ram_mb():,} MB available, {_ram_limit_mb():,} MB limit)."
        )


# ── Database helpers ──────────────────────────────────────────────────────────

def _find_db_prefix(db_dir: str) -> str:
    if not os.path.isdir(db_dir):
        raise FileNotFoundError(f"Database directory not found: {db_dir}")
    candidates: set[str] = set()
    for pattern in ["*_a3m.ffdata", "*_a3m.ffindex", "*_cs219.ffdata", "*_cs219.ffindex"]:
        for path in glob.glob(os.path.join(db_dir, pattern)):
            prefix = re.sub(r'_(a3m|hhm|cs219|ss|a3m_db|hhm_db)\.(ffdata|ffindex|ff)$',
                            '', os.path.basename(path))
            if prefix:
                candidates.add(os.path.join(db_dir, prefix))
    for path in glob.glob(os.path.join(db_dir, "*_a3m_db")):
        prefix = re.sub(r'_a3m_db$', '', os.path.basename(path))
        if prefix:
            candidates.add(os.path.join(db_dir, prefix))
    if not candidates:
        for path in glob.glob(os.path.join(db_dir, "*.ffdata")):
            prefix = re.sub(r'_[^_]+\.ffdata$', '', os.path.basename(path))
            if prefix:
                candidates.add(os.path.join(db_dir, prefix))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find HH-suite DB prefix in {db_dir}. "
            f"Contents: {os.listdir(db_dir)[:20]}"
        )
    return sorted(candidates, key=len)[0]


def _db_present(dest_dir: Path) -> bool:
    return all(glob.glob(str(dest_dir / p)) for p in DB_REQUIRED_PATTERNS)


# ── UniProt helpers ───────────────────────────────────────────────────────────

_HTTP_HEADERS = {"Accept": "application/json", "User-Agent": "hhpred-script/1.0"}
_UNIPROT_RE_1 = re.compile(r'^[OPQ][0-9][A-Z0-9]{3}[0-9](?:-\d+)?$', re.IGNORECASE)
_UNIPROT_RE_2 = re.compile(r'^[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:-\d+)?$', re.IGNORECASE)
_uniprot_cache: dict[str, dict] = {}


def is_uniprot_accession(value: str) -> bool:
    text = str(value or "").strip().upper()
    return bool(_UNIPROT_RE_1.match(text) or _UNIPROT_RE_2.match(text))


def fetch_uniprot_info(uniprot_id: str, timeout: int = 20) -> dict:
    base_uid = str(uniprot_id).strip().split("-")[0].upper()
    if not base_uid:
        return {}
    if base_uid in _uniprot_cache:
        return _uniprot_cache[base_uid]
    info: dict = {
        "accession": base_uid, "ensembl_id": "", "sequence": "",
        "organism": "Unknown", "reviewed": False, "gene_name": "",
    }
    if not requests:
        return info
    try:
        resp = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{base_uid}.json",
            headers=_HTTP_HEADERS, timeout=timeout,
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
    if not ensembl_id or not requests:
        return []
    ids: list[str] = []
    try:
        resp = requests.get(
            f"https://rest.ensembl.org/xrefs/id/{ensembl_id}",
            params={"content-type": "application/json"}, timeout=timeout,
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
    """Run hhblits → hhsearch for *gene* and return (gene, hhr_text, job_id)."""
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

    raw_seq = "".join(
        ln.strip() for ln in seq.strip().splitlines() if not ln.startswith(">")
    )

    fa  = os.path.join(work_dir, f"{gene}.fa")
    a3m = os.path.join(work_dir, f"{gene}.a3m")
    hhr = os.path.join(work_dir, f"{gene}.hhr")

    with open(fa, "w") as f:
        f.write(f">{gene}\n{raw_seq}\n")

    try:
        # ── Step 1: hhblits ───────────────────────────────────────────────────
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

        if status_callback:
            _emit(status_callback, gene, event="hhblits_done", job_id=job_id, elapsed_sec=time.time() - t0)
        if _oom_triggered.is_set():
            raise RuntimeError(f"[{gene}] hhblits killed by RAM watchdog.")
        if proc.returncode != 0:
            raise RuntimeError(f"[{gene}] hhblits failed (exit {proc.returncode}):\n{stderr[-2000:]}")
        if not os.path.exists(a3m) or os.path.getsize(a3m) == 0:
            raise RuntimeError(f"[{gene}] hhblits produced no/empty a3m file")

        # ── Step 2: hhsearch ──────────────────────────────────────────────────
        if status_callback:
            _emit(status_callback, gene, event="hhsearch_start", job_id=job_id, cpus=cpus)

        _check_ram(gene)
        t0 = time.time()
        hhsearch_cmd = [
            "hhsearch", "-i", a3m, "-d", pdb70, "-o", hhr,
            "-cpu", str(cpus), "-v", "1", "-e", str(HHSEARCH_EVALUE),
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

        if status_callback:
            _emit(status_callback, gene, event="hhsearch_done", job_id=job_id, elapsed_sec=time.time() - t0)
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
    def _split_accession(raw: str) -> tuple[str, str]:
        av = str(raw or "").strip()
        return av, re.sub(r"\.\d+$", "", av)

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
                    "accession_version": "", "accesion": "",
                    "description": "", "identities_pct": "", "similarity": "",
                }

    block_re = re.compile(r'\nNo (\d+)\n')
    parts = block_re.split('\n' + text)
    for i in range(1, len(parts), 2):
        rank, block = int(parts[i]), parts[i + 1]
        name_m = re.match(r'^>(\S+)\s*(.*)', block, re.MULTILINE)
        if not name_m:
            continue
        h = hits.setdefault(rank, {"rank": rank})
        av, acc = _split_accession(name_m.group(1))
        h["accession_version"] = av
        h["accesion"] = acc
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
            av, acc = _split_accession(fallback)
            h["accession_version"] = av
            h["accesion"] = acc
        elif not str(h.get("accesion") or "").strip():
            _, acc = _split_accession(str(h.get("accession_version") or ""))
            h["accesion"] = acc

    return sorted(hits.values(), key=lambda x: x["rank"])


# ── Accession classification ──────────────────────────────────────────────────

_PDB_CHAIN_RE = re.compile(r'^([0-9][A-Za-z0-9]{3})_([A-Za-z0-9]+)$')
_REFSEQ_RE    = re.compile(r'^(NP|XP|WP|YP)_', re.IGNORECASE)
_PFAM_RE      = re.compile(r'^PF\d+', re.IGNORECASE)


def _classify_and_resolve_accession(accesion: str, refseq_map) -> tuple[str, str, list[str]]:
    acc = str(accesion or "").strip()
    if not acc:
        return acc, "other", []
    pdb_m = _PDB_CHAIN_RE.match(acc)
    if pdb_m:
        return pdb_m.group(1).upper(), "pdb", []
    if _REFSEQ_RE.match(acc):
        base = re.sub(r"\.\d+$", "", acc)
        ids = refseq_map.get(base) or refseq_map.get(acc) or []
        return acc, "refseq", ids
    if _PFAM_RE.match(acc):
        return acc, "pfam", []
    if is_uniprot_accession(acc):
        return acc, "uniprot", [acc]
    return acc, "other", []


# ── RefSeq → UniProt DB ───────────────────────────────────────────────────────

class _RefSeqDB:
    def __init__(self, db_path: Path):
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)

    def get(self, key: str, default=None):
        try:
            row = self._conn.execute(
                "SELECT uniprot_ids FROM refseq WHERE accession=?", (key,)
            ).fetchone()
            if row is None:
                base = re.sub(r"\.\d+$", "", key)
                if base != key:
                    row = self._conn.execute(
                        "SELECT uniprot_ids FROM refseq WHERE accession=?", (base,)
                    ).fetchone()
        except sqlite3.Error:
            return default
        return default if row is None else row[0].split(",")

    def __len__(self):
        return self._conn.execute("SELECT COUNT(*) FROM refseq").fetchone()[0]

    def close(self):
        self._conn.close()


def _build_refseq_db(gz_path: Path, db_path: Path) -> None:
    tmp = str(db_path) + ".tmp"
    con = sqlite3.connect(tmp)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("CREATE TABLE refseq (accession TEXT PRIMARY KEY, uniprot_ids TEXT)")
    BATCH = 50_000
    batch: list[tuple[str, str]] = []
    cur_acc = ""
    cur_uniprots: list[str] = []
    cur_uniprot_set: set[str] = set()

    def flush():
        if cur_acc:
            batch.append((cur_acc, ",".join(cur_uniprots)))
            if len(batch) >= BATCH:
                con.executemany("INSERT INTO refseq VALUES (?,?)", batch)
                batch.clear()

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            tab1 = line.find("\t")
            if tab1 == -1:
                continue
            tab2 = line.find("\t", tab1 + 1)
            refseq_acc  = line[:tab1]
            uniprot_acc = line[tab1 + 1: tab2 if tab2 != -1 else len(line)].rstrip()
            if not uniprot_acc:
                continue
            if refseq_acc != cur_acc:
                flush()
                cur_acc = refseq_acc
                cur_uniprots = []
                cur_uniprot_set = set()
            if uniprot_acc not in cur_uniprot_set:
                cur_uniprot_set.add(uniprot_acc)
                cur_uniprots.append(uniprot_acc)

    flush()
    if batch:
        con.executemany("INSERT INTO refseq VALUES (?,?)", batch)
    con.execute("CREATE INDEX idx_acc ON refseq(accession)")
    con.commit()
    con.close()
    os.replace(tmp, str(db_path))


_refseq_to_uniprot = None


def _load_refseq_uniprot_map():
    global _refseq_to_uniprot
    if _refseq_to_uniprot is not None:
        return _refseq_to_uniprot

    if REFSEQ_UNIPROT_DB.exists():
        try:
            db = _RefSeqDB(REFSEQ_UNIPROT_DB)
            console.print(f"  [green]✓[/green] RefSeq→UniProt map: {len(db):,} entries (SQLite)")
            _refseq_to_uniprot = db
            return _refseq_to_uniprot
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not open SQLite cache, rebuilding: {exc}")
            REFSEQ_UNIPROT_DB.unlink(missing_ok=True)

    if REFSEQ_UNIPROT_PKL.exists():
        console.print("  [bold cyan]Migrating[/bold cyan] RefSeq→UniProt pickle → SQLite …")
        try:
            tmp = str(REFSEQ_UNIPROT_DB) + ".tmp"
            con = sqlite3.connect(tmp)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE refseq (accession TEXT PRIMARY KEY, uniprot_ids TEXT)")
            with open(REFSEQ_UNIPROT_PKL, "rb") as fh:
                pkl_map: dict = pickle.load(fh)
            con.executemany(
                "INSERT OR IGNORE INTO refseq VALUES (?,?)",
                ((k, ",".join(v)) for k, v in pkl_map.items()),
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_acc ON refseq(accession)")
            con.commit()
            con.close()
            os.replace(tmp, str(REFSEQ_UNIPROT_DB))
            REFSEQ_UNIPROT_PKL.unlink()
            console.print("  [green]✓[/green] Migration complete")
            db = _RefSeqDB(REFSEQ_UNIPROT_DB)
            _refseq_to_uniprot = db
            return _refseq_to_uniprot
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] migration failed ({exc})")
            REFSEQ_UNIPROT_DB.unlink(missing_ok=True)

    if not REFSEQ_UNIPROT_LOCAL.exists():
        console.print("  [bold cyan]Downloading RefSeq→UniProt map from NCBI…[/bold cyan]")
        try:
            import ssl
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(REFSEQ_UNIPROT_URL, context=ctx) as resp, \
                 open(REFSEQ_UNIPROT_LOCAL, "wb") as out:
                out.write(resp.read())
            console.print(f"  [green]✓[/green] Downloaded to {REFSEQ_UNIPROT_LOCAL.name}")
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not download RefSeq→UniProt map: {exc}")
            _refseq_to_uniprot = {}
            return _refseq_to_uniprot

    console.print("  [bold cyan]Building RefSeq→UniProt SQLite database…[/bold cyan]")
    try:
        _build_refseq_db(REFSEQ_UNIPROT_LOCAL, REFSEQ_UNIPROT_DB)
        REFSEQ_UNIPROT_LOCAL.unlink()
        db = _RefSeqDB(REFSEQ_UNIPROT_DB)
        console.print(f"  [green]✓[/green] RefSeq→UniProt map ready ({len(db):,} entries)")
        _refseq_to_uniprot = db
    except Exception as exc:
        console.print(f"  [yellow]Warning:[/yellow] could not build SQLite cache: {exc}")
        _refseq_to_uniprot = {}
    return _refseq_to_uniprot


# ── PDB → UniProt ─────────────────────────────────────────────────────────────

def _resolve_pdb_to_uniprot(pdb_ids: list[str]) -> dict[str, str]:
    if not pdb_ids or not requests:
        return {}
    mapping: dict[str, str] = {}
    unique = list(dict.fromkeys(p.upper() for p in pdb_ids if p))
    console.print(f"  [bold cyan]Resolving {len(unique):,} PDB IDs → UniProt via RCSB…[/bold cyan]")
    for pdb_id in unique:
        try:
            resp = requests.get(
                f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}",
                timeout=15, headers=_HTTP_HEADERS,
            )
            if resp.status_code != 200:
                continue
            for eid in resp.json().get("rcsb_entry_container_identifiers", {}).get("polymer_entity_ids", []):
                r2 = requests.get(
                    f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id.lower()}/{eid}",
                    timeout=15, headers=_HTTP_HEADERS,
                )
                if r2.status_code != 200:
                    continue
                uids = r2.json().get("rcsb_polymer_entity_container_identifiers", {}).get("uniprot_ids", [])
                if uids:
                    mapping[pdb_id] = uids[0]
                    break
        except Exception:
            pass
    console.print(f"  [green]✓[/green] Resolved {len(mapping):,} / {len(unique):,} PDB IDs")
    return mapping


# ── Checkpoint / gene loading ─────────────────────────────────────────────────

def load_genes(csv_path: Path = CILIACARTA_CSV) -> list[str]:
    genes: list[str] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            gene_id = row.get("Ensembl Gene ID", "").strip()
            if gene_id and gene_id not in SKIP_GENES:
                genes.append(gene_id)
    return genes


def load_checkpoint() -> dict:
    default: dict = {"processed": {}, "query_info": {}}
    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE) as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("processed", {})
                data.setdefault("query_info", {})
                return data
        except Exception as exc:
            corrupt = CHECKPOINT_FILE.with_suffix(f".corrupt_{int(time.time())}")
            try:
                CHECKPOINT_FILE.replace(corrupt)
            except Exception:
                pass
            console.print(f"  [yellow]Warning:[/yellow] corrupt checkpoint ({exc}); starting fresh.")
            if QUERY_INFO_JSON.exists():
                try:
                    with open(QUERY_INFO_JSON) as f:
                        default["query_info"] = json.load(f)
                except Exception:
                    pass
    return default


def save_checkpoint(data: dict) -> None:
    tmp = CHECKPOINT_FILE.with_suffix(f"{CHECKPOINT_FILE.suffix}.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, CHECKPOINT_FILE)


def fetch_sequences(ensembl_ids: list[str], checkpoint: dict) -> None:
    query_info = checkpoint.setdefault("query_info", {})
    missing = [eid for eid in ensembl_ids if eid not in query_info]
    if not missing:
        return
    console.print(f"  [bold cyan]Fetching UniProt sequences[/bold cyan] for {len(missing):,} genes …")
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_protein_info, eid): eid for eid in missing}
        with Progress(
            SpinnerColumn(), TextColumn("[bold magenta]UniProt[/bold magenta]"),
            BarColumn(bar_width=30), MofNCommaColumn(), TaskProgressColumn(),
            GenesPerSecondColumn(), TimeElapsedColumn(),
            TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
            console=console, transient=True,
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


# ── Per-gene runner ───────────────────────────────────────────────────────────

def _run_gene(
    eid: str,
    seq: str,
    query_uniprot_id: str,
    checkpoint: dict,
    lock: threading.Lock,
    refseq_map,
    status_callback=None,
) -> tuple[bool, list[dict]]:
    if not seq:
        with lock:
            checkpoint["processed"][eid] = {"status": "FAILED", "error": "No sequence"}
            save_checkpoint(checkpoint)
        if status_callback:
            status_callback({"gene": eid, "event": "failed", "error": "No sequence"})
        return False, []

    has_pfam = False
    try:
        _, hhr_text, job_id = submit_and_poll_hhpred(
            eid, seq, msa_iters=HHBLITS_ITERS, cpus=HHSUITE_CPUS,
            status_callback=status_callback,
        )
        hits = parse_hhr(hhr_text)

        for h in hits:
            h["query_ensembl_id"]  = eid
            h["query_uniprot_id"]  = query_uniprot_id
            clean_acc, kind, uniprot_ids = _classify_and_resolve_accession(
                h.get("accesion", ""), refseq_map
            )
            h["accesion"] = clean_acc
            if kind == "pdb":
                pdb_m = _PDB_CHAIN_RE.match(str(h.get("accession_version") or ""))
                if pdb_m:
                    h["accession_version"] = pdb_m.group(1).upper()
            if kind == "pfam":
                has_pfam = True
            h["target_accession_type"] = kind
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


def atomic_pickle_dump(obj, path: Path) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, str(path))


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(concurrency: int = JOB_CONCURRENCY) -> None:
    if not CILIACARTA_CSV.exists():
        print(f"Error: {CILIACARTA_CSV} not found.", file=sys.stderr)
        sys.exit(1)

    genes = load_genes()
    console.print(f"  [green]✓[/green] Loaded {len(genes):,} genes from {CILIACARTA_CSV.name}")

    checkpoint = load_checkpoint()
    fetch_sequences(genes, checkpoint)

    remaining = [
        eid for eid in genes
        if checkpoint["processed"].get(eid, {}).get("status") != "COMPLETE"
    ]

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
        return

    console.print(
        f"  [bold cyan]Processing[/bold cyan] {len(remaining)} genes "
        f"({concurrency} concurrent jobs) …"
    )

    refseq_map = _load_refseq_uniprot_map()

    status_lock  = threading.Lock()
    done_count   = 0
    failed_count = 0
    any_pfam     = False
    phase_by_gene: dict[str, str] = {}

    _phase_map = {
        "hhblits_start": "hhblits", "hhblits_done": "post-hhblits",
        "hhsearch_start": "hhsearch", "hhsearch_done": "post-hhsearch",
    }

    def on_status(payload: dict) -> None:
        nonlocal done_count, failed_count
        gene  = str(payload.get("gene", "")).strip()
        event = str(payload.get("event", ""))
        with status_lock:
            phase = _phase_map.get(event)
            if gene and phase is not None:
                phase_by_gene[gene] = phase
            if event == "complete":
                done_count += 1
                phase_by_gene.pop(gene, None)
            elif event == "failed":
                failed_count += 1
                phase_by_gene.pop(gene, None)

    def _status_text() -> str:
        with status_lock:
            n = len(phase_by_gene)
        return f"running {n:,}" if n > 0 else "idle"

    checkpoint_lock = threading.Lock()
    progress = Progress(
        SpinnerColumn(), TextColumn("[bold magenta]HH-suite[/bold magenta]"),
        BarColumn(bar_width=30), MofNCommaColumn(), TaskProgressColumn(),
        GenesPerSecondColumn(), TimeElapsedColumn(),
        TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[status]}[/dim]"),
        console=console, transient=False,
    )
    task_id = progress.add_task("hhsuite", total=len(remaining), status="queued…")
    heartbeat_stop = threading.Event()

    def _heartbeat() -> None:
        while not heartbeat_stop.wait(1.0):
            progress.update(task_id, status=_status_text())

    console.print()
    with progress:
        heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True, name="progress-heartbeat")
        heartbeat_thread.start()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    _run_gene, eid,
                    checkpoint["query_info"].get(eid, {}).get("canonical_sequence", ""),
                    checkpoint["query_info"].get(eid, {}).get("query_uniprot_id", ""),
                    checkpoint, checkpoint_lock, refseq_map, on_status,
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
                except Exception as exc:
                    on_status({"gene": eid, "event": "failed", "error": str(exc)})
                progress.advance(task_id)
                progress.update(task_id, status=_status_text())
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=2.0)

    console.print()
    console.print(Rule("[bold green]Pipeline complete[/bold green]"))
    console.print(
        f"  [green]✓[/green] done {done_count:,}"
        + (f"   [red]✗[/red] failed {failed_count:,}" if failed_count else "")
    )
    if any_pfam:
        console.print(
            "[yellow]Note:[/yellow] Some hits have Pfam accessions — "
            "these are not mapped to UniProt IDs."
        )

    # ── Build combined pkl ────────────────────────────────────────────────────
    query_info = checkpoint.get("query_info", {})
    for h in all_hits:
        qinfo = query_info.get(h.get("query_ensembl_id", ""), {})
        h.setdefault("query_gene_name", qinfo.get("gene_name", ""))
        h.setdefault("query_canonical_sequence", qinfo.get("canonical_sequence", ""))

    new_df = pd.DataFrame(all_hits) if all_hits else pd.DataFrame()

    if OUTPUT_PKL.exists():
        try:
            existing_df = pd.read_pickle(str(OUTPUT_PKL))
            if not new_df.empty and "query_ensembl_id" in existing_df.columns:
                new_eids = set(new_df["query_ensembl_id"].unique())
                existing_df = existing_df[~existing_df["query_ensembl_id"].isin(new_eids)]
            df = pd.concat([existing_df, new_df], ignore_index=True) if not new_df.empty else existing_df
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not load existing pkl ({exc})")
            df = new_df
    else:
        df = new_df

    if df.empty:
        console.print("[yellow]No hits to save.[/yellow]")
        return

    pdb_mask = (df.get("target_accession_type") == "pdb") & df["target_uniprot_id"].isna()
    pdb_ids  = list(df.loc[pdb_mask, "accesion"].dropna().unique()) if pdb_mask.any() else []
    if pdb_ids:
        pdb_uniprot = _resolve_pdb_to_uniprot(pdb_ids)
        df.loc[pdb_mask, "target_uniprot_id"] = df.loc[pdb_mask, "accesion"].map(
            lambda a: pdb_uniprot.get(str(a).upper())
        )

    ordered = [c for c in _HIT_FIELDS if c in df.columns]
    extras  = [c for c in df.columns if c not in _HIT_FIELDS]
    df = df[ordered + extras]

    atomic_pickle_dump(df, OUTPUT_PKL)
    console.print(f"  [green]✓[/green] Saved {len(df):,} rows → {OUTPUT_PKL.name}")

    for gene_pkl in RESULTS_DIR.glob("*.pkl"):
        try:
            gene_pkl.unlink()
        except Exception:
            pass
    try:
        RESULTS_DIR.rmdir()
    except OSError:
        pass


# ── Database download / build ─────────────────────────────────────────────────

def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _size_to_gb(size_bytes: int) -> float:
    return size_bytes / (1024 ** 3)


def _quota_value_to_gb(val: str) -> float:
    if not val:
        return 0.0
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)([KMGTP]?)\s*", val)
    if not m:
        return 0.0
    num  = float(m.group(1))
    unit = m.group(2)
    return num * {"": 1/(1024**3), "K": 1/(1024**2), "M": 1/1024, "G": 1, "T": 1024, "P": 1024**2}.get(unit, 0.0)


def _get_remote_size_bytes(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                return int(cl)
    except Exception as exc:
        _log(f"WARNING: could not fetch Content-Length for {url}: {exc}")
    return None


def _check_disk_quota(required_headroom_gb: int) -> None:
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
        _log("WARNING: could not parse quota output, skipping.")
        return
    headroom_gb = _quota_value_to_gb(limit_raw) - _quota_value_to_gb(used_raw)
    _log(f"Disk quota: {_quota_value_to_gb(used_raw):.2f} GB used / {_quota_value_to_gb(limit_raw):.2f} GB limit ({headroom_gb:.2f} GB free)")
    if headroom_gb < required_headroom_gb:
        _log(f"ERROR: Only {headroom_gb:.2f} GB free — need {required_headroom_gb} GB.")
        sys.exit(1)


def _download_and_extract(name: str, url: str, tarball: Path, dest_dir: Path) -> None:
    _log(f"=== {name} ===")
    subprocess.run(["wget", "-c", "--progress=bar:force", "-O", str(tarball), url], check=True)
    _log(f"Download complete: {tarball}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    extract_log = dest_dir / "extract.log"
    with open(extract_log, "a") as log_fh:
        subprocess.run(
            ["tar", "-xzvf", str(tarball), "-C", str(dest_dir), "--skip-old-files"],
            check=True, stdout=log_fh, stderr=subprocess.STDOUT,
        )
    _log("Extraction complete.")
    missing = False
    for pattern in DB_REQUIRED_PATTERNS:
        matches = glob.glob(str(dest_dir / pattern))
        if not matches:
            _log(f"  MISSING: {pattern}")
            missing = True
        else:
            for f in matches:
                _log(f"  OK: {f} ({Path(f).stat().st_size // (1024**2)} MB)")
    if not missing:
        tarball.unlink(missing_ok=True)
    else:
        _log(f"WARNING: some files missing — check {extract_log}")


def ensure_databases(template_key: str, msa_key: str) -> None:
    t_label, t_dir, t_url, t_tarball = TEMPLATE_DBS[template_key]
    m_label, m_dir, m_url, m_tarball = MSA_DBS[msa_key]
    need_template = template_key != "proteome" and not _db_present(t_dir)
    need_msa      = not _db_present(m_dir)
    if not need_template and not need_msa:
        _log("Both databases already present.")
        return
    download_jobs = []
    if need_template:
        download_jobs.append((template_key.upper(), t_url, t_tarball))
    if need_msa:
        download_jobs.append((msa_key.upper(), m_url, m_tarball))
    total_bytes = 0
    for name, url, tarball in download_jobs:
        remote = _get_remote_size_bytes(url)
        if remote is None:
            _log(f"ERROR: cannot determine size for {name}: {url}")
            sys.exit(1)
        local = tarball.stat().st_size if tarball.exists() else 0
        total_bytes += max(0, remote - local)
    _check_disk_quota(math.ceil(total_bytes / (1024**3)))
    for name, url, tarball in download_jobs:
        dest_dir = TEMPLATE_DBS[template_key][1] if name == template_key.upper() else m_dir
        _download_and_extract(name, url, tarball, dest_dir)


# ── Proteome DB builder ───────────────────────────────────────────────────────

_UNIPROT_STATS_URL  = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/reference_proteomes/STATS"
)
_UNIPROT_FASTA_BASE = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/reference_proteomes/{kingdom}/{proteome_id}/"
    "{proteome_id}_{taxid}.fasta.gz"
)
_STATS_CACHE = SCRIPT_DIR / "databases" / "uniprot_proteome_stats.tsv"


def _download_file_with_progress(url: str, dest_path: Path, *, label: str,
                                  timeout: int = 120, chunk_size: int = 1024*1024) -> None:
    import ssl as _ssl
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    existing = dest_path.stat().st_size if dest_path.exists() else 0
    req_headers: dict[str, str] = {}
    if existing > 0:
        req_headers["Range"] = f"bytes={existing}-"
    ctx = _ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = _ssl.CERT_NONE
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        supports_resume = bool(existing > 0 and getattr(resp, "status", None) == 206)
        mode = "ab" if supports_resume else "wb"
        if not supports_resume:
            existing = 0
        cl = resp.headers.get("Content-Length")
        total = (existing + int(cl)) if cl and cl.isdigit() else None
        with Progress(
            SpinnerColumn(), TextColumn(f"[bold magenta]{label}[/bold magenta]"),
            BarColumn(bar_width=30), DownloadColumn(), TransferSpeedColumn(),
            TimeElapsedColumn(), TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
            console=console, transient=False,
        ) as progress:
            task_id = progress.add_task("dl", total=total, completed=existing)
            with open(dest_path, mode) as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    progress.advance(task_id, len(chunk))


def _fetch_proteome_stats() -> list[dict[str, str]]:
    if not _STATS_CACHE.exists():
        console.print("  Fetching UniProt proteome list from FTP (one-time, ~7 MB)…")
        _download_file_with_progress(_UNIPROT_STATS_URL, _STATS_CACHE, label="UniProt STATS",
                                     timeout=60, chunk_size=256*1024)
    raw   = _STATS_CACHE.read_text(encoding="utf-8")
    rows: list[dict[str, str]] = []
    header: list[str] = []
    for line in raw.splitlines():
        line = line.rstrip()
        if not line:
            continue
        if not header:
            if line.startswith("Proteome_ID\t"):
                header = line.split("\t")
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append(dict(zip(header, parts)))
    return rows


def _proteome_kingdom(proteome_id: str, taxid: str) -> str:
    import ssl as _ssl
    ctx = _ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = _ssl.CERT_NONE
    base = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/reference_proteomes"
    for kingdom in ("Eukaryota", "Bacteria", "Archaea", "Viruses"):
        url = f"{base}/{kingdom}/{proteome_id}/{proteome_id}_{taxid.strip()}.fasta.gz"
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=10, context=ctx)
            return kingdom
        except Exception:
            continue
    return "Eukaryota"


def _count_ffindex_entries(index_path: Path) -> int:
    try:
        with open(index_path, encoding="utf-8", errors="ignore") as fh:
            return sum(1 for line in fh if line.strip())
    except Exception:
        return 0


def _run_indexed_job_with_progress(cmd: list[str], total_entries: int, index_path: Path,
                                    *, label: str, error_prefix: str,
                                    env: dict[str, str] | None = None) -> None:
    if total_entries <= 0:
        subprocess.run(cmd, check=True, env=env)
        return
    index_path.unlink(missing_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    with Progress(
        SpinnerColumn(), TextColumn(f"[bold magenta]{label}[/bold magenta]"),
        BarColumn(bar_width=30), MofNCommaColumn(), TaskProgressColumn(),
        TimeElapsedColumn(), TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
        console=console, transient=False,
    ) as progress:
        task_id = progress.add_task("job", total=total_entries)
        last = 0
        while proc.poll() is None:
            completed = min(total_entries, _count_ffindex_entries(index_path))
            if completed != last:
                progress.update(task_id, completed=completed)
                last = completed
            time.sleep(1.0)
        stdout, stderr = proc.communicate()
        progress.update(task_id, completed=min(total_entries, _count_ffindex_entries(index_path)))
    if proc.returncode != 0:
        raise RuntimeError(f"{error_prefix} (exit {proc.returncode}):\n{(stderr or stdout or '')[-2000:]}")


def _build_cs219_per_entry(
    a3m_flat: Path, a3m_idx: Path,
    cs219_flat: Path, cs219_idx: Path,
    *,
    cstranslate: str,
    cpus: int = 1,
    per_entry_timeout: int = 30,
) -> None:
    """Run cstranslate on each a3m entry individually, skipping entries that hang or fail."""
    entries: list[tuple[str, int, int]] = []
    with open(a3m_idx, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                entries.append((parts[0], int(parts[1]), int(parts[2])))

    with open(a3m_flat, "rb") as fh:
        a3m_data = fh.read()

    skipped = 0
    with open(cs219_flat, "wb") as out_flat, open(cs219_idx, "w") as out_idx:
        out_offset = 0
        env = dict(os.environ, OMP_NUM_THREADS=str(max(1, cpus)))
        with Progress(
            SpinnerColumn(), TextColumn("[bold magenta]Proteome cs219[/bold magenta]"),
            BarColumn(bar_width=30), MofNCommaColumn(), TaskProgressColumn(),
            TimeElapsedColumn(), TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
            console=console, transient=False,
        ) as progress:
            task_id = progress.add_task("cs219", total=len(entries))
            for name, offset, length in entries:
                entry_bytes = a3m_data[offset: offset + length].rstrip(b"\x00")
                try:
                    proc = subprocess.run(
                        [cstranslate, "-i", "stdin", "-o", "stdout",
                         "-I", "a3m", "-x", "0.3", "-c", "4"],
                        input=entry_bytes,
                        capture_output=True,
                        timeout=per_entry_timeout,
                        env=env,
                    )
                    cs219_bytes = proc.stdout
                except subprocess.TimeoutExpired:
                    skipped += 1
                    progress.advance(task_id)
                    continue
                if not cs219_bytes:
                    skipped += 1
                    progress.advance(task_id)
                    continue
                if not cs219_bytes.endswith(b"\x00"):
                    cs219_bytes += b"\x00"
                out_flat.write(cs219_bytes)
                out_idx.write(f"{name}\t{out_offset}\t{len(cs219_bytes)}\n")
                out_offset += len(cs219_bytes)
                progress.advance(task_id)

    if skipped:
        console.print(f"  [yellow]Warning:[/yellow] {skipped}/{len(entries)} entries skipped (timeout or empty).")
    console.print(f"  [green]✓[/green] cs219 profiles built: {len(entries) - skipped:,} entries.")


def _build_hhm_per_entry(
    a3m_flat: Path, a3m_idx: Path,
    hhm_flat: Path, hhm_idx: Path,
    *,
    cpus: int = 1,
    per_entry_timeout: int = 30,
) -> None:
    """Run hhmake on each a3m entry individually, skipping entries that hang or fail."""
    hhmake = shutil.which("hhmake")
    if not hhmake:
        raise FileNotFoundError("hhmake not found in PATH")

    # Parse ffindex: name → (offset, length)
    entries: list[tuple[str, int, int]] = []
    with open(a3m_idx, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                entries.append((parts[0], int(parts[1]), int(parts[2])))

    # Read the flat data file once
    with open(a3m_flat, "rb") as fh:
        a3m_data = fh.read()

    skipped = 0
    with open(hhm_flat, "wb") as out_flat, open(hhm_idx, "w") as out_idx:
        out_offset = 0
        with Progress(
            SpinnerColumn(), TextColumn("[bold magenta]Proteome HHM[/bold magenta]"),
            BarColumn(bar_width=30), MofNCommaColumn(), TaskProgressColumn(),
            TimeElapsedColumn(), TextColumn("[dim]eta[/dim]"), TimeRemainingColumn(),
            console=console, transient=False,
        ) as progress:
            task_id = progress.add_task("hhm", total=len(entries))
            for name, offset, length in entries:
                entry_bytes = a3m_data[offset: offset + length]
                # Strip trailing NUL bytes that ffindex appends
                entry_a3m = entry_bytes.rstrip(b"\x00")
                try:
                    proc = subprocess.run(
                        [hhmake, "-i", "stdin", "-o", "stdout", "-v", "0"],
                        input=entry_a3m,
                        capture_output=True,
                        timeout=per_entry_timeout,
                    )
                    hhm_bytes = proc.stdout
                except subprocess.TimeoutExpired:
                    skipped += 1
                    progress.advance(task_id)
                    continue
                if not hhm_bytes:
                    skipped += 1
                    progress.advance(task_id)
                    continue
                # ffindex entries are NUL-terminated
                if not hhm_bytes.endswith(b"\x00"):
                    hhm_bytes += b"\x00"
                out_flat.write(hhm_bytes)
                out_idx.write(f"{name}\t{out_offset}\t{len(hhm_bytes)}\n")
                out_offset += len(hhm_bytes)
                progress.advance(task_id)

    if skipped:
        console.print(f"  [yellow]Warning:[/yellow] {skipped}/{len(entries)} entries skipped (timeout or empty output).")
    console.print(f"  [green]✓[/green] HHM profiles built: {len(entries) - skipped:,} entries.")


def _build_proteome_db(proteome_id: str, taxid: str, species: str, kingdom: str, cpus: int) -> Path:
    safe_name = re.sub(r"[^\w]+", "_", species).strip("_")
    dest_dir  = PROTEOMES_DIR / f"{proteome_id}_{taxid}_{safe_name}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    a3m_flat  = dest_dir / f"{safe_name}_a3m.ffdata"
    a3m_idx   = dest_dir / f"{safe_name}_a3m.ffindex"
    cs219_flat = dest_dir / f"{safe_name}_cs219.ffdata"
    cs219_idx  = dest_dir / f"{safe_name}_cs219.ffindex"
    hhm_flat  = dest_dir / f"{safe_name}_hhm.ffdata"
    hhm_idx   = dest_dir / f"{safe_name}_hhm.ffindex"

    if all(p.exists() for p in [a3m_flat, a3m_idx, cs219_flat, cs219_idx, hhm_flat, hhm_idx]):
        n_a3m   = _count_ffindex_entries(a3m_idx)
        n_cs219 = _count_ffindex_entries(cs219_idx)
        n_hhm   = _count_ffindex_entries(hhm_idx)
        if n_cs219 == n_a3m and n_hhm == n_a3m:
            console.print(f"  [green]✓[/green] Proteome DB already present: {dest_dir} ({n_a3m:,} entries)")
            return dest_dir
        console.print(
            f"  [yellow]Warning:[/yellow] Proteome DB is incomplete "
            f"(a3m={n_a3m}, cs219={n_cs219}, hhm={n_hhm}) — rebuilding missing parts."
        )
        # Force rebuild of incomplete files
        if n_cs219 != n_a3m:
            cs219_flat.unlink(missing_ok=True)
            cs219_idx.unlink(missing_ok=True)
        if n_hhm != n_a3m:
            hhm_flat.unlink(missing_ok=True)
            hhm_idx.unlink(missing_ok=True)

    fasta_gz = dest_dir / f"{proteome_id}_{taxid}.fasta.gz"
    fasta    = dest_dir / f"{proteome_id}_{taxid}.fasta"
    url = _UNIPROT_FASTA_BASE.format(kingdom=kingdom, proteome_id=proteome_id, taxid=taxid)

    if not fasta.exists():
        def _gz_ok(p: Path) -> bool:
            return subprocess.run(["gzip", "-t", str(p)], capture_output=True).returncode == 0
        if fasta_gz.exists() and not _gz_ok(fasta_gz):
            console.print("  [yellow]Partial/corrupt download — restarting…[/yellow]")
            fasta_gz.unlink()
        if not fasta_gz.exists():
            console.print(f"  Downloading {species} proteome…")
            _download_file_with_progress(url, fasta_gz, label=f"Proteome FASTA ({species})", timeout=300)
        console.print("  Decompressing FASTA…")
        with gzip.open(fasta_gz, "rb") as src, open(fasta, "wb") as out:
            shutil.copyfileobj(src, out)

    if not (a3m_flat.exists() and a3m_idx.exists()):
        console.print("  Building a3m ffindex database…")
        subprocess.run(["ffindex_from_fasta", "-s", str(a3m_flat), str(a3m_idx), str(fasta)], check=True)

    if not (cs219_flat.exists() and cs219_idx.exists()):
        cstranslate = shutil.which("cstranslate")
        if cstranslate:
            console.print("  Building cs219 profiles (per-entry, 30 s timeout per protein)…")
            _build_cs219_per_entry(a3m_flat, a3m_idx, cs219_flat, cs219_idx,
                                   cstranslate=cstranslate, cpus=cpus)
        else:
            console.print("  [yellow]Warning:[/yellow] cstranslate not found — cs219 profiles skipped.")

    if not (hhm_flat.exists() and hhm_idx.exists()):
        console.print("  Building HHM profiles (per-entry, 30 s timeout per protein)…")
        _build_hhm_per_entry(a3m_flat, a3m_idx, hhm_flat, hhm_idx, cpus=cpus)

    required = [a3m_flat, a3m_idx, cs219_flat, cs219_idx, hhm_flat, hhm_idx]
    missing  = [p for p in required if not (p.exists() and p.stat().st_size > 0)]
    if missing:
        console.print(f"  [yellow]Warning:[/yellow] DB incomplete: {', '.join(p.name for p in missing)}")
    else:
        keep = {p.name for p in required}
        for child in dest_dir.iterdir():
            if child.name not in keep:
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                except Exception:
                    pass
        console.print(f"  [green]✓[/green] Proteome DB ready: {dest_dir}")
    return dest_dir


# ── Interactive prompts ───────────────────────────────────────────────────────

def _prompt_int_value(label: str, default: int, *, min_value: int | None = None,
                       max_value: int | None = None) -> int:
    bounds = []
    if min_value is not None: bounds.append(f"min {min_value}")
    if max_value is not None: bounds.append(f"max {max_value}")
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


def _prompt_float_value(label: str, default: float, *, min_value: float | None = None,
                         max_value: float | None = None) -> float:
    bounds = []
    if min_value is not None: bounds.append(f"min {min_value:g}")
    if max_value is not None: bounds.append(f"max {max_value:g}")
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
    default_text = "all" if default is None else str(default)
    while True:
        raw = input(f"  Max hits (integer or 'all') [default: {default_text}]: ").strip()
        candidate = default_text if not raw else raw
        try:
            return _parse_maxhits(candidate)
        except Exception:
            print("  Please enter a positive integer or 'all'.")


def _prompt_bool_value(label: str, default: bool) -> bool:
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


def _prompt_db_choice(label: str, options: dict[str, tuple]) -> str:
    keys = list(options.keys())
    present = {k: _db_present(options[k][1]) for k in keys}
    print(f"\n{'─'*60}")
    print(f"  Select {label}:")
    print(f"{'─'*60}")
    for i, k in enumerate(keys, 1):
        status = "[already downloaded]" if present[k] else "[needs download]"
        print(f"  {i}) {options[k][0]}  {status}")
    print(f"{'─'*60}")
    while True:
        raw = input(f"  Choice [1-{len(keys)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            chosen = keys[int(raw) - 1]
            print(f"  → {chosen}")
            return chosen
        print(f"  Please enter a number between 1 and {len(keys)}.")


def _prompt_proteome_choice() -> tuple[str, str, str, str]:
    rows   = _fetch_proteome_stats()
    id_col = "Proteome_ID"
    tx_col = "Tax_ID"
    nm_col = "Species_Name"
    print(f"\n{'─'*70}")
    print(f"  UniProt Reference Proteome — Species Picker ({len(rows):,} proteomes)")
    print(f"{'─'*70}")
    while True:
        query   = input("  Search (name / taxid, blank = list all): ").strip().lower()
        matches = [r for r in rows
                   if not query
                   or query in r.get(nm_col, "").lower()
                   or query in r.get(tx_col, "").lower()
                   or query in r.get(id_col, "").lower()]
        if not matches:
            print("  No matches found.")
            continue
        page_size, total, offset = 20, len(matches), 0
        while True:
            page = matches[offset: offset + page_size]
            print(f"\n  Showing {offset+1}–{min(offset+page_size, total)} of {total:,}:\n")
            for i, r in enumerate(page, offset + 1):
                print(f"  {i:>5}) {r.get(id_col,'?')}  taxid={r.get(tx_col,'?'):<10} {r.get(nm_col,'?')}")
            nav = []
            if offset + page_size < total: nav.append("n=next")
            if offset > 0:                 nav.append("p=prev")
            nav.extend(["s=new search", "or enter number"])
            choice = input(f"  [{', '.join(nav)}] Choice: ").strip().lower()
            if choice == "n" and offset + page_size < total:
                offset += page_size
            elif choice == "p" and offset > 0:
                offset -= page_size
            elif choice == "s":
                break
            elif choice.isdigit() and 1 <= int(choice) <= total:
                r       = matches[int(choice) - 1]
                pid     = r[id_col]
                taxid   = r[tx_col].strip()
                species = r[nm_col]
                print(f"\n  → {species} (taxid={taxid}, {pid})")
                print("  Probing FTP to determine kingdom…")
                kingdom = _proteome_kingdom(pid, taxid)
                print(f"  Kingdom: {kingdom}")
                return pid, taxid, species, kingdom
            else:
                print(f"  Please enter a number between 1 and {total}.")


# ── Preflight check ───────────────────────────────────────────────────────────

def _validate_db_dir(name: str, db_dir: Path,
                      required_suffixes: list[str]) -> tuple[bool, str]:
    if not db_dir.exists():
        return False, f"{name}: missing directory {db_dir}"
    try:
        prefix = _find_db_prefix(str(db_dir))
    except Exception as exc:
        return False, f"{name}: could not resolve DB prefix ({exc})"
    missing = [f"{prefix}_{s}" for s in required_suffixes if not Path(f"{prefix}_{s}").exists()]
    if missing:
        return False, f"{name}: {Path(prefix).name} incomplete (missing: {', '.join(Path(p).name for p in missing)})"
    return True, f"{name}: {Path(prefix).name} OK"


def run_startup_self_check(template_db_dir: Path, msa_db_dir: Path) -> bool:
    console.print("\n[bold]Setup preflight[/bold]")
    ok_all = True
    console.print("  [bold cyan]Binaries[/bold cyan]")
    for b in ["hhblits", "hhsearch", "hhfilter"]:
        path = shutil.which(b)
        if path:
            console.print(f"    [green]✓[/green] {b}: {path}")
        else:
            ok_all = False
            console.print(f"    [red]✗[/red] {b}: not found in PATH")
    for b in ["cstranslate", "ffindex_build", "ffindex_apply", "ffindex_apply_mpi", "hhmake"]:
        path = shutil.which(b)
        console.print(f"    {'[green]✓[/green]' if path else '[yellow]![/yellow]'} {b}: {path or 'not found (optional)'}")

    console.print("  [bold cyan]Databases[/bold cyan]")
    for name, db_dir, suffixes in [
        ("Template DB", template_db_dir, ["a3m.ffindex", "hhm.ffdata", "hhm.ffindex", "cs219.ffdata", "cs219.ffindex"]),
        ("MSA DB",      msa_db_dir,      ["a3m.ffdata", "a3m.ffindex"]),
    ]:
        ok, msg = _validate_db_dir(name, db_dir, suffixes)
        ok_all  = ok_all and ok
        console.print(f"    {'[green]✓[/green]' if ok else '[red]✗[/red]'} {msg}")

    console.print(f"\n{'[green]✓ Setup check passed[/green]' if ok_all else '[red]✗ Setup check found problems[/red]'}")
    return ok_all


# ── Config table ──────────────────────────────────────────────────────────────

def _print_config(template_key: str, msa_key: str) -> None:
    from rich.table import Table
    t = Table(title="Run configuration", show_header=False, box=None, padding=(0, 2))
    t.add_column("Key",   style="bold cyan", no_wrap=True)
    t.add_column("Value", style="white")
    sys_ram = _system_ram_mb()
    t.add_row("Template DB",    f"{template_key}  ({TEMPLATE_DBS[template_key][1]})")
    t.add_row("MSA DB",         f"{msa_key}  ({MSA_DBS[msa_key][1]})")
    t.add_row("hhblits iters",  str(HHBLITS_ITERS))
    t.add_row("CPUs per job",   str(HHSUITE_CPUS))
    t.add_row("Concurrency",    str(JOB_CONCURRENCY))
    t.add_row("E-value cutoff", str(HHSEARCH_EVALUE))
    t.add_row("Max hits",       "all" if HHSEARCH_MAXHITS is None else str(HHSEARCH_MAXHITS))
    t.add_row("Results dir",    str(RESULTS_DIR))
    t.add_row("Checkpoint",     str(CHECKPOINT_FILE))
    t.add_row("RAM limit",      f"{RAM_LIMIT_FRAC:.3f} ({RAM_LIMIT_FRAC*100:.1f}% of {sys_ram//1024} GB = {_ram_limit_mb()//1024} GB)")
    t.add_row("Keep tmp files", str(HHSUITE_KEEP_TMP))
    t.add_row("Keep JSON",      str(HHPRED_KEEP_JSON))
    t.add_row("Keep HHR",       str(HHPRED_KEEP_HHR))
    console.print()
    console.print(t)
    console.print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global ACTIVE_TEMPLATE_DB_DIR, ACTIVE_MSA_DB_DIR, JOB_CONCURRENCY, HHBLITS_ITERS
    global HHSUITE_CPUS, RAM_LIMIT_FRAC, HHSEARCH_EVALUE, HHSEARCH_MAXHITS
    global HHSUITE_KEEP_TMP, HHPRED_KEEP_JSON, HHPRED_KEEP_HHR

    parser = argparse.ArgumentParser(description="Run hhblits+hhsearch for all CiliaCarta genes.")
    parser.add_argument("--concurrency",    type=int,   default=None)
    parser.add_argument("--iters",          type=int,   default=None)
    parser.add_argument("--cpus",           type=int,   default=None)
    parser.add_argument("--ram-limit-frac", type=float, default=None)
    parser.add_argument("--evalue",         type=str,   default=None)
    parser.add_argument("--max-hits",       type=str,   default=None)
    parser.add_argument("--keep-tmp-files", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--keep-json",      action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--keep-hhr",       action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--template-db",    choices=list(TEMPLATE_DBS.keys()), default=None)
    parser.add_argument("--msa-db",         choices=list(MSA_DBS.keys()),      default=None)
    parser.add_argument("--check-setup",    action="store_true")
    args = parser.parse_args()

    console.print(Rule("[bold blue]HHpred Pipeline — CiliaCarta[/bold blue]"))

    if args.check_setup:
        template_key = args.template_db or "pdb70"
        msa_key      = args.msa_db or "uniref30"
        ACTIVE_TEMPLATE_DB_DIR = TEMPLATE_DBS[template_key][1]
        ACTIVE_MSA_DB_DIR      = MSA_DBS[msa_key][1]
        _print_config(template_key, msa_key)
        raise SystemExit(0 if run_startup_self_check(ACTIVE_TEMPLATE_DB_DIR, ACTIVE_MSA_DB_DIR) else 2)

    console.print("\n[bold]Step 1/4[/bold]  Runtime settings…")

    JOB_CONCURRENCY = (
        max(1, args.concurrency) if args.concurrency is not None
        else _prompt_int_value("Concurrency (genes in parallel)", JOB_CONCURRENCY, min_value=1)
    )
    max_cpus = max(1, _SYSTEM_CPUS // JOB_CONCURRENCY)

    HHBLITS_ITERS = (
        max(1, args.iters) if args.iters is not None
        else _prompt_int_value("hhblits iterations", HHBLITS_ITERS, min_value=1)
    )

    if args.cpus is not None:
        HHSUITE_CPUS = min(max(args.cpus, 1), max_cpus)
    else:
        HHSUITE_CPUS = _prompt_int_value("CPUs per job", min(HHSUITE_CPUS, max_cpus), min_value=1, max_value=max_cpus)

    if args.evalue is not None:
        try:
            v = float(args.evalue)
            HHSEARCH_EVALUE = f"{v:g}" if v > 0 else HHSEARCH_EVALUE
        except ValueError:
            pass
    else:
        HHSEARCH_EVALUE = _prompt_positive_float_str("hhsearch E-value cutoff", HHSEARCH_EVALUE)

    if args.max_hits is not None:
        try:
            HHSEARCH_MAXHITS = _parse_maxhits(args.max_hits)
        except Exception:
            pass
    else:
        HHSEARCH_MAXHITS = _prompt_max_hits(HHSEARCH_MAXHITS)

    HHSUITE_KEEP_TMP = (
        bool(args.keep_tmp_files) if args.keep_tmp_files is not None
        else _prompt_bool_value("Keep temporary files", HHSUITE_KEEP_TMP)
    )
    HHPRED_KEEP_JSON = (
        bool(args.keep_json) if args.keep_json is not None
        else _prompt_bool_value("Keep JSON output files", HHPRED_KEEP_JSON)
    )
    HHPRED_KEEP_HHR = (
        bool(args.keep_hhr) if args.keep_hhr is not None
        else _prompt_bool_value("Keep HHR output files", HHPRED_KEEP_HHR)
    )

    avail_mb = _available_ram_mb()
    sys_mb   = _system_ram_mb()
    console.print(
        f"  Available RAM: {avail_mb:,} MB ({avail_mb/1024:.1f} GB) "
        f"/ {sys_mb:,} MB ({sys_mb/1024:.1f} GB total)"
    )

    if args.ram_limit_frac is not None:
        RAM_LIMIT_FRAC = min(max(args.ram_limit_frac, 0.0), 1.0)
    else:
        safe_default = min(RAM_LIMIT_FRAC, 0.9 * avail_mb / sys_mb) if sys_mb > 0 else RAM_LIMIT_FRAC
        RAM_LIMIT_FRAC = _prompt_float_value("RAM watchdog limit (fraction)", safe_default, min_value=0.0, max_value=1.0)

    if _ram_limit_mb() > avail_mb:
        console.print(
            f"  [yellow]Warning:[/yellow] RAM limit ({_ram_limit_mb():,} MB) exceeds "
            f"current available RAM ({avail_mb:,} MB). Watchdog may trigger immediately."
        )

    console.print("\n[bold]Step 2/4[/bold]  Selecting databases…")
    template_key = args.template_db or _prompt_db_choice("template database for hhsearch", TEMPLATE_DBS)

    if template_key == "proteome":
        prot_id, taxid, species, kingdom = _prompt_proteome_choice()
        console.print(f"  Building/verifying proteome DB for [bold]{species}[/bold]…")
        proteome_db_dir = _build_proteome_db(prot_id, taxid, species, kingdom, HHSUITE_CPUS)
        TEMPLATE_DBS["proteome"] = (
            f"Proteome — {species} ({prot_id}, taxid={taxid})",
            proteome_db_dir, "", Path(""),
        )

    msa_key = args.msa_db or _prompt_db_choice("sequence database for hhblits", MSA_DBS)
    ACTIVE_TEMPLATE_DB_DIR = TEMPLATE_DBS[template_key][1]
    ACTIVE_MSA_DB_DIR      = MSA_DBS[msa_key][1]

    console.print(f"  [green]✓[/green] Template DB: {template_key}")
    console.print(f"  [green]✓[/green] MSA DB:      {msa_key}")

    _print_config(template_key, msa_key)

    ok = run_startup_self_check(ACTIVE_TEMPLATE_DB_DIR, ACTIVE_MSA_DB_DIR)
    if not ok:
        console.print("[red]Aborting due to setup check failures.[/red]")
        raise SystemExit(2)

    console.print("\n[bold]Step 3/4[/bold]  Verifying databases…")
    ensure_databases(template_key, msa_key)
    console.print("  [green]✓[/green] Databases ready.")

    _oom_triggered.clear()
    _watchdog_armed.set()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    console.print("\n[bold]Step 4/4[/bold]  Running HH-suite pipeline…")
    run_pipeline(concurrency=JOB_CONCURRENCY)


if __name__ == "__main__":
    main()
