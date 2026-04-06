"""
1.run_hhblits.py — Run hhblits + hhsearch for all CiliaCarta genes.

Reads genes from CiliaCarta.csv, fetches sequences from UniProt,
runs hhblits (MSA) + hhsearch (PDB70) for each gene, and stores:

    hhpred_results/<ENSG>.json.gz   — hit list (parsed .hhr)
    hhpred_results/<ENSG>.csv       — same hits as CSV
    hhpred_results/<job_id>.hhr     — raw hhsearch output
    hhpred_query_proteins.json      — query sequence / UniProt metadata
    hhpred_checkpoint.json          — progress checkpoint (resume-safe)

Run:
    python 1.run_hhblits.py
    python 1.run_hhblits.py --concurrency 4   # parallel genes
    python 1.run_hhblits.py --iters 3          # deeper MSA (default is 1)

Outputs used by the next step:
    → 2.hhblits2pkl.py
"""

import argparse
import csv
import glob
import glob as _glob
import gzip
import json
import math
import os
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

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

# ── Configuration ─────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent

CILIACARTA_CSV: Path = SCRIPT_DIR / "CiliaCarta.csv"
SKIP_GENES: set[str] = {"ENSG00000161574"}

UNIREF30_DIR: Path = Path(os.getenv("HHSUITE_UNIREF30_DIR",
                                     str(SCRIPT_DIR / "databases" / "UniRef30")))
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

_SYSTEM_CPUS: int = os.cpu_count() or 1

def _total_ram_mb() -> int:
    with open("/proc/meminfo") as _f:
        for _line in _f:
            if _line.startswith("MemTotal:"):
                return int(_line.split()[1]) // 1024
    return 0

_SYSTEM_RAM_MB: int = _total_ram_mb()

HHBLITS_ITERS: int = int(os.getenv("HHBLITS_ITERS", "1"))
HHSUITE_CPUS: int = min(int(os.getenv("HHSUITE_CPUS", "4")), _SYSTEM_CPUS)
HHSEARCH_EVALUE: str = os.getenv("HHSEARCH_EVALUE", "1")
HHSEARCH_MAXHITS: int = int(os.getenv("HHSEARCH_MAXHITS", "500"))
HHSUITE_TMPDIR: str = os.getenv("HHSUITE_TMPDIR", "")
HHSUITE_KEEP_TMP: bool = os.getenv("HHSUITE_KEEP_TMP", "0").strip().lower() in {"1", "true", "yes"}
JOB_CONCURRENCY: int = max(1, int(os.getenv("HHPRED_JOB_CONCURRENCY", "2")))
RAM_LIMIT_PCT: float = float(os.getenv("HHSUITE_RAM_LIMIT_PCT", "40"))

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
    pct = min(max(RAM_LIMIT_PCT, 0.0), 100.0)
    return int(_SYSTEM_RAM_MB * pct / 100)


def _available_ram_mb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


_RAM_LIMIT_MB: int = _compute_ram_limit_mb()
_oom_triggered = threading.Event()
_active_procs: list[subprocess.Popen] = []
_procs_lock = threading.Lock()


def _ram_watchdog(poll_sec: float = 2.0) -> None:
    while True:
        time.sleep(poll_sec)
        if _available_ram_mb() < _RAM_LIMIT_MB and not _oom_triggered.is_set():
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

        # Step 2: hhsearch — search PDB70
        if status_callback:
            _emit(status_callback, gene, event="hhsearch_start", job_id=job_id, cpus=cpus)

        _check_ram(gene)
        t0 = time.time()
        proc = subprocess.Popen(
            ["hhsearch", "-i", a3m, "-d", pdb70, "-o", hhr,
             "-cpu", str(cpus), "-v", "1",
             "-e", str(HHSEARCH_EVALUE),
             "-Z", str(HHSEARCH_MAXHITS),
             "-B", str(HHSEARCH_MAXHITS)],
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
        r'^\s*(\d+)\s(.{30})\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)'
        r'\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\((\d+)\)'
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
                    "accession": "", "description": "", "identities_pct": "", "similarity": "",
                }

    block_re = re.compile(r'\nNo (\d+)\n')
    parts = block_re.split('\n' + text)
    for i in range(1, len(parts), 2):
        rank, block = int(parts[i]), parts[i + 1]
        name_m = re.match(r'^>(\S+)\s*(.*)', block, re.MULTILINE)
        if not name_m:
            continue
        h = hits.setdefault(rank, {"rank": rank})
        h["accession"]   = name_m.group(1)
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
        if not str(h.get("accession") or "").strip():
            h["accession"] = _fallback_accession(h.get("name_short"))

    return sorted(hits.values(), key=lambda x: x["rank"])


# ── Pipeline ──────────────────────────────────────────────────────────────────

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
console = Console()

_HIT_FIELDS = [
    "rank", "accession", "description", "prob", "evalue", "pvalue",
    "score", "ss_score", "cols", "query_start", "query_end",
    "template_start", "template_end", "template_len", "identities_pct", "similarity",
]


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

    console.print(f"[bold cyan]Fetching UniProt sequences[/bold cyan] for {len(missing)} genes …")
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_protein_info, eid): eid for eid in missing}
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("UniProt", total=len(missing))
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
    checkpoint: dict,
    lock: threading.Lock,
    status_callback=None,
) -> None:
    if not seq:
        with lock:
            checkpoint["processed"][eid] = {"status": "FAILED", "error": "No sequence"}
            save_checkpoint(checkpoint)
        if status_callback:
            status_callback({"gene": eid, "event": "failed", "error": "No sequence"})
        return

    try:
        _, hhr_text, job_id = submit_and_poll_hhpred(eid, seq, status_callback=status_callback)
        hits = parse_hhr(hhr_text)

        (RESULTS_DIR / f"{job_id}.hhr").write_text(hhr_text)

        with gzip.open(RESULTS_DIR / f"{eid}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"ensembl_id": eid, "hits": hits}, f)

        with open(RESULTS_DIR / f"{eid}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_HIT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(hits)

        with lock:
            checkpoint["processed"][eid] = {"status": "COMPLETE", "job_id": job_id}
            save_checkpoint(checkpoint)

        if status_callback:
            status_callback({"gene": eid, "event": "complete", "job_id": job_id, "hits": len(hits)})

    except Exception as exc:
        with lock:
            checkpoint["processed"][eid] = {"status": "FAILED", "error": str(exc)}
            save_checkpoint(checkpoint)
        if status_callback:
            status_callback({"gene": eid, "event": "failed", "error": str(exc)})


def run_pipeline(concurrency: int = JOB_CONCURRENCY) -> None:
    if not CILIACARTA_CSV.exists():
        print(f"Error: {CILIACARTA_CSV} not found.", file=sys.stderr)
        sys.exit(1)

    genes = load_genes()
    console.print(f"Loaded [bold]{len(genes)}[/bold] genes from {CILIACARTA_CSV.name}")

    checkpoint = load_checkpoint()
    fetch_sequences(genes, checkpoint)

    remaining = [
        eid for eid in genes
        if checkpoint["processed"].get(eid, {}).get("status") != "COMPLETE"
    ]

    if not remaining:
        console.print("[green]All genes already processed.[/green]")
        return

    console.print(
        f"[bold cyan]Processing[/bold cyan] {len(remaining)} genes "
        f"([bold]{concurrency}[/bold] concurrent jobs) …"
    )

    status_lock = threading.Lock()
    done_count = 0
    failed_count = 0

    def on_status(payload: dict) -> None:
        nonlocal done_count, failed_count
        event = str(payload.get("event", "status"))
        with status_lock:
            if event in {"done", "complete"}:
                done_count += 1
            elif event == "failed":
                failed_count += 1

    checkpoint_lock = threading.Lock()
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task_id = progress.add_task("HH-suite", total=len(remaining))
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    _run_gene,
                    eid,
                    checkpoint["query_info"].get(eid, {}).get("canonical_sequence", ""),
                    checkpoint,
                    checkpoint_lock,
                    on_status,
                ): eid
                for eid in remaining
            }

            for future in as_completed(futures):
                eid = futures[future]
                try:
                    future.result()
                except Exception as exc:  # safety net
                    on_status({"gene": eid, "event": "failed", "error": str(exc)})
                progress.advance(task_id)
                with status_lock:
                    progress.update(
                        task_id,
                        description=(
                            f"HH-suite  [green]done:{done_count}[/green]"
                            f"  [red]failed:{failed_count}[/red]"
                        ),
                    )

    console.print("[bold green]Pipeline finished.[/bold green]")
    if failed_count:
        console.print(f"[yellow]Completed:[/yellow] {done_count}  [red]Failed:[/red] {failed_count}")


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
    t.add_row("Max hits",       str(HHSEARCH_MAXHITS))
    t.add_row("Results dir",    str(RESULTS_DIR))
    t.add_row("Checkpoint",     str(CHECKPOINT_FILE))
    t.add_row("RAM limit",      f"{RAM_LIMIT_PCT:.0f}% of total ({_RAM_LIMIT_MB} MB / {_SYSTEM_RAM_MB} MB)")
    t.add_row("Keep tmp files", str(HHSUITE_KEEP_TMP))

    console.print()
    console.print(t)
    console.print()


def main():
    global ACTIVE_TEMPLATE_DB_DIR, ACTIVE_MSA_DB_DIR, JOB_CONCURRENCY, HHBLITS_ITERS
    global HHSUITE_CPUS, RAM_LIMIT_PCT, _RAM_LIMIT_MB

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
        "--ram-limit-pct", type=float, default=None,
        help=f"RAM watchdog threshold as %% of total RAM (default: {RAM_LIMIT_PCT:.0f}, range: 0-100)",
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

    if args.cpus is not None:
        clamped = min(args.cpus, _SYSTEM_CPUS)
        if clamped != args.cpus:
            print(f"Warning: --cpus {args.cpus} exceeds system CPUs ({_SYSTEM_CPUS}), clamped to {clamped}.")
        HHSUITE_CPUS = clamped

    if args.ram_limit_pct is not None:
        clamped = min(max(args.ram_limit_pct, 0.0), 100.0)
        if clamped != args.ram_limit_pct:
            print(f"Warning: --ram-limit-pct {args.ram_limit_pct} out of range, clamped to {clamped:.0f}%.")
        RAM_LIMIT_PCT = clamped
        _RAM_LIMIT_MB = _compute_ram_limit_mb()

    # ── Interactive DB selection (if not specified on CLI) ─────────────────────
    template_key = args.template_db or _prompt_db_choice("template database for hhsearch", TEMPLATE_DBS)
    msa_key      = args.msa_db      or _prompt_db_choice("sequence database for hhblits", MSA_DBS)

    # ── Wire chosen DBs into module globals so runner picks them up ────────────
    ACTIVE_TEMPLATE_DB_DIR = TEMPLATE_DBS[template_key][1]
    ACTIVE_MSA_DB_DIR      = MSA_DBS[msa_key][1]

    if args.concurrency is not None:
        os.environ["HHPRED_JOB_CONCURRENCY"] = str(args.concurrency)
        JOB_CONCURRENCY = args.concurrency

    if args.iters is not None:
        os.environ["HHBLITS_ITERS"] = str(args.iters)
        HHBLITS_ITERS = args.iters

    _print_config(template_key, msa_key)
    ensure_databases(template_key, msa_key)
    run_pipeline()


if __name__ == "__main__":
    main()
