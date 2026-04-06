"""
hhblits2pkl.py — Build an annotated PKL from local hhblits/hhsearch results.

Pipeline:
  1. Read per-gene .json.gz result files from hhpred_results/
  2. Combine into a flat DataFrame (one row per hit)
  3. Resolve PDB accessions (pdb70 format: e.g. 2XWR_A) → UniProt IDs via RCSB
  4. Annotate query & target UniProt IDs from foldseek_2/uniprot_index.db
     (same DB built by foldseek_2/5.uniprot.py)
  5. Save hhblits_combined_results_with_info.pkl

Output columns (query side):
  query_ensembl_id, query_uniprot_id, query_gene_name, query_canonical_sequence,
  query_protein_name, query_reviewed,
  query_panthr_id, query_localization_uniprot, query_localization_ancestors,
  query_localization_go, query_domains

Output columns (target side):
  rank, accession (PDB), target_pdb_chain, target_uniprot_id, target_gene_name,
  target_ensembl_id, target_reviewed,
  description, prob, evalue, pvalue, score, ss_score, cols,
  query_start, query_end, template_start, template_end, template_len,
  identities_pct, similarity,
  target_panthr_id, target_localization_uniprot, target_localization_ancestors,
  target_localization_go, target_domains
"""

import asyncio
import gc
import gzip
import json
import os
import pickle
import re
import sqlite3
import sys
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd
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
from rich.rule import Rule

# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "hhpred_results"
QUERY_INFO_JSON = SCRIPT_DIR / "hhpred_query_proteins.json"

# Reuse the same SQLite DB built by foldseek_2/5.uniprot.py
UNIPROT_DB_FILE = Path(os.getenv(
    "HHBLITS_UNIPROT_DB",
    str(Path.home() / "foldseek_2" / "uniprot_index.db")
))

OUTPUT_FILE = SCRIPT_DIR / "hhblits_combined_results_with_info.pkl"
PROGRESS_FILE = SCRIPT_DIR / "hhblits_annotate_progress.pkl"

# SQLite batch size (hard limit 999, we use 900 for headroom)
SQLITE_PARAM_LIMIT = 900

console = Console()


# ── Step 1: Build raw DataFrame from .json.gz files ───────────────────────────

def load_hhblits_results() -> pd.DataFrame:
    """Read all per-gene .json.gz files and return a combined DataFrame."""
    if not RESULTS_DIR.exists():
        console.print(f"[red]Results directory not found:[/red] {RESULTS_DIR}")
        sys.exit(1)

    with open(QUERY_INFO_JSON) as f:
        query_info: dict = json.load(f)

    rows = []
    gz_files = sorted(RESULTS_DIR.glob("*.json.gz"))
    console.print(f"  [green]✓[/] Found [bold]{len(gz_files):,}[/] result files in {RESULTS_DIR.name}/")

    for gz_path in gz_files:
        eid = gz_path.stem.replace(".json", "")  # stem of "ENSG....json.gz" is "ENSG....json"
        # gz_path.stem strips .gz → "ENSG....json"; strip .json for ensembl id
        eid = Path(gz_path.stem).stem

        try:
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            console.print(f"  [yellow]Warning:[/yellow] could not read {gz_path.name}: {exc}")
            continue

        qinfo = query_info.get(eid, {})
        hits = data.get("hits", [])

        for hit in hits:
            # Parse PDB accession + chain from pdb70 format: "2XWR_A" or "2xwr_A"
            acc = str(hit.get("accession", "")).strip()
            pdb_id, chain_id = _split_pdb_accession(acc)

            rows.append({
                "query_ensembl_id": eid,
                "query_uniprot_id": qinfo.get("query_uniprot_id", ""),
                "query_gene_name": qinfo.get("gene_name", ""),
                "query_canonical_sequence": qinfo.get("canonical_sequence", ""),
                # hit fields
                "rank": hit.get("rank"),
                "accession": acc,
                "target_pdb_id": pdb_id,
                "target_pdb_chain": chain_id,
                "description": hit.get("description", ""),
                "prob": hit.get("prob"),
                "evalue": hit.get("evalue"),
                "pvalue": hit.get("pvalue"),
                "score": hit.get("score"),
                "ss_score": hit.get("ss_score"),
                "cols": hit.get("cols"),
                "query_start": hit.get("query_start"),
                "query_end": hit.get("query_end"),
                "template_start": hit.get("template_start"),
                "template_end": hit.get("template_end"),
                "template_len": hit.get("template_len"),
                "identities_pct": hit.get("identities_pct"),
                "similarity": hit.get("similarity"),
            })

    if not rows:
        console.print("[red]No hits found in any result file.[/red]")
        sys.exit(1)

    df = pd.DataFrame(rows)
    console.print(f"  [green]✓[/] Built DataFrame: [bold]{len(df):,}[/] rows from [bold]{df['query_ensembl_id'].nunique():,}[/] genes")
    return df


def _split_pdb_accession(acc: str):
    """Split a pdb70 accession like '2XWR_A' into (pdb_id, chain_id)."""
    if not acc:
        return "", ""
    # pdb70 format: 4-char PDB ID + underscore + chain, e.g. "2xwr_A"
    m = re.match(r'^([0-9A-Za-z]{4})_([A-Za-z0-9]+)$', acc)
    if m:
        return m.group(1).upper(), m.group(2)
    # Fallback: try splitting on underscore
    parts = acc.split("_", 1)
    if len(parts) == 2:
        return parts[0].upper(), parts[1]
    return acc.upper(), ""


# ── Step 2: Resolve PDB → UniProt via RCSB ────────────────────────────────────

# Cache: (pdb_id, chain_id) → asyncio.Task[uniprot_id | None]
_pdb_task_cache: dict = {}


async def _fetch_pdb_to_uniprot(
    session: aiohttp.ClientSession, pdb_id: str, chain_id: str
) -> str | None:
    """Return the UniProt accession for a (pdb_id, chain_id) pair, or None."""
    if not pdb_id:
        return None
    try:
        async with session.get(
            f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}"
        ) as resp:
            if resp.status != 200:
                return None
            entry_json = await resp.json()

        polymer_ids = (
            entry_json
            .get("rcsb_entry_container_identifiers", {})
            .get("polymer_entity_ids", [])
        )
        for entity_id in polymer_ids:
            async with session.get(
                f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id.lower()}/{entity_id}"
            ) as resp:
                if resp.status != 200:
                    continue
                entity_json = await resp.json()

            chains = (
                entity_json.get("entity_poly", {})
                .get("pdbx_strand_id", "")
                .split(",")
            )
            if chain_id not in chains:
                continue

            identifiers = entity_json.get("rcsb_polymer_entity_container_identifiers", {})
            uniprot_ids = identifiers.get("uniprot_ids", [])
            if uniprot_ids:
                return uniprot_ids[0]
    except Exception:
        pass
    return None


def _pdb_uniprot_task(
    session: aiohttp.ClientSession, pdb_id: str, chain_id: str
) -> asyncio.Task:
    key = (pdb_id, chain_id)
    if key not in _pdb_task_cache:
        _pdb_task_cache[key] = asyncio.ensure_future(
            _fetch_pdb_to_uniprot(session, pdb_id, chain_id)
        )
    return _pdb_task_cache[key]


async def resolve_pdb_uniprot_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'target_uniprot_id' column by resolving PDB accessions via RCSB."""
    # Collect unique (pdb_id, chain_id) pairs
    pairs = df[["target_pdb_id", "target_pdb_chain"]].drop_duplicates()
    unique_pairs = [
        (row["target_pdb_id"], row["target_pdb_chain"])
        for _, row in pairs.iterrows()
        if row["target_pdb_id"]
    ]

    console.print(f"  Resolving [bold]{len(unique_pairs):,}[/] unique PDB (id, chain) pairs → UniProt…")

    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=200, limit_per_host=20, enable_cleanup_closed=True),
        timeout=aiohttp.ClientTimeout(total=60),
    ) as session:
        # Submit all tasks
        pair_to_task = {
            pair: _pdb_uniprot_task(session, pair[0], pair[1])
            for pair in unique_pairs
        }

        results: dict[tuple, str | None] = {}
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
            task_id = progress.add_task("PDB→UniProt", total=len(unique_pairs))
            for pair, task in pair_to_task.items():
                results[pair] = await task
                progress.advance(task_id)

    # Map back to DataFrame
    df = df.copy()
    df["target_uniprot_id"] = df.apply(
        lambda r: results.get((r["target_pdb_id"], r["target_pdb_chain"]), None),
        axis=1,
    )

    resolved = df["target_uniprot_id"].notna().sum()
    console.print(f"  [green]✓[/] Resolved [bold]{resolved:,}[/] / {len(df):,} hits to UniProt IDs")
    return df


# ── Step 3: Annotate from uniprot_index.db ────────────────────────────────────

def _ensure_annotation_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add empty annotation columns if not present."""
    list_cols = [
        "query_panthr_id", "query_localization_uniprot", "query_localization_ancestors",
        "query_localization_go", "query_domains",
        "target_panthr_id", "target_localization_uniprot", "target_localization_ancestors",
        "target_localization_go", "target_domains",
    ]
    for col in list_cols:
        if col not in df.columns:
            df[col] = [[] for _ in range(len(df))]

    scalar_cols = {
        "query_protein_name": "",
        "query_reviewed": False,
        "target_gene_name": "",
        "target_ensembl_id": "",
        "target_reviewed": False,
    }
    for col, default in scalar_cols.items():
        if col not in df.columns:
            df[col] = default

    return df


def _fetch_entries_batch(accessions: list, db_file: Path):
    """Yield (batch_dict, remaining_list) from SQLite in RAM-safe chunks."""
    accessions = list(accessions)
    conn = sqlite3.connect(str(db_file))
    batch = {}
    i = 0
    while i < len(accessions):
        chunk = accessions[i: i + SQLITE_PARAM_LIMIT]
        placeholders = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT accession, reviewed, organism, data FROM entries WHERE accession IN ({placeholders})",
            chunk,
        ).fetchall()
        for acc, reviewed, organism, data in rows:
            batch[acc] = {**pickle.loads(data), "reviewed": bool(reviewed), "organism": organism}
        i += len(chunk)
    conn.close()
    if batch:
        yield batch, []


def _assign_list_column(df: pd.DataFrame, indices, col: str, value: list):
    if len(indices) > 0:
        df.loc[indices, col] = pd.Series(
            [value.copy() for _ in range(len(indices))], index=indices, dtype="object"
        )


def _extend_domains(existing_lists, starts, ends, domain_spans):
    updated = []
    for existing, start, end in zip(existing_lists, starts, ends):
        merged = existing.copy() if isinstance(existing, list) else []
        merged.extend(
            d["description"]
            for d in domain_spans
            if d.get("start") is not None and d.get("end") is not None
            and d["start"] <= end and d["end"] >= start
            and d.get("description")
        )
        updated.append(merged)
    return updated


def annotate_dataframe(df: pd.DataFrame, db_file: Path) -> pd.DataFrame:
    """Annotate query and target UniProt IDs using the local SQLite DB."""
    if not db_file.exists():
        console.print(f"[red]UniProt DB not found:[/red] {db_file}")
        console.print("[yellow]Hint:[/yellow] Run foldseek_2/5.uniprot.py first to build the database.")
        return df

    df = _ensure_annotation_columns(df)

    # Collect all unique UniProt IDs (query + target)
    query_ids = set(df["query_uniprot_id"].dropna().unique()) - {"", "nan"}
    target_ids = set(df["target_uniprot_id"].dropna().unique()) - {None, "", "nan"}
    all_ids = sorted(query_ids | target_ids)

    if not all_ids:
        console.print("  [yellow]No UniProt IDs to annotate.[/yellow]")
        return df

    # Check progress checkpoint
    done_ids: set = set()
    if PROGRESS_FILE.exists():
        try:
            done_ids = set(pd.read_pickle(PROGRESS_FILE)["uniprot_id"].tolist())
        except Exception:
            done_ids = set()

    pending = [uid for uid in all_ids if uid not in done_ids]
    console.print(
        f"  Total UniProt IDs: [bold]{len(all_ids):,}[/]  "
        f"[green]done: {len(done_ids):,}[/]  "
        f"[yellow]pending: {len(pending):,}[/]"
    )

    if not pending:
        console.print("  [green]All IDs already annotated.[/green]")
        return df

    # Build index maps: uniprot_id → list of row indices
    query_map = df[df["query_uniprot_id"].isin(query_ids)].groupby("query_uniprot_id").groups
    target_map = df[df["target_uniprot_id"].notna()].groupby("target_uniprot_id").groups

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
        task_id = progress.add_task("Annotating", total=len(pending))

        for cache, _ in _fetch_entries_batch(pending, db_file):
            for uniprot_id, info in cache.items():
                if not info:
                    continue

                panthr_list = info.get("panthr_id", [])
                loc_uniprot = info.get("localization_uniprot", [])
                loc_ancestors = info.get("localization_ancestors", [])
                loc_go = info.get("localization_go", [])
                reviewed = info.get("reviewed", False)
                raw_domains = info.get("domains", [])

                # Annotate query rows
                q_idx = query_map.get(uniprot_id, [])
                if len(q_idx) > 0:
                    df.loc[q_idx, "query_protein_name"] = info.get("protein_name", "")
                    df.loc[q_idx, "query_reviewed"] = reviewed
                    _assign_list_column(df, q_idx, "query_panthr_id", panthr_list)
                    _assign_list_column(df, q_idx, "query_localization_uniprot", loc_uniprot)
                    _assign_list_column(df, q_idx, "query_localization_ancestors", loc_ancestors)
                    _assign_list_column(df, q_idx, "query_localization_go", loc_go)
                    if raw_domains:
                        qstarts = df.loc[q_idx, "query_start"].to_numpy()
                        qends = df.loc[q_idx, "query_end"].to_numpy()
                        df.loc[q_idx, "query_domains"] = pd.Series(
                            _extend_domains(df.loc[q_idx, "query_domains"].tolist(), qstarts, qends, raw_domains),
                            index=q_idx, dtype="object",
                        )

                # Annotate target rows
                t_idx = target_map.get(uniprot_id, [])
                if len(t_idx) > 0:
                    df.loc[t_idx, "target_gene_name"] = info.get("gene_name", "")
                    df.loc[t_idx, "target_ensembl_id"] = info.get("ensembl_id", "")
                    df.loc[t_idx, "target_reviewed"] = reviewed
                    _assign_list_column(df, t_idx, "target_panthr_id", panthr_list)
                    _assign_list_column(df, t_idx, "target_localization_uniprot", loc_uniprot)
                    _assign_list_column(df, t_idx, "target_localization_ancestors", loc_ancestors)
                    _assign_list_column(df, t_idx, "target_localization_go", loc_go)
                    if raw_domains:
                        tstarts = df.loc[t_idx, "template_start"].to_numpy()
                        tends = df.loc[t_idx, "template_end"].to_numpy()
                        df.loc[t_idx, "target_domains"] = pd.Series(
                            _extend_domains(df.loc[t_idx, "target_domains"].tolist(), tstarts, tends, raw_domains),
                            index=t_idx, dtype="object",
                        )

                done_ids.add(uniprot_id)
                progress.advance(task_id)

    # Save progress checkpoint
    pd.DataFrame({"uniprot_id": sorted(done_ids)}).to_pickle(str(PROGRESS_FILE))

    return df


def atomic_pickle_dump(obj, path: Path):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, str(path))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    console.print(Rule("[bold blue]HHblits → PKL Annotation Pipeline[/bold blue]"))

    # ── Step 1: Load raw results ───────────────────────────────────────────────
    console.print("\n[bold]Step 1/3[/bold]  Loading hhblits/hhsearch result files…")
    if not QUERY_INFO_JSON.exists():
        console.print(f"[red]Query info JSON not found:[/red] {QUERY_INFO_JSON}")
        console.print("[yellow]Hint:[/yellow] Run pipeline.py first to fetch sequences and run hhblits.")
        sys.exit(1)

    # Resume from existing output if present
    if OUTPUT_FILE.exists():
        console.print(f"  [dim]Found existing output {OUTPUT_FILE.name} — resuming annotation.[/dim]")
        try:
            df = pd.read_pickle(str(OUTPUT_FILE))
            console.print(f"  [green]✓[/] Loaded [bold]{len(df):,}[/] existing rows")
            # Check if PDB resolution has been done already
            if "target_uniprot_id" not in df.columns:
                console.print("  target_uniprot_id column missing — re-resolving PDB→UniProt…")
                df = asyncio.run(resolve_pdb_uniprot_ids(df))
                atomic_pickle_dump(df, OUTPUT_FILE)
        except Exception as exc:
            console.print(f"  [yellow]Could not load existing file ({exc}), rebuilding…[/yellow]")
            df = load_hhblits_results()
    else:
        df = load_hhblits_results()

    # ── Step 2: Resolve PDB → UniProt ─────────────────────────────────────────
    if "target_uniprot_id" not in df.columns or df["target_uniprot_id"].isna().all():
        console.print("\n[bold]Step 2/3[/bold]  Resolving PDB accessions → UniProt IDs via RCSB…")
        df = asyncio.run(resolve_pdb_uniprot_ids(df))
        atomic_pickle_dump(df, OUTPUT_FILE)
        console.print(f"  [green]✓[/] Saved intermediate results → {OUTPUT_FILE.name}")
    else:
        resolved = df["target_uniprot_id"].notna().sum()
        console.print(f"\n[bold]Step 2/3[/bold]  PDB→UniProt already resolved ([bold]{resolved:,}[/] rows).")

    # ── Step 3: Annotate from UniProt SQLite DB ────────────────────────────────
    console.print(f"\n[bold]Step 3/3[/bold]  Annotating from UniProt DB: [dim]{UNIPROT_DB_FILE}[/dim]…")
    df = annotate_dataframe(df, UNIPROT_DB_FILE)

    # ── Save final result ──────────────────────────────────────────────────────
    console.print(f"\n  Saving [bold]{OUTPUT_FILE.name}[/bold]…")
    atomic_pickle_dump(df, OUTPUT_FILE)
    console.print(f"  [green]✓[/] [bold]{OUTPUT_FILE}[/]")
    console.print(f"  Shape: [bold]{df.shape}[/]  columns: {list(df.columns)}")
    console.print(Rule("[bold green]Complete![/bold green]"))


if __name__ == "__main__":
    main()
