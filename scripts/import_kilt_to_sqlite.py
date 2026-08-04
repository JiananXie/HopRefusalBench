"""Import KILT Wikipedia knowledge source into SQLite for graph traversal.

Scans kilt_knowledgesource.json and builds a lightweight index:
  - pages table: wikipedia_id, title, wikidata_qid, num_anchors,
                 line_offset (byte offset into JSONL)
  - optional anchors_reverse table: target_title -> source_title backlinks

The full text and anchors remain in the JSONL file; KiltGraph reads
them on demand via line_offset seek, so the SQLite database stays small.

Usage:
    python -m scripts.import_kilt_to_sqlite \
        --kilt-jsonl data/corpus/kilt_knowledgesource.json \
        --db-path data/kilt.db
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from urllib.parse import unquote

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def normalize_title(title: str) -> str:
    """Normalize a Wikipedia title for consistent lookup."""
    return unquote(title or "").strip().replace("_", " ").replace("%23", "#")


def create_schema(conn: sqlite3.Connection):
    """Create the KILT SQLite schema."""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=200000")
    conn.execute("PRAGMA temp_store=MEMORY")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS pages (
            wikipedia_id INTEGER PRIMARY KEY,
            title TEXT UNIQUE NOT NULL,
            wikidata_qid TEXT,
            num_anchors INTEGER DEFAULT 0,
            line_offset INTEGER NOT NULL,
            categories TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pages_title ON pages(title)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pages_title_nocase ON pages(title COLLATE NOCASE)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pages_qid ON pages(wikidata_qid)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pages_anchors ON pages(num_anchors)")

    conn.commit()


def create_backlink_schema(conn: sqlite3.Connection):
    """Create an unindexed backlink table for fast bulk loading.

    The traversal code de-duplicates source titles at read time, so avoiding a
    PRIMARY KEY here saves a large amount of write amplification on full KILT.
    """
    conn.execute("DROP INDEX IF EXISTS idx_ar_target")
    conn.execute("DROP INDEX IF EXISTS idx_ar_source")
    conn.execute("DROP TABLE IF EXISTS anchors_reverse")
    conn.execute("""
        CREATE TABLE anchors_reverse (
            target_title TEXT NOT NULL,
            source_title TEXT NOT NULL,
            anchor_text TEXT,
            paragraph_id INTEGER DEFAULT 0
        )
    """)
    conn.commit()


def create_backlink_indexes(conn: sqlite3.Connection):
    """Create lookup indexes after backlink bulk loading."""
    print("  Creating backlink indexes...")
    start = time.time()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ar_target ON anchors_reverse(target_title)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ar_source ON anchors_reverse(source_title)")
    conn.commit()
    elapsed = time.time() - start
    print(f"  Indexes created in {elapsed:.1f}s")


def _normalize_anchor(raw_anchor: dict) -> tuple[str, str, int]:
    anchor_text = raw_anchor.get("text", "") or raw_anchor.get("anchor_text", "")
    target_title = raw_anchor.get("wikipedia_title", "")
    if not target_title:
        raw_href = raw_anchor.get("href", "")
        if raw_href:
            target_title = normalize_title(raw_href)
    if "#" in target_title:
        target_title = target_title.split("#")[0].strip()
    paragraph_id = raw_anchor.get("paragraph_id", 0)
    return target_title, str(anchor_text), int(paragraph_id or 0)


def build_backlink_index(jsonl_path: str, db_path: str, batch_size: int = 100000):
    """Build target_title -> source_title backlink index from KILT anchors."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"KILT JSONL not found: {jsonl_path}")

    file_size = os.path.getsize(jsonl_path)
    print(f"Building backlink index from {jsonl_path} ({file_size / (1024**3):.1f} GB)")
    print(f"Database: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=500000")
    conn.execute("PRAGMA temp_store=MEMORY")
    create_schema(conn)
    create_backlink_schema(conn)

    batch = []
    total_edges = 0
    total_pages = 0
    start_time = time.time()

    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        if tqdm:
            pbar = tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
            )
        else:
            pbar = None

        for line in f:
            if pbar:
                pbar.update(len(line.encode("utf-8")))

            line_stripped = line.strip()
            if not line_stripped:
                continue
            try:
                doc = json.loads(line_stripped)
            except json.JSONDecodeError:
                continue

            source_title = (doc.get("wikipedia_title") or "").strip()
            if not source_title:
                continue
            total_pages += 1

            anchors = doc.get("anchors", [])
            if not isinstance(anchors, list):
                continue

            for a in anchors:
                if not isinstance(a, dict):
                    continue
                target_title, anchor_text, paragraph_id = _normalize_anchor(a)
                if not target_title or target_title.lower() == source_title.lower():
                    continue
                batch.append((target_title, source_title, anchor_text, paragraph_id))
                total_edges += 1

                if len(batch) >= batch_size:
                    conn.executemany(
                        "INSERT INTO anchors_reverse "
                        "(target_title, source_title, anchor_text, paragraph_id) "
                        "VALUES (?, ?, ?, ?)",
                        batch,
                    )
                    conn.commit()
                    batch = []

            if pbar and total_pages % 500000 == 0:
                elapsed = time.time() - start_time
                pbar.set_postfix(pages=f"{total_pages:,}", backlinks=f"{total_edges:,}")

        if pbar:
            pbar.close()

    if batch:
        conn.executemany(
            "INSERT INTO anchors_reverse "
            "(target_title, source_title, anchor_text, paragraph_id) "
            "VALUES (?, ?, ?, ?)",
            batch,
        )
        conn.commit()

    create_backlink_indexes(conn)

    cursor = conn.execute("SELECT COUNT(*) FROM anchors_reverse")
    stored_edges = cursor.fetchone()[0]
    elapsed = time.time() - start_time
    print(f"\n  Backlink index complete: {stored_edges:,} stored edges in {elapsed:.1f}s")
    print(f"  Rate: {total_pages / elapsed:,.0f} pages/s" if elapsed > 0 else "")
    conn.close()


def import_kilt(jsonl_path: str, db_path: str, batch_size: int = 50000):
    """Single-pass import of KILT knowledge source.

    Reads the JSONL, inserts page metadata (id, title, qid, anchor count,
    line offset) into SQLite. The full text/anchors are read on demand
    via line_offset seek during graph traversal.
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"KILT JSONL not found: {jsonl_path}")

    file_size = os.path.getsize(jsonl_path)
    print(f"Importing KILT from {jsonl_path} ({file_size / (1024**3):.1f} GB)")
    print(f"Output database: {db_path}")

    conn = sqlite3.connect(db_path)
    create_schema(conn)

    # Check if already imported
    cursor = conn.execute("SELECT COUNT(*) FROM pages")
    existing = cursor.fetchone()[0]
    if existing > 0:
        print(f"Database already has {existing:,} pages. Use --rebuild to reimport.")
        conn.close()
        return

    # ── Single pass: scan JSONL, insert page metadata ──
    print("\nScanning JSONL and building page index...")

    page_batch = []
    total_pages = 0
    total_anchors = 0
    offset = 0
    start_time = time.time()

    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        if tqdm:
            pbar = tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
            )
        else:
            pbar = None

        for line in f:
            line_start_offset = offset
            offset += len(line.encode("utf-8"))

            if pbar:
                pbar.update(len(line.encode("utf-8")))
                if total_pages % 500000 == 0 and total_pages > 0:
                    elapsed = time.time() - start_time
                    rate = total_pages / elapsed if elapsed > 0 else 0
                    pbar.set_postfix(
                        pages=f"{total_pages:,}",
                        anchors=f"{total_anchors:,}",
                        rate=f"{rate:,.0f} pg/s",
                    )

            line_stripped = line.strip()
            if not line_stripped:
                continue

            try:
                doc = json.loads(line_stripped)
            except json.JSONDecodeError:
                continue

            wiki_id = doc.get("wikipedia_id")
            title = doc.get("wikipedia_title", "")
            if not wiki_id or not title:
                continue

            # Extract Wikidata QID
            wikidata_qid = None
            wi = doc.get("wikidata_info")
            if isinstance(wi, dict):
                wikidata_qid = wi.get("wikidata_id")

            # Extract categories
            categories = doc.get("categories", [])
            cat_json = json.dumps(categories, ensure_ascii=False) if categories else None

            # Count anchors (we only need the count for degree filtering)
            anchors = doc.get("anchors", [])
            num_anchors = len(anchors) if isinstance(anchors, list) else 0
            total_anchors += num_anchors

            page_batch.append((
                int(wiki_id) if isinstance(wiki_id, (int, str)) else 0,
                title.strip(),
                wikidata_qid,
                num_anchors,
                line_start_offset,
                cat_json,
            ))

            total_pages += 1

            if len(page_batch) >= batch_size:
                conn.executemany(
                    "INSERT OR IGNORE INTO pages "
                    "(wikipedia_id, title, wikidata_qid, num_anchors, line_offset, categories) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    page_batch,
                )
                conn.commit()
                page_batch = []

        if pbar:
            pbar.close()

        # Insert remaining batch
        if page_batch:
            conn.executemany(
                "INSERT OR IGNORE INTO pages "
                "(wikipedia_id, title, wikidata_qid, num_anchors, line_offset, categories) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                page_batch,
            )
            conn.commit()

    elapsed = time.time() - start_time
    print(f"\n  Import complete: {total_pages:,} pages, {total_anchors:,} anchors in {elapsed:.1f}s")
    print(f"  Rate: {total_pages / elapsed:,.0f} pages/s" if elapsed > 0 else "")

    # ── Summary statistics ──
    print("\n  Computing statistics...")

    cursor = conn.execute("SELECT COUNT(*) FROM pages WHERE num_anchors > 0")
    pages_with_anchors = cursor.fetchone()[0]

    cursor = conn.execute("SELECT COUNT(*) FROM pages WHERE wikidata_qid IS NOT NULL")
    pages_with_qid = cursor.fetchone()[0]

    # Anchor count distribution (used for degree filtering in forward walks)
    print("\n  Anchor count distribution (out-degree):")
    for lo, hi in [(0, 0), (1, 3), (4, 10), (11, 50), (51, 200), (201, 500), (501, 999999)]:
        if lo == 0 and hi == 0:
            cursor = conn.execute("SELECT COUNT(*) FROM pages WHERE num_anchors = 0")
            label = "  0 (no outgoing links)"
        elif hi == 999999:
            cursor = conn.execute("SELECT COUNT(*) FROM pages WHERE num_anchors > ?", (lo,))
            label = f"  {lo}+"
        else:
            cursor = conn.execute(
                "SELECT COUNT(*) FROM pages WHERE num_anchors BETWEEN ? AND ?", (lo, hi))
            label = f"  {lo:>4}-{hi}"
        cnt = cursor.fetchone()[0]
        print(f"    {label}: {cnt:>10,}")

    # Walkable pages (good anchor count range for KG traversal)
    print(f"\n  Walkable pages by anchor count range:")
    for lo, hi in [(2, 50), (4, 50), (2, 200), (4, 200), (10, 200), (3, 500)]:
        cursor = conn.execute(
            "SELECT COUNT(*) FROM pages WHERE num_anchors BETWEEN ? AND ?",
            (lo, hi))
        cnt = cursor.fetchone()[0]
        print(f"    [{lo:>3}, {hi:>3}]: {cnt:>10,}")

    print(f"\n  Pages with Wikidata QID: {pages_with_qid:,}")
    print(f"  Pages with outgoing links: {pages_with_anchors:,}")
    print(f"  Avg anchors per page: {total_anchors / total_pages:.1f}" if total_pages else "")
    print(f"\n  Database size: {os.path.getsize(db_path) / (1024**2):.1f} MB")

    conn.close()
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(
        description="Import KILT knowledge source into SQLite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--kilt-jsonl",
        default="data/corpus/kilt_knowledgesource.json",
        help="Path to kilt_knowledgesource.json",
    )
    parser.add_argument(
        "--db-path",
        default="data/kilt.db",
        help="Output SQLite database path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200000,
        help="Number of rows per batch insert",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild database even if it already has data",
    )
    parser.add_argument(
        "--build-backlinks",
        action="store_true",
        help="Build or rebuild the anchors_reverse backlink index after page import",
    )
    args = parser.parse_args()

    if args.rebuild and os.path.exists(args.db_path):
        print(f"Removing existing database: {args.db_path}")
        os.remove(args.db_path)

    import_kilt(args.kilt_jsonl, args.db_path, args.batch_size)
    if args.build_backlinks:
        build_backlink_index(args.kilt_jsonl, args.db_path, args.batch_size)


if __name__ == "__main__":
    main()
