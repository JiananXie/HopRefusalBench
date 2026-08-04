"""KILT Wikipedia graph for traversal using SQLite index + JSONL seek.

Provides graph navigation over the KILT Wikipedia hyperlink graph.

Nodes are Wikipedia page titles (not QIDs).  Edges are hyperlinks
(anchor text).  The full article text is retrieved on demand from the
original JSONL file via a byte-offset index stored in SQLite.

Forward walks follow outgoing anchors. Backward walks use an optional
anchors_reverse SQLite index that maps target_title to source_title.
"""

import json
import os
import re
import sqlite3
from typing import Dict, List, Optional
from urllib.parse import unquote

_DISAMBIG_RE = re.compile(
    r"^.{0,50}(?:may refer to|can refer to|usually refers to|refers to|primarily refers to)\s*:",
    re.IGNORECASE,
)

from . import config


class KiltGraph:
    """Wikipedia link graph backed by a SQLite metadata index and JSONL corpus.

    The SQLite database (created by scripts/import_kilt_to_sqlite.py) stores
    page metadata and line offsets.  Full text and anchor lists are read
    from the original kilt_knowledgesource.json on demand.
    """

    # Maximum number of pages to keep in the LRU text cache
    _CACHE_SIZE = 2048

    def __init__(
        self,
        db_path: str = "",
        jsonl_path: str = "",
        min_out_degree: int = 0,
        max_out_degree: Optional[int] = None,
    ):
        if not db_path:
            db_path = getattr(config, "KILT_DB_PATH", "data/kilt.db")
        if not jsonl_path:
            jsonl_path = getattr(config, "KILT_JSONL_PATH", "data/corpus/kilt_knowledgesource.json")

        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.min_out_degree = min_out_degree
        self.max_out_degree = max_out_degree

        self._conn: Optional[sqlite3.Connection] = None
        self._jsonl_file = None

        # Simple dict-based LRU for page content
        self._page_cache: Dict[str, dict] = {}
        self._cache_order: List[str] = []

        # Validate
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"KILT database not found at {db_path}. "
                "Run: python -m scripts.import_kilt_to_sqlite"
            )

    # ── SQLite connection ──

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.execute("PRAGMA cache_size=50000")
            self._conn.execute("PRAGMA temp_store=MEMORY")
        return self._conn

    # ── JSONL seek ──

    def _open_jsonl(self):
        if self._jsonl_file is None:
            if not os.path.exists(self.jsonl_path):
                raise FileNotFoundError(
                    f"KILT JSONL not found at {self.jsonl_path}"
                )
            self._jsonl_file = open(self.jsonl_path, "r", encoding="utf-8", errors="ignore")

    def _read_doc_at_offset(self, offset: int) -> dict:
        """Read and parse a single JSONL document at the given byte offset."""
        self._open_jsonl()
        self._jsonl_file.seek(offset)
        line = self._jsonl_file.readline()
        if not line:
            return {}
        try:
            return json.loads(line.strip())
        except json.JSONDecodeError:
            return {}

    # ── Cache management ──

    def _cache_put(self, title: str, doc: dict):
        """Add a document to the LRU cache, evicting old entries if needed."""
        if title in self._page_cache:
            self._cache_order.remove(title)
            self._cache_order.append(title)
            self._page_cache[title] = doc
            return

        if len(self._page_cache) >= self._CACHE_SIZE:
            oldest = self._cache_order.pop(0)
            del self._page_cache[oldest]

        self._page_cache[title] = doc
        self._cache_order.append(title)

    def _cache_get(self, title: str) -> Optional[dict]:
        """Get a document from the cache, updating LRU order."""
        if title in self._page_cache:
            self._cache_order.remove(title)
            self._cache_order.append(title)
            return self._page_cache[title]
        return None

    # ── Page lookup ──

    def get_page_by_title(self, title: str) -> Optional[dict]:
        """Get full page data by title.

        Returns dict with keys: wikipedia_id, title, wikidata_qid,
        num_anchors, text (list of str), anchors (list of dict).
        Returns None if not found.
        """
        cached = self._cache_get(title)
        if cached is not None:
            return cached

        cursor = self.conn.execute(
            "SELECT wikipedia_id, title, wikidata_qid, num_anchors, line_offset "
            "FROM pages WHERE title = ?",
            (title,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        wiki_id, db_title, qid, n_anc, offset = row

        doc = self._read_doc_at_offset(offset)
        if not doc:
            return None

        result = {
            "wikipedia_id": wiki_id,
            "title": db_title,
            "wikidata_qid": qid,
            "num_anchors": n_anc,
            "text": doc.get("text", []),
            "anchors": self._normalize_anchors(doc.get("anchors", [])),
            "categories": doc.get("categories", []),
        }

        self._cache_put(title, result)
        return result

    def get_page_metadata(self, title: str, case_insensitive: bool = False) -> Optional[dict]:
        """Get page metadata without loading full text/anchors (lightweight).

        Args:
            title: Wikipedia page title
            case_insensitive: If True, use COLLATE NOCASE for matching
        """
        if case_insensitive:
            cursor = self.conn.execute(
                "SELECT wikipedia_id, title, wikidata_qid, num_anchors "
                "FROM pages WHERE title = ? COLLATE NOCASE",
                (title,),
            )
        else:
            cursor = self.conn.execute(
                "SELECT wikipedia_id, title, wikidata_qid, num_anchors "
                "FROM pages WHERE title = ?",
                (title,),
            )
        row = cursor.fetchone()
        if not row:
            return None
        return {
            "wikipedia_id": row[0],
            "title": row[1],
            "wikidata_qid": row[2],
            "num_anchors": row[3],
        }

    def get_page_by_qid(self, qid: str) -> Optional[dict]:
        """Get full page data by Wikidata QID.

        Useful for linking seed entities (identified by QID) to Wikipedia pages.
        """
        cursor = self.conn.execute(
            "SELECT title FROM pages WHERE wikidata_qid = ? LIMIT 1",
            (qid,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self.get_page_by_title(row[0])

    def get_page_by_id(self, wiki_id: int) -> Optional[dict]:
        """Get full page data by Wikipedia ID."""
        cursor = self.conn.execute(
            "SELECT title FROM pages WHERE wikipedia_id = ? LIMIT 1",
            (wiki_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self.get_page_by_title(row[0])

    def search_pages_by_title(self, query: str, limit: int = 10,
                              mode: str = "contains") -> List[dict]:
        """Search pages by title (case-insensitive).

        Args:
            query: Search string
            limit: Max results
            mode: "contains" for %query% (slow), "prefix" for query% (faster).
                  Use "prefix" when possible.

        Returns list of metadata dicts (no full text).
        """
        # Use a timeout to prevent slow LIKE queries from blocking the pipeline.
        # The title index exists but SQLite won't use it for LIKE with
        # non-ASCII or case-insensitive patterns.
        if mode == "prefix":
            pattern = f"{query}%"
        else:
            pattern = f"%{query}%"

        try:
            cursor = self.conn.execute(
                "SELECT wikipedia_id, title, wikidata_qid, num_anchors "
                "FROM pages WHERE title LIKE ? LIMIT ?",
                (pattern, limit),
            )
            results = []
            for row in cursor:
                results.append({
                    "wikipedia_id": row[0],
                    "title": row[1],
                    "wikidata_qid": row[2],
                    "num_anchors": row[3],
                })
            return results
        except Exception:
            return []

    def search_pages_by_prefix(self, query: str, limit: int = 10) -> List[dict]:
        """Fast prefix search using an in-memory title index.

        This is much faster than search_pages_by_title for large databases
        because it uses a pre-built lowercase title set for O(1) lookups
        and only hits SQLite for the final metadata fetch.
        """
        if not hasattr(self, '_title_prefix_index'):
            # Build prefix index on first call: map first 3 chars lower -> titles
            self._title_prefix_index = {}
            cursor = self.conn.execute("SELECT title FROM pages")
            for row in cursor:
                title = row[0]
                key = title[:3].lower()
                if key not in self._title_prefix_index:
                    self._title_prefix_index[key] = []
                if len(self._title_prefix_index[key]) < 500:  # cap per bucket
                    self._title_prefix_index[key].append(title)

        query_lower = query.lower()
        key = query_lower[:3]
        candidates = self._title_prefix_index.get(key, [])

        # Filter candidates that start with query
        matches = []
        for title in candidates:
            if title.lower().startswith(query_lower):
                matches.append(title)
            if len(matches) >= limit:
                break

        # Fetch metadata for matches
        results = []
        for title in matches:
            meta = self.get_page_metadata(title)
            if meta:
                results.append(meta)
        return results

    # ── Anchor filtering ──

    # Section headings that mark the end of substantive article content.
    # Anchors after these sections are typically loose "See also" links,
    # references, or external links — not meaningful semantic connections.
    _CUTOFF_PATTERNS = [
        "see also",
        "references",
        "external links",
        "further reading",
        "bibliography",
        "notes",
        "参考资料",
        "外部链接",
    ]

    @staticmethod
    def find_body_cutoff(text_paragraphs: list) -> int:
        """Find the paragraph index where substantive content ends.

        Scans for section headings like 'See also', 'References', etc.
        Returns the index of the first non-body paragraph, or len(text_paragraphs)
        if no cutoff is found (entire article is body).
        """
        for i, para in enumerate(text_paragraphs):
            if not isinstance(para, str):
                continue
            # KILT uses "Section::::Name." format for section headings
            # e.g. "Section::::See also.\n" or "Section::::External links.\n"
            para_lower = para.strip().lower()
            # Match KILT section markers
            if para_lower.startswith("section::::"):
                section_name = para_lower[len("section::::"):].rstrip(".\n")
                for pattern in KiltGraph._CUTOFF_PATTERNS:
                    if pattern in section_name:
                        return i
            # Also match plain text section headings (short paragraphs with the keyword)
            if len(para) < 200:
                for pattern in KiltGraph._CUTOFF_PATTERNS:
                    if pattern in para_lower and len(para.strip()) < 100:
                        return i
        return len(text_paragraphs)

    def get_body_anchors(self, title: str) -> List[Dict]:
        """Get anchors from the body of the article only.

        Filters out anchors that appear in 'See also', 'References',
        'External links', etc. sections.  These are loosely related links
        that would produce weak semantic connections in multi-hop walks.
        """
        page = self.get_page_by_title(title)
        if not page:
            return []

        all_anchors = page.get("anchors", [])
        text_paragraphs = page.get("text", [])

        if not all_anchors or not text_paragraphs:
            return all_anchors

        # Find the cutoff paragraph
        cutoff = self.find_body_cutoff(text_paragraphs)

        if cutoff >= len(text_paragraphs):
            # No cutoff found — entire article is body
            return all_anchors

        # Filter anchors: keep only those in body paragraphs (before cutoff)
        body_anchors = []
        for a in all_anchors:
            if not isinstance(a, dict):
                continue
            para_id = a.get("paragraph_id", 0)
            if para_id < cutoff:
                body_anchors.append(a)

        return body_anchors

    def get_effective_anchor_count(self, title: str) -> int:
        """Get the number of body anchors (after filtering See also etc.).

        This is more accurate than num_anchors for degree filtering
        during traversal, because it excludes noise links.
        """
        body_anchors = self.get_body_anchors(title)
        # Count unique target titles
        seen = set()
        count = 0
        for a in body_anchors:
            target = a.get("target_title", "")
            if target and target not in seen:
                seen.add(target)
                count += 1
        return count

    # ── Graph traversal ──

    def get_out_neighbors(
        self,
        title: str,
        min_degree: int = 0,
        max_degree: Optional[int] = None,
        filter_body: bool = True,
        max_paragraph_id: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Get outgoing neighbors (pages linked from this page).

        Args:
            title: Wikipedia page title
            min_degree: Minimum num_anchors for target pages
            max_degree: Maximum num_anchors for target pages
            filter_body: If True, only return anchors from body text
                (excluding See also, References, etc.)

        Returns list of dicts with keys: title, anchor_text, degree.
        """
        page = self.get_page_by_title(title)
        if not page:
            return []

        if filter_body:
            anchors = self.get_body_anchors(title)
        else:
            anchors = page.get("anchors", [])

        seen_targets = set()
        neighbors = []

        for a in anchors:
            para_id = a.get("paragraph_id", 0)
            try:
                para_id_int = int(para_id or 0)
            except Exception:
                para_id_int = 0
            if max_paragraph_id is not None and para_id_int > max_paragraph_id:
                continue

            target = a.get("target_title", "")
            if not target or target in seen_targets:
                continue

            # Skip disambiguation pages
            if "(disambiguation)" in target.lower():
                continue

            # Skip self-references
            if target.lower() == title.lower():
                continue

            seen_targets.add(target)

            # Look up target degree from SQLite (lightweight, no full doc)
            meta = self.get_page_metadata(target)
            if not meta:
                continue

            degree = meta["num_anchors"]

            # Degree filtering on raw anchor count
            if degree < min_degree:
                continue
            if max_degree is not None and degree > max_degree:
                continue

            neighbors.append({
                "title": target,
                "anchor_text": a.get("anchor_text", ""),
                "paragraph_id": para_id_int,
                "degree": degree,
            })

        return neighbors

    def get_in_neighbors(
        self,
        title: str,
        min_degree: int = 0,
        max_degree: Optional[int] = None,
        filter_body: bool = True,
        limit: int = 1000,
        max_paragraph_id: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Get incoming neighbors (pages that link to this page).

        Requires the anchors_reverse table built by:
            python -m scripts.import_kilt_to_sqlite --build-backlinks
        """
        if not self.has_backlink_index():
            raise RuntimeError(
                "KILT backlink index is missing. Build it with: "
                "python -m scripts.import_kilt_to_sqlite --build-backlinks"
            )

        seen_sources = set()
        neighbors = []

        # Avoid letting SQL ordering expose only the smallest backlink sources
        # for high-in-degree pages. Pull a small slate from degree buckets, then
        # let the walker do final diverse preselection.
        max_bound = max_degree if max_degree is not None else 10**9
        ranges = [
            (min_degree, min(30, max_bound)),
            (max(min_degree, 31), min(80, max_bound)),
            (max(min_degree, 81), max_bound),
        ]
        per_bucket = max(50, limit // max(1, len([r for r in ranges if r[0] <= r[1]])))

        for lo, hi in ranges:
            if lo > hi:
                continue
            cursor = self.conn.execute(
                """
                SELECT ar.source_title, ar.anchor_text, ar.paragraph_id, p.num_anchors
                FROM anchors_reverse ar
                JOIN pages p ON p.title = ar.source_title
                WHERE ar.target_title = ?
                  AND p.num_anchors >= ?
                  AND p.num_anchors <= ?
                ORDER BY ar.paragraph_id ASC, p.num_anchors ASC
                LIMIT ?
                """,
                (title, lo, hi, per_bucket),
            )

            for source_title, anchor_text, paragraph_id, degree in cursor:
                try:
                    paragraph_id_int = int(paragraph_id or 0)
                except Exception:
                    paragraph_id_int = 0
                if max_paragraph_id is not None and paragraph_id_int > max_paragraph_id:
                    continue
                if not source_title or source_title in seen_sources:
                    continue
                if "(disambiguation)" in source_title.lower():
                    continue
                if source_title.lower() == title.lower():
                    continue
                if filter_body and not self._anchor_is_in_body(source_title, paragraph_id):
                    continue

                seen_sources.add(source_title)
                neighbors.append({
                    "title": source_title,
                    "anchor_text": anchor_text or "",
                    "paragraph_id": paragraph_id_int,
                    "degree": degree,
                })
                if len(neighbors) >= limit:
                    return neighbors

        return neighbors

    def has_backlink_index(self) -> bool:
        """Return True if the optional reverse-anchor index exists and is non-empty."""
        try:
            cursor = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='anchors_reverse'"
            )
            if not cursor.fetchone():
                return False
            cursor = self.conn.execute("SELECT 1 FROM anchors_reverse LIMIT 1")
            return cursor.fetchone() is not None
        except sqlite3.Error:
            return False

    def _anchor_is_in_body(self, source_title: str, paragraph_id: int) -> bool:
        page = self.get_page_by_title(source_title)
        if not page:
            return False
        text_paragraphs = page.get("text", [])
        if not text_paragraphs:
            return True
        cutoff = self.find_body_cutoff(text_paragraphs)
        return int(paragraph_id or 0) < cutoff

    def get_degree(self, title: str) -> int:
        """Get out-degree (num_anchors) of a page."""
        meta = self.get_page_metadata(title)
        if not meta:
            return 0
        return meta["num_anchors"]

    def get_entity_label(self, title: str) -> str:
        """Get human-readable label for a page. For Wikipedia, the title IS the label."""
        return title

    def is_disambiguation_page(self, title: str) -> bool:
        """Check if a page is a disambiguation page (no real content)."""
        if "(disambiguation)" in title.lower():
            return True
        desc = self.get_description(title, max_length=80)
        return bool(_DISAMBIG_RE.match(desc))

    def get_text(self, title: str, max_paragraphs: int = 6, max_chars: int = 5000) -> str:
        """Get article text for a page.

        Concatenates paragraphs until max_paragraphs or max_chars is reached.
        Skips the first paragraph if it's just the title.
        """
        page = self.get_page_by_title(title)
        if not page:
            return ""

        text_field = page.get("text", [])
        if isinstance(text_field, str):
            return text_field[:max_chars]

        if isinstance(text_field, list) and text_field:
            paragraphs = []
            total_len = 0
            count = 0
            for i, para in enumerate(text_field):
                if not isinstance(para, str) or not para.strip():
                    continue
                # Skip the first paragraph if it's just the title
                if i == 0 and para.strip() == title:
                    continue
                paragraphs.append(para.strip())
                total_len += len(para)
                count += 1
                if count >= max_paragraphs or total_len >= max_chars:
                    break
            result = "\n\n".join(paragraphs)
            return self._truncate_text(result, max_chars)

        return ""

    def get_description(self, title: str, max_length: int = 300) -> str:
        """Get a short description (first content paragraph) of a page.

        Skips the first paragraph if it's just the title repeated.
        """
        page = self.get_page_by_title(title)
        if not page:
            return title

        text_field = page.get("text", [])
        if isinstance(text_field, list) and text_field:
            # Skip the first paragraph if it's just the title
            start_idx = 0
            if text_field and text_field[0].strip() == title:
                start_idx = 1

            for para in text_field[start_idx:]:
                para_text = para.strip()
                if para_text and len(para_text) > 20:
                    return self._truncate_text(para_text, max_length)

        return title

    def get_anchors(self, title: str) -> List[Dict]:
        """Get all outgoing anchors for a page.

        Returns list of dicts: {target_title, anchor_text, paragraph_id}.
        """
        page = self.get_page_by_title(title)
        if not page:
            return []
        return page.get("anchors", [])

    def get_edge_snippet(
        self,
        source_title: str,
        target_title: str,
        anchor_text: str = "",
        paragraph_id: int = 0,
        max_length: int = 220,
    ) -> str:
        """Return paragraph evidence for a hyperlink edge.

        `paragraph_id` is the reliable locator stored in KILT. `anchor_text`
        is only used to center a shorter window when the paragraph is long.
        """
        page = self.get_page_by_title(source_title)
        if not page:
            return ""

        text_field = page.get("text", [])
        if not isinstance(text_field, list) or not text_field:
            return ""

        try:
            paragraph_id = int(paragraph_id)
        except Exception:
            paragraph_id = 0

        if paragraph_id < 0 or paragraph_id >= len(text_field):
            return ""

        paragraph = " ".join(str(text_field[paragraph_id]).split())
        if not paragraph:
            return ""
        if len(paragraph) <= max_length:
            return paragraph

        needle = (anchor_text or target_title or "").strip()
        idx = paragraph.lower().find(needle.lower()) if needle else -1
        if idx < 0:
            return self._truncate_text(paragraph, max_length)

        half = max_length // 2
        start = max(0, idx - half)
        end = min(len(paragraph), start + max_length)
        start = max(0, end - max_length)
        snippet = paragraph[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(paragraph):
            snippet = snippet + "..."
        return snippet

    @staticmethod
    def _truncate_text(text: str, max_length: int) -> str:
        """Truncate text with an explicit ellipsis when content is omitted."""
        text = " ".join(str(text or "").split())
        if max_length <= 0 or len(text) <= max_length:
            return text
        if max_length <= 3:
            return "." * max_length
        return text[:max_length - 3].rstrip() + "..."

    # ── QID mapping ──

    def qid_to_title(self, qid: str) -> Optional[str]:
        """Map a Wikidata QID to its Wikipedia page title."""
        cursor = self.conn.execute(
            "SELECT title FROM pages WHERE wikidata_qid = ? LIMIT 1",
            (qid,),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def title_to_qid(self, title: str) -> Optional[str]:
        """Map a Wikipedia title to its Wikidata QID."""
        meta = self.get_page_metadata(title)
        if meta:
            return meta.get("wikidata_qid")
        return None

    # ── Utilities ──

    def _normalize_anchors(self, raw_anchors: list) -> List[Dict]:
        """Normalize anchor data from KILT format.

        Extracts target_title and anchor_text from each anchor dict.
        Handles URL-encoded hrefs and section links.
        """
        result = []
        if not isinstance(raw_anchors, list):
            return result

        for a in raw_anchors:
            if not isinstance(a, dict):
                continue

            anchor_text = a.get("text", "")
            if not anchor_text:
                anchor_text = a.get("anchor_text", "")

            # Resolve target title
            target_title = a.get("wikipedia_title", "")
            if not target_title:
                raw_href = a.get("href", "")
                if raw_href:
                    target_title = normalize_title(raw_href)

            # Strip section anchors
            if "#" in target_title:
                target_title = target_title.split("#")[0].strip()

            if not target_title:
                continue

            paragraph_id = a.get("paragraph_id", 0)

            result.append({
                "target_title": target_title,
                "anchor_text": str(anchor_text),
                "paragraph_id": paragraph_id,
            })

        return result

    # ── Statistics ──

    def stats(self) -> dict:
        """Return database statistics."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM pages")
        total_pages = cursor.fetchone()[0]

        cursor = self.conn.execute("SELECT COUNT(*) FROM pages WHERE wikidata_qid IS NOT NULL")
        pages_with_qid = cursor.fetchone()[0]

        cursor = self.conn.execute("SELECT COUNT(*) FROM pages WHERE num_anchors > 0")
        pages_with_anchors = cursor.fetchone()[0]

        cursor = self.conn.execute("SELECT SUM(num_anchors) FROM pages")
        total_anchors = cursor.fetchone()[0] or 0

        cursor = self.conn.execute("SELECT AVG(num_anchors) FROM pages WHERE num_anchors > 0")
        avg_anchors = cursor.fetchone()[0] or 0

        backlink_edges = 0
        if self.has_backlink_index():
            cursor = self.conn.execute("SELECT COUNT(*) FROM anchors_reverse")
            backlink_edges = cursor.fetchone()[0] or 0

        return {
            "total_pages": total_pages,
            "pages_with_qid": pages_with_qid,
            "pages_with_anchors": pages_with_anchors,
            "total_anchors": total_anchors,
            "backlink_edges": backlink_edges,
            "avg_anchors_per_page": round(avg_anchors, 1),
        }

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None
        if self._jsonl_file:
            self._jsonl_file.close()
            self._jsonl_file = None
        self._page_cache.clear()
        self._cache_order.clear()


def normalize_title(title: str) -> str:
    """Normalize a Wikipedia title for consistent lookup."""
    return unquote(title or "").strip().replace("_", " ").replace("%23", "#")
