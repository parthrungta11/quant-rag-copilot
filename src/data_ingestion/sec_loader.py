"""SEC EDGAR filing ingestion, HTML section parsing, and market-session alignment.

Fetches 10-K, 10-Q, and 8-K filings from SEC EDGAR REST APIs while enforcing
SEC rate limits (<= 8 req/s), stripping boilerplate/tables/XBRL hidden tags,
splitting into structured sections, and aligning acceptance timestamps to US
equity trading sessions without look-ahead bias.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag

from src.data_ingestion.news_sentiment import (
    MARKET_FEATURES_FILE,
    get_us_equity_market_holidays,
)

logger = logging.getLogger("sec_loader")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEC_FILINGS_DIR = PROJECT_ROOT / "data" / "raw" / "sec_filings"
SEC_HTML_CACHE_DIR = SEC_FILINGS_DIR / "html"

SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "QuantRAGCopilot/1.0 (research@example.com)"
)
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

TICKER_TO_CIK: dict[str, str] = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
}

DEFAULT_FORM_TYPES: tuple[str, ...] = ("10-K", "10-Q", "8-K")
DEFAULT_START_DATE = "2021-01-01"
DEFAULT_END_DATE = "2025-08-10"  # End of Tier 2 dev window (excludes Tier 3 holdout)

# Canonical section patterns for 10-K / 10-Q and 8-K filings
_PERIODIC_SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^\s*item\s+1a\b[.\s:\-\u2013\u2014]*(?:risk\s+factors)?", re.IGNORECASE),
        "Item 1A. Risk Factors",
    ),
    (
        re.compile(r"^\s*item\s+1b\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 1B. Unresolved Staff Comments",
    ),
    (
        re.compile(r"^\s*item\s+1c\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 1C. Cybersecurity",
    ),
    (
        re.compile(r"^\s*item\s+1\b[.\s:\-\u2013\u2014]*(?:business)?", re.IGNORECASE),
        "Item 1. Business",
    ),
    (
        re.compile(
            r"^\s*item\s+2\b[.\s:\-\u2013\u2014]*(?:management['’]?s\s+discussion|properties)?",
            re.IGNORECASE,
        ),
        "Item 2. MD&A",
    ),
    (
        re.compile(r"^\s*item\s+3\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 3. Legal / Market Risk",
    ),
    (
        re.compile(r"^\s*item\s+4\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 4. Controls and Procedures",
    ),
    (
        re.compile(r"^\s*item\s+7a\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 7A. Market Risk",
    ),
    (
        re.compile(
            r"^\s*item\s+7\b[.\s:\-\u2013\u2014]*(?:management['’]?s\s+discussion)?",
            re.IGNORECASE,
        ),
        "Item 7. MD&A",
    ),
    (
        re.compile(
            r"^\s*item\s+8\b[.\s:\-\u2013\u2014]*(?:financial\s+statements)?",
            re.IGNORECASE,
        ),
        "Item 8. Financial Statements",
    ),
]

_EIGHT_K_SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^\s*item\s+2\.02\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 2.02. Results of Operations",
    ),
    (
        re.compile(r"^\s*item\s+5\.02\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 5.02. Officer/Director Changes",
    ),
    (
        re.compile(r"^\s*item\s+7\.01\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 7.01. Regulation FD Disclosure",
    ),
    (
        re.compile(r"^\s*item\s+8\.01\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 8.01. Other Events",
    ),
    (
        re.compile(r"^\s*item\s+9\.01\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item 9.01. Financial Statements and Exhibits",
    ),
    (
        re.compile(r"^\s*item\s+(\d+\.\d{2})\b[.\s:\-\u2013\u2014]*", re.IGNORECASE),
        "Item {item}",
    ),
]


class RateLimiter:
    """Thread-safe token-interval rate limiter for SEC EDGAR requests."""

    def __init__(self, max_requests_per_second: float = 8.0) -> None:
        if max_requests_per_second <= 0:
            raise ValueError("max_requests_per_second must be positive.")
        self._min_interval = 1.0 / max_requests_per_second
        self._lock = threading.Lock()
        self._last_request_ts = 0.0

    def wait(self) -> None:
        """Sleep if needed so consecutive requests respect the rate ceiling."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request_ts = time.monotonic()


_SEC_RATE_LIMITER = RateLimiter(max_requests_per_second=8.0)


def get_sec_user_agent() -> str:
    """Return configured SEC User-Agent header."""
    return os.environ.get("SEC_USER_AGENT", SEC_USER_AGENT)


def _sec_get(
    url: str,
    *,
    session: requests.Session | None = None,
    rate_limiter: RateLimiter | None = None,
    max_retries: int = 4,
    base_backoff: float = 1.0,
    timeout: float = 30.0,
) -> requests.Response:
    """Execute a rate-limited SEC HTTP GET with exponential backoff on 429/503."""
    client = session or requests.Session()
    limiter = rate_limiter or _SEC_RATE_LIMITER
    headers = {
        "User-Agent": get_sec_user_agent(),
        "Accept-Encoding": "gzip, deflate",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            resp = client.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
            delay = base_backoff * (2**attempt)
            logger.warning("SEC request error (%s); retrying in %.1fs...", exc, delay)
            time.sleep(delay)
            continue

        if resp.status_code in {429, 503}:
            if attempt == max_retries:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After")
            delay = (
                float(retry_after)
                if retry_after and retry_after.replace(".", "", 1).isdigit()
                else base_backoff * (2**attempt)
            )
            logger.warning(
                "SEC HTTP %d for %s; backing off %.1fs (attempt %d/%d).",
                resp.status_code,
                url,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
            continue

        resp.raise_for_status()
        return resp

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch SEC URL: {url}")


def resolve_cik(ticker_or_cik: str) -> tuple[str, str]:
    """Resolve ticker or CIK string into (ticker_label, 10-digit zero-padded CIK)."""
    cleaned = ticker_or_cik.strip().upper()
    if cleaned in TICKER_TO_CIK:
        return cleaned, TICKER_TO_CIK[cleaned].zfill(10)
    if cleaned.isdigit():
        cik_padded = cleaned.zfill(10)
        reverse_map = {v: k for k, v in TICKER_TO_CIK.items()}
        return reverse_map.get(cik_padded, cik_padded), cik_padded
    raise ValueError(
        f"Unknown ticker '{ticker_or_cik}'. Known tickers: {sorted(TICKER_TO_CIK)} "
        "or supply a numeric CIK."
    )


def _extract_matching_records(
    block: dict[str, Any],
    form_types_set: set[str],
    start_date: str,
    end_date: str,
) -> list[dict[str, str]]:
    """Filter an SEC submissions columnar block to requested forms and date window."""
    accessions = block.get("accessionNumber", [])
    filing_dates = block.get("filingDate", [])
    report_dates = block.get("reportDate", [])
    acceptance_dts = block.get("acceptanceDateTime", [])
    forms = block.get("form", [])
    primary_docs = block.get("primaryDocument", [])

    records: list[dict[str, str]] = []
    n = min(len(accessions), len(filing_dates), len(forms), len(primary_docs))
    for i in range(n):
        form_val = str(forms[i]).strip()
        filing_date_val = str(filing_dates[i]).strip()
        if form_val not in form_types_set:
            continue
        if not (start_date <= filing_date_val <= end_date):
            continue
        records.append(
            {
                "accessionNumber": str(accessions[i]).strip(),
                "filingDate": filing_date_val,
                "reportDate": str(report_dates[i]).strip() if i < len(report_dates) else "",
                "acceptanceDateTime": (
                    str(acceptance_dts[i]).strip() if i < len(acceptance_dts) else ""
                ),
                "form": form_val,
                "primaryDocument": str(primary_docs[i]).strip(),
            }
        )
    return records


def fetch_company_submissions(
    cik: str,
    form_types: tuple[str, ...] = DEFAULT_FORM_TYPES,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    *,
    session: requests.Session | None = None,
) -> list[dict[str, str]]:
    """Fetch SEC EDGAR submission metadata for a CIK within a bounded filing date window."""
    cik_padded = str(cik).strip().zfill(10)
    url = SEC_SUBMISSIONS_URL.format(cik=cik_padded)
    payload = _sec_get(url, session=session).json()

    form_set = {f.strip().upper() for f in form_types}
    recent = payload.get("filings", {}).get("recent", {})
    records = _extract_matching_records(recent, form_set, start_date, end_date)

    # Check historical submission pages if start_date precedes the earliest recent filing
    recent_dates = recent.get("filingDate", [])
    earliest_recent = min(recent_dates) if recent_dates else "9999-12-31"
    if earliest_recent > start_date:
        for file_meta in payload.get("filings", {}).get("files", []):
            filing_to = str(file_meta.get("filingTo", "9999-12-31"))
            filing_from = str(file_meta.get("filingFrom", "0000-01-01"))
            if filing_to < start_date or filing_from > end_date:
                continue
            hist_name = file_meta.get("name")
            if not hist_name:
                continue
            hist_url = f"https://data.sec.gov/submissions/{hist_name}"
            hist_block = _sec_get(hist_url, session=session).json()
            records.extend(
                _extract_matching_records(hist_block, form_set, start_date, end_date)
            )

    # Deduplicate by accessionNumber and sort newest first
    deduped: dict[str, dict[str, str]] = {}
    for rec in records:
        deduped[rec["accessionNumber"]] = rec
    return sorted(
        deduped.values(),
        key=lambda r: (r["filingDate"], r["acceptanceDateTime"], r["accessionNumber"]),
        reverse=True,
    )


def _is_hidden_tag(tag: Tag) -> bool:
    """Detect hidden XBRL or display:none/visibility:hidden HTML elements."""
    tag_name = (tag.name or "").lower()
    if tag_name in {"script", "style", "noscript", "ix:header", "ix:hidden"} or tag_name.endswith(":hidden"):
        return True
    style = tag.attrs.get("style") if hasattr(tag, "attrs") and tag.attrs else None
    if isinstance(style, str):
        norm_style = re.sub(r"\s+", "", style.lower())
        if "display:none" in norm_style or "visibility:hidden" in norm_style:
            return True
    return False


def _match_section_header(line: str, form_type: str) -> str | None:
    """Match a line against 10-K/10-Q or 8-K canonical section headers."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return None
    # Skip obvious Table of Contents lines ending in page numbers
    if re.search(r"(\.{2,}|\s{2,})\d{1,3}\s*$", stripped):
        return None

    is_eight_k = form_type.upper().startswith("8-K")
    patterns = _EIGHT_K_SECTION_PATTERNS if is_eight_k else _PERIODIC_SECTION_PATTERNS
    for pattern, label in patterns:
        match = pattern.match(stripped)
        if not match:
            continue
        if "{item}" in label:
            return label.format(item=match.group(1))
        # In 10-Q, Item 2 is MD&A; in 10-K, Item 2 is Properties while Item 7 is MD&A
        if label == "Item 2. MD&A" and form_type.upper().startswith("10-K"):
            return "Item 2. Properties"
        return label
    return None


def parse_filing_html(html_text: str, form_type: str) -> list[dict[str, str]]:
    """Clean SEC filing HTML and split narrative text into structured sections."""
    if not html_text or not html_text.strip():
        return []

    soup = BeautifulSoup(html_text, "lxml")

    # Remove scripts, styles, tables, and XBRL hidden elements
    for tag in list(soup.find_all(True)):
        if tag.decomposed:
            continue
        if tag.name and tag.name.lower() == "table":
            tag.decompose()
            continue
        if _is_hidden_tag(tag):
            tag.decompose()

    raw_text = soup.get_text(separator="\n")
    unescaped = html.unescape(raw_text).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in unescaped.splitlines()]
    lines = [ln for ln in lines if ln]

    if not lines:
        return []

    raw_sections: list[tuple[str, list[str]]] = []
    current_label: str | None = None
    current_lines: list[str] = []

    for line in lines:
        matched_label = _match_section_header(line, form_type)
        if matched_label is not None:
            if current_label is not None and current_lines:
                raw_sections.append((current_label, current_lines))
            current_label = matched_label
            current_lines = [line]
        elif current_label is not None:
            current_lines.append(line)

    if current_label is not None and current_lines:
        raw_sections.append((current_label, current_lines))

    if not raw_sections:
        return [{"section": "Full Filing", "text": "\n".join(lines)}]

    # Drop tiny TOC stubs (< 60 chars body) if a later substantive section with the same label exists
    label_counts: dict[str, int] = {}
    for label, _ in raw_sections:
        label_counts[label] = label_counts.get(label, 0) + 1

    consolidated: dict[str, list[str]] = {}
    order: list[str] = []
    for label, sec_lines in raw_sections:
        body_text = "\n".join(sec_lines[1:]).strip()
        if label_counts[label] > 1 and len(body_text) < 60:
            continue
        full_text = "\n".join(sec_lines).strip()
        if not full_text:
            continue
        if label not in consolidated:
            consolidated[label] = [full_text]
            order.append(label)
        else:
            consolidated[label].append(full_text)

    if not order:
        return [{"section": "Full Filing", "text": "\n".join(lines)}]

    return [{"section": lbl, "text": "\n\n".join(consolidated[lbl])} for lbl in order]


def _parse_acceptance_et(acceptance_dt_str: str, filing_date_str: str) -> tuple[dt.datetime, bool]:
    """Parse SEC acceptanceDateTime into America/New_York and flag whether timestamp was valid."""
    raw = (acceptance_dt_str or "").strip()
    if raw:
        try:
            if re.fullmatch(r"\d{14}", raw):
                ts = pd.to_datetime(raw, format="%Y%m%d%H%M%S", utc=True)
            else:
                ts = pd.Timestamp(raw)
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                else:
                    ts = ts.tz_convert("UTC")
            if not pd.isna(ts):
                et_ts = ts.tz_convert("America/New_York")
                return et_ts.to_pydatetime(), True
        except Exception:
            pass

    # Conservative fallback: treat missing/unparseable timestamp as post-close on filingDate
    fallback_date = pd.Timestamp(filing_date_str).date()
    fallback_dt = pd.Timestamp(
        dt.datetime.combine(fallback_date, dt.time(16, 0, 0)),
        tz="America/New_York",
    ).to_pydatetime()
    return fallback_dt, False


def align_filing_to_session(
    acceptance_dt_str: str,
    filing_date_str: str,
    trading_dates: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """Align an SEC filing timestamp to the first actionable US trading session.

    No-look-ahead invariant:
    - US equity market closes at 16:00:00 America/New_York.
    - If accepted before 16:00 ET on a trading day in ``trading_dates``, aligns to that day (>= date).
    - If accepted at or after 16:00 ET, or on a non-trading day, aligns to the next trading day (> date).
    """
    if trading_dates is None or len(trading_dates) == 0:
        return None

    norm_dates = pd.DatetimeIndex(
        sorted(set(pd.to_datetime(trading_dates).tz_localize(None).normalize()))
    )
    trading_date_set = {ts.date() for ts in norm_dates}

    et_dt, has_valid_time = _parse_acceptance_et(acceptance_dt_str, filing_date_str)
    pub_date = et_dt.date()
    cutoff = dt.time(16, 0, 0)

    is_pre_close_trading_day = (
        has_valid_time and pub_date in trading_date_set and et_dt.time() < cutoff
    )

    pub_ts = pd.Timestamp(pub_date)
    if is_pre_close_trading_day:
        matches = norm_dates[norm_dates >= pub_ts]
    else:
        matches = norm_dates[norm_dates > pub_ts]

    if len(matches) == 0:
        return None
    return pd.Timestamp(matches[0])


def build_us_trading_calendar(
    start_date: str = "2020-01-01",
    end_date: str = "2026-12-31",
    market_features_path: Path = MARKET_FEATURES_FILE,
) -> pd.DatetimeIndex:
    """Construct a US equity trading calendar without touching Tier 3 partition masks."""
    holidays = get_us_equity_market_holidays(start_date=start_date, end_date=end_date)
    bdays = pd.bdate_range(start=start_date, end=end_date)
    cal_dates = {ts.date() for ts in bdays if ts.date() not in holidays}

    if market_features_path.exists():
        try:
            mkt_idx = pd.read_parquet(market_features_path, columns=[]).index
            mkt_dates = pd.to_datetime(mkt_idx).tz_localize(None).normalize()
            if len(mkt_dates) > 0:
                mkt_min = mkt_dates.min().date()
                mkt_max = mkt_dates.max().date()
                cal_dates = {
                    d for d in cal_dates if not (mkt_min <= d <= mkt_max)
                } | {ts.date() for ts in mkt_dates}
        except Exception as exc:
            logger.warning("Could not read %s for trading calendar: %s", market_features_path, exc)

    return pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in cal_dates))


def download_or_load_filing_html(
    cik: str,
    accession_number: str,
    primary_document: str,
    ticker: str,
    *,
    cache_dir: Path = SEC_HTML_CACHE_DIR,
    session: requests.Session | None = None,
) -> tuple[str, str]:
    """Download filing HTML from SEC EDGAR Archives or return cached local copy."""
    cik_int = str(int(cik))
    acc_nodash = accession_number.replace("-", "")
    source_url = f"{SEC_ARCHIVES_BASE_URL}/{cik_int}/{acc_nodash}/{primary_document}"

    ticker_cache_dir = cache_dir / ticker.upper()
    ticker_cache_dir.mkdir(parents=True, exist_ok=True)
    safe_doc = Path(primary_document).name
    cache_path = ticker_cache_dir / f"{acc_nodash}_{safe_doc}"

    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace"), source_url

    resp = _sec_get(source_url, session=session)
    html_text = resp.text
    cache_path.write_text(html_text, encoding="utf-8")
    return html_text, source_url


def ingest_sec_filings(
    ticker_or_cik: str,
    *,
    form_types: tuple[str, ...] = DEFAULT_FORM_TYPES,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    max_filings: int = 12,
    output_dir: Path = SEC_FILINGS_DIR,
    cache_dir: Path = SEC_HTML_CACHE_DIR,
    trading_dates: pd.DatetimeIndex | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch, parse, align, and persist SEC filings for a ticker/CIK to Parquet."""
    ticker_label, cik_padded = resolve_cik(ticker_or_cik)
    submissions = fetch_company_submissions(
        cik_padded,
        form_types=form_types,
        start_date=start_date,
        end_date=end_date,
        session=session,
    )

    if max_filings > 0:
        submissions = submissions[:max_filings]

    if trading_dates is None:
        trading_dates = build_us_trading_calendar()

    rows: list[dict[str, Any]] = []
    for sub in submissions:
        acc = sub["accessionNumber"]
        primary_doc = sub["primaryDocument"]
        if not primary_doc or not primary_doc.lower().endswith((".htm", ".html")):
            logger.info("Skipping non-HTML primaryDocument %s (%s)", primary_doc, acc)
            continue

        html_text, source_url = download_or_load_filing_html(
            cik_padded,
            acc,
            primary_doc,
            ticker_label,
            cache_dir=cache_dir,
            session=session,
        )
        sections = parse_filing_html(html_text, sub["form"])
        actionable_ts = align_filing_to_session(
            sub["acceptanceDateTime"],
            sub["filingDate"],
            trading_dates,
        )
        actionable_str = actionable_ts.strftime("%Y-%m-%d") if actionable_ts is not None else None

        for sec in sections:
            rows.append(
                {
                    "ticker": ticker_label,
                    "cik": cik_padded,
                    "accession_number": acc,
                    "form_type": sub["form"],
                    "filing_date": sub["filingDate"],
                    "report_date": sub["reportDate"],
                    "acceptance_datetime": sub["acceptanceDateTime"],
                    "actionable_session_date": actionable_str,
                    "primary_document": primary_doc,
                    "section": sec["section"],
                    "text": sec["text"],
                    "source_url": source_url,
                }
            )

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{ticker_label}_filings.parquet"
    df.to_parquet(out_path, index=False)
    logger.info(
        "Saved %d parsed section rows across %d filings to %s",
        len(df),
        df["accession_number"].nunique() if not df.empty else 0,
        out_path,
    )
    return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Quant RAG Copilot: SEC EDGAR Filing Loader")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker symbol or CIK (default: AAPL)")
    parser.add_argument("--max-filings", type=int, default=12, help="Maximum filings to ingest (default: 12)")
    parser.add_argument("--start-date", type=str, default=DEFAULT_START_DATE, help="Start filing date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE, help="End filing date (YYYY-MM-DD)")
    parser.add_argument(
        "--forms",
        nargs="+",
        default=list(DEFAULT_FORM_TYPES),
        help="Form types to ingest (default: 10-K 10-Q 8-K)",
    )
    args = parser.parse_args()

    df = ingest_sec_filings(
        args.ticker,
        form_types=tuple(args.forms),
        start_date=args.start_date,
        end_date=args.end_date,
        max_filings=args.max_filings,
    )
    n_filings = int(df["accession_number"].nunique()) if not df.empty else 0
    print(f"Ingested {n_filings} filings -> {len(df)} section records for {args.ticker.upper()}.")


if __name__ == "__main__":
    main()
