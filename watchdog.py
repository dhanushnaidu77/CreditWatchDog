#!/usr/bin/env python3
"""
B2B Credit & AR Regulatory Watchdog — Auto-Post to X/Twitter

Built for: Credit managers, AR teams, compliance officers, fintechs, credit bureaus

Data Sources:
  1. Federal Register API — CFPB rules, proposed rules, notices
  2. Federal Register API — CFPB enforcement actions & consent orders
  3. Federal Register API — FTC credit/debt enforcement
  4. Congress.gov API    — Federal bills (credit, debt, AR-related)
  5. LegiScan API        — State-level credit/collection laws

Pipeline: Scrape → Filter → Classify → Summarize (Gemini) → Post (X/Twitter)

Setup:
    1.  pip install requests tweepy google-generativeai python-dotenv
    2.  Create .env file (see .env.example)
    3.  Test:  python credit_watchdog.py --dry-run --lookback 365
    4.  Run:   python credit_watchdog.py --thread
    5.  Cron:  0 8 * * * cd /path/to/dir && python credit_watchdog.py --thread
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv
import google.generativeai as genai
import tweepy

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

LOOKBACK_DAYS = int(os.getenv("WATCHDOG_LOOKBACK_DAYS", "1"))
MIN_SCORE_TO_POST = int(os.getenv("WATCHDOG_MIN_SCORE", "4"))
STATE_FILE = Path(__file__).parent / ".watchdog_posted.json"

# API endpoints
FED_REG_API = "https://www.federalregister.gov/api/v1/documents.json"
CONGRESS_API = "https://api.congress.gov/v3"
LEGISCAN_API = "https://api.legiscan.com"

# ---------------------------------------------------------------------------
# B2B Credit / AR keyword universe
# ---------------------------------------------------------------------------

# Exact-phrase keywords (checked via substring match)
EXACT_KEYWORDS = [
    # Core credit & AR
    "credit reporting", "credit report", "credit score", "credit bureau",
    "accounts receivable", "trade credit", "credit terms", "credit risk",
    "credit application", "credit policy", "credit limit", "credit management",
    "commercial credit", "business credit", "credit insurance",
    # FCRA / compliance
    "fcra", "fair credit reporting", "furnisher", "data furnisher",
    "permissible purpose", "adverse action", "credit dispute",
    "accuracy of information", "consumer report",
    # Debt collection / AR recovery
    "debt collection", "fdcpa", "fair debt collection",
    "collection agency", "collection practices", "past due",
    "charge-off", "charge off", "write-off", "write off",
    "accounts placed for collection", "third party collector",
    # CFPB
    "cfpb", "consumer financial protection",
    "consent order", "enforcement action", "civil penalty",
    "supervisory action", "compliance bulletin",
    # Regulation
    "regulation z", "reg z", "regulation b", "reg b",
    "regulation f", "reg f", "regulation v", "reg v",
    "truth in lending", "equal credit opportunity", "ecoa",
    # Hot topics 2025-2026
    "medical debt", "section 1033", "open banking",
    "trigger lead", "homebuyers privacy",
    "buy now pay later", "bnpl",
    "interchange", "swipe fee", "junk fee",
    "late fee", "overdraft", "credit card penalty",
    "data broker", "financial data privacy",
    # Payment / AR-adjacent
    "prompt payment", "payment terms", "net 30", "net 60",
    "invoice dispute", "trade reference",
    "ucc filing", "ucc lien", "mechanic.s lien",
    "bankruptcy filing", "bankruptcy reform",
    "small business lending", "commercial lending",
]

# Single-word "core" indicators + context words (fallback matching)
CORE_WORDS = {
    "credit", "debt", "cfpb", "fcra", "fdcpa", "bnpl", "ecoa",
    "interchange", "furnisher", "overdraft", "fintech", "creditworthy",
    "creditworthiness", "borrower", "creditor", "lender", "receivable",
    "receivables", "delinquent", "delinquency", "chargeoff", "writeoff",
    "collections", "garnishment", "bankruptcy",
}
CONTEXT_WORDS = {
    "consumer", "reporting", "score", "collection", "bureau", "financial",
    "banking", "mortgage", "fee", "billing", "loan", "repayment",
    "compliance", "enforcement", "penalty", "regulation", "amendment",
    "disclosure", "accuracy", "dispute", "commercial", "invoice",
    "payment", "lending", "data", "privacy", "furnishing",
}

# Congress.gov search queries — specific enough to avoid junk
CONGRESS_SEARCH_QUERIES = [
    "credit reporting",
    "fair credit reporting act",
    "debt collection practices",
    "CFPB enforcement",
    "consumer credit",
    "medical debt",
    "credit card fee",
    "buy now pay later",
    "credit score",
    "open banking",
    "accounts receivable",
    "commercial credit",
    "small business lending disclosure",
]

# LegiScan search queries
LEGISCAN_SEARCH_QUERIES = [
    "credit reporting", "debt collection", "consumer credit",
    "medical debt", "credit score", "financial data privacy",
    "commercial debt", "accounts receivable",
]

# Federal agencies to monitor (beyond CFPB)
FED_REG_AGENCIES = [
    "consumer-financial-protection-bureau",
    "federal-trade-commission",
]

# ---------------------------------------------------------------------------
# Gemini system prompt — B2B Credit & AR focused
# ---------------------------------------------------------------------------

GEMINI_SYSTEM_PROMPT = """\
You are a senior regulatory analyst writing for B2B credit professionals:
credit managers, AR (accounts receivable) teams, compliance officers at
lenders/fintechs, and credit bureau executives.

You receive regulatory documents from: Federal Register (CFPB/FTC rules,
enforcement actions), Congress.gov (federal bills), and LegiScan (state bills).

Return ONLY valid JSON (no markdown, no preamble):

{
  "relevance_score": <1-10, how important for B2B credit/AR professionals>,
  "category": "<one of: ENFORCEMENT | NEW_RULE | PROPOSED_RULE | BILL | STATE_LAW | GUIDANCE | NOTICE>",
  "who_cares": ["<list of impacted segments, e.g.: credit bureaus, furnishers, debt collectors, fintechs, credit managers, AR teams, banks >$10B, small lenders, BNPL providers, credit unions>"],
  "compliance_deadline": "<specific date if mentioned, otherwise null>",
  "ar_impact": "<1-2 sentences on how this specifically affects AR/credit management operations. If not relevant to AR, say 'Indirect impact on credit ecosystem.'>",
  "tweet": "<Single tweet UNDER 270 chars. Format below.>",
  "thread": [
    "<Tweet 1: category tag + headline + link (under 280 chars)>",
    "<Tweet 2: WHO is affected and WHAT changed (under 280 chars)>",
    "<Tweet 3: AR/credit ops impact — what do credit teams need to DO (under 280 chars)>",
    "<Tweet 4: Compliance deadline or penalty amount (under 280 chars)>"
  ],
  "summary": "<2-3 sentence B2B-focused summary.>"
}

TWEET FORMATTING RULES — follow these exactly:
- NO emojis. None. Zero. Not a single one.
- Professional, direct tone. Write like a compliance newsletter, not a social media influencer.
- Start every tweet with a bracketed category tag: [ENFORCEMENT], [NEW RULE], [PROPOSED RULE], [BILL], [STATE LAW], [GUIDANCE]
- Use plain text only. No special unicode characters, no bullet symbols.
- Hashtags: include 2-3 from this set ONLY: #CFPB #CreditRegs #FCRA #DebtCollection #ARManagement #CreditRisk #OpenBanking #MedicalDebt #Compliance #FintechRegs #B2BCredit
- Place hashtags at the end, before the URL
- URL goes last in tweet 1 and the single tweet
- Every tweet must be UNDER 280 characters

CONTENT RULES:
- Audience is PROFESSIONAL — use industry terms (furnisher, permissible purpose, Reg F, adverse action, etc.)
- For enforcement actions: always include the company name, violation type, and penalty amount
- For rules: specify which entity types must comply and asset thresholds if mentioned
- For AR impact: think about credit applications, collections, dispute handling, reporting obligations
- Never invent deadlines or provisions not in the source text
- If the document is completely irrelevant to credit/AR, set relevance_score to 1

EXAMPLE single tweet (for reference):
[ENFORCEMENT] CFPB orders TransUnion to pay $23M for deceptive credit score marketing. Furnishers should review score disclosure practices. #CFPB #CreditRegs https://federalregister.gov/...

EXAMPLE thread tweet 1:
[NEW RULE] CFPB finalizes Section 1033 open banking rule — large banks must comply by April 2026. #OpenBanking #CFPB https://federalregister.gov/...
"""

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("credit_watchdog")

# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def load_posted() -> set:
    if STATE_FILE.exists():
        try:
            return set(json.loads(STATE_FILE.read_text()).get("posted", []))
        except Exception:
            return set()
    return set()

def save_posted(posted: set):
    STATE_FILE.write_text(json.dumps({"posted": sorted(posted)}, indent=2))

# ---------------------------------------------------------------------------
# Step 1a — Federal Register: CFPB + FTC rules AND enforcement actions
# ---------------------------------------------------------------------------

def fetch_federal_register(lookback_days: int) -> list[dict]:
    since = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    all_docs = []

    for agency in FED_REG_AGENCIES:
        agency_label = agency.replace("-", " ").title()
        log.info(f"[Federal Register] Fetching {agency_label} docs since {since} ...")

        # Fetch rules/notices
        params = {
            "conditions[agencies][]": agency,
            "conditions[publication_date][gte]": since,
            "per_page": 50,
            "order": "newest",
            "fields[]": [
                "title", "abstract", "document_number", "type",
                "publication_date", "html_url", "agencies", "action",
            ],
        }
        try:
            resp = requests.get(FED_REG_API, params=params, timeout=30)
            resp.raise_for_status()
            results = resp.json().get("results", [])
            log.info(f"  Found {len(results)} document(s) from {agency_label}")

            for r in results:
                # Detect enforcement actions from title/abstract
                text_lower = f"{r.get('title', '')} {r.get('abstract', '')} {r.get('action', '')}".lower()
                is_enforcement = any(term in text_lower for term in [
                    "consent order", "enforcement", "civil penalty",
                    "stipulated", "cease and desist", "complaint",
                    "violation", "fine", "monetary relief",
                ])

                doc_type = r.get("type", "Notice")
                if is_enforcement:
                    doc_type = f"Enforcement ({doc_type})"

                all_docs.append({
                    "source": "federal_register",
                    "id": r.get("document_number", ""),
                    "title": r.get("title", ""),
                    "abstract": r.get("abstract", ""),
                    "type": doc_type,
                    "date": r.get("publication_date", ""),
                    "url": r.get("html_url", ""),
                    "agency": agency_label,
                    "is_enforcement": is_enforcement,
                })
        except requests.RequestException as e:
            log.error(f"  Federal Register error ({agency_label}): {e}")

    return all_docs

# ---------------------------------------------------------------------------
# Step 1b — Congress.gov: credit/AR bills
# ---------------------------------------------------------------------------

def fetch_congress_bills(lookback_days: int) -> list[dict]:
    api_key = os.getenv("CONGRESS_API_KEY")
    if not api_key:
        log.info("[Congress.gov] No CONGRESS_API_KEY set, skipping.")
        return []

    docs = []
    seen_ids = set()

    for term in CONGRESS_SEARCH_QUERIES:
        log.info(f"[Congress.gov] Searching: \"{term}\" ...")
        try:
            resp = requests.get(
                f"{CONGRESS_API}/bill",
                params={
                    "query": term,
                    "sort": "updateDate+desc",
                    "limit": 5,
                    "api_key": api_key,
                },
                timeout=30,
            )
            resp.raise_for_status()
            bills = resp.json().get("bills", [])

            for b in bills:
                bill_id = f"{b.get('type','')}{b.get('number','')}-{b.get('congress','')}"
                if bill_id in seen_ids:
                    continue
                seen_ids.add(bill_id)

                # Check recency
                update_date = b.get("updateDate", "")
                if update_date:
                    try:
                        updated = datetime.fromisoformat(update_date.replace("Z", "+00:00"))
                        cutoff = datetime.now(updated.tzinfo) - timedelta(days=lookback_days)
                        if updated < cutoff:
                            continue
                    except (ValueError, TypeError):
                        pass

                title = b.get("title", "")
                latest = b.get("latestAction", {})
                docs.append({
                    "source": "congress",
                    "id": bill_id,
                    "title": title,
                    "abstract": (
                        f"Bill {b.get('type','')}.{b.get('number','')} — "
                        f"{b.get('congress','')}th Congress. "
                        f"Latest action: {latest.get('text', 'N/A')} "
                        f"({latest.get('actionDate', 'N/A')})"
                    ),
                    "type": f"Bill ({b.get('type', '')})",
                    "date": update_date,
                    "url": b.get("url",
                        f"https://www.congress.gov/bill/"
                        f"{b.get('congress','')}/{b.get('type','').lower()}/{b.get('number','')}"
                    ),
                    "is_enforcement": False,
                })
                log.info(f"    → {title[:80]}")

        except requests.RequestException as e:
            log.warning(f"  Congress.gov error for \"{term}\": {e}")

    log.info(f"[Congress.gov] Total unique bills: {len(docs)}")
    return docs

# ---------------------------------------------------------------------------
# Step 1c — LegiScan: state-level bills
# ---------------------------------------------------------------------------

def fetch_legiscan_bills(lookback_days: int) -> list[dict]:
    api_key = os.getenv("LEGISCAN_API_KEY")
    if not api_key:
        log.info("[LegiScan] No LEGISCAN_API_KEY set, skipping.")
        return []

    docs = []
    seen_ids = set()

    for term in LEGISCAN_SEARCH_QUERIES:
        log.info(f"[LegiScan] Searching: \"{term}\" ...")
        try:
            resp = requests.get(
                LEGISCAN_API,
                params={"key": api_key, "op": "search", "query": term, "year": 2},
                timeout=30,
            )
            resp.raise_for_status()
            search_result = resp.json().get("searchresult", {})

            for key, item in search_result.items():
                if key in ("summary", "status") or not isinstance(item, dict):
                    continue

                bill_id = str(item.get("bill_id", ""))
                if bill_id in seen_ids:
                    continue
                seen_ids.add(bill_id)

                last_action_date = item.get("last_action_date", "")
                if last_action_date:
                    try:
                        action_dt = datetime.strptime(last_action_date, "%Y-%m-%d")
                        if action_dt < datetime.now() - timedelta(days=lookback_days):
                            continue
                    except ValueError:
                        pass

                state = item.get("state", "??")
                bill_num = item.get("bill_number", "")
                docs.append({
                    "source": "legiscan",
                    "id": f"ls-{bill_id}",
                    "title": f"[{state}] {bill_num}: {item.get('title', '')}",
                    "abstract": (
                        f"State: {state}. Bill {bill_num}. "
                        f"Last action ({last_action_date}): {item.get('last_action', 'N/A')}."
                    ),
                    "type": f"State Bill ({state})",
                    "date": last_action_date,
                    "url": item.get("url", ""),
                    "is_enforcement": False,
                })

        except requests.RequestException as e:
            log.warning(f"  LegiScan error for \"{term}\": {e}")

    log.info(f"[LegiScan] Total unique state bills: {len(docs)}")
    return docs

# ---------------------------------------------------------------------------
# Step 2 — Filter: is this relevant to B2B credit / AR?
# ---------------------------------------------------------------------------

def is_relevant(doc: dict) -> bool:
    text = f"{doc.get('title', '')} {doc.get('abstract', '')}".lower()

    # Enforcement actions from CFPB/FTC are always relevant
    if doc.get("is_enforcement"):
        return True

    # Check exact keyword phrases
    if any(kw in text for kw in EXACT_KEYWORDS):
        return True

    # Fallback: core word + context word combo
    words = set(text.split())
    has_core = bool(words & CORE_WORDS)
    has_context = bool(words & CONTEXT_WORDS)
    return has_core and has_context

# ---------------------------------------------------------------------------
# Step 3 — Summarize with Gemini (with rate limiting + retry)
# ---------------------------------------------------------------------------

def analyze_with_gemini(doc: dict, max_retries: int = 3) -> dict | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log.error("GEMINI_API_KEY not set — exiting.")
        sys.exit(1)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=GEMINI_SYSTEM_PROMPT,
    )

    source_labels = {
        "federal_register": f"Federal Register ({doc.get('agency', 'CFPB')})",
        "congress": "Congress.gov (Federal Bill)",
        "legiscan": "State Legislature (LegiScan)",
    }

    prompt = (
        f"Source: {source_labels.get(doc.get('source', ''), 'Unknown')}\n"
        f"Title: {doc.get('title', 'N/A')}\n"
        f"Type: {doc.get('type', 'N/A')}\n"
        f"Date: {doc.get('date', 'N/A')}\n"
        f"Enforcement action: {'Yes' if doc.get('is_enforcement') else 'No'}\n"
        f"Abstract: {doc.get('abstract', 'No abstract available.')}\n"
        f"URL: {doc.get('url', '')}"
    )

    log.info(f"  Sending to Gemini: {doc.get('id')} ...")

    for attempt in range(1, max_retries + 1):
        try:
            response = model.generate_content(prompt)
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
            return json.loads(text)
        except json.JSONDecodeError as e:
            log.warning(f"  Invalid JSON from Gemini: {e}")
            return None
        except Exception as e:
            if "429" in str(e):
                wait = 15 * attempt
                log.warning(f"  Rate limited (attempt {attempt}/{max_retries}), waiting {wait}s ...")
                time.sleep(wait)
                continue
            log.error(f"  Gemini error: {e}")
            return None

    log.error(f"  Failed after {max_retries} retries.")
    return None

# ---------------------------------------------------------------------------
# Step 4 — Post to X/Twitter
# ---------------------------------------------------------------------------

import re

def strip_emojis(text: str) -> str:
    """Remove all emoji characters — keep only standard text, punctuation, hashtags."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"  # dingbats
        "\U000024C2-\U0001F251"  # misc
        "\U0001f900-\U0001f9FF"  # supplemental
        "\U00002600-\U000026FF"  # misc symbols
        "\U0000FE00-\U0000FE0F"  # variation selectors
        "\U0000200D"             # zero width joiner
        "\U00002B50-\U00002B55"  # stars
        "\U000023E9-\U000023F3"  # misc
        "\U0000203C-\U00003299"  # CJK misc
        "]+",
        flags=re.UNICODE,
    )
    cleaned = emoji_pattern.sub("", text)
    # Clean up double spaces left behind
    cleaned = re.sub(r"  +", " ", cleaned).strip()
    return cleaned

def get_twitter_client() -> tweepy.Client:
    keys = {
        "consumer_key": os.getenv("TWITTER_API_KEY"),
        "consumer_secret": os.getenv("TWITTER_API_SECRET"),
        "access_token": os.getenv("TWITTER_ACCESS_TOKEN"),
        "access_token_secret": os.getenv("TWITTER_ACCESS_SECRET"),
    }
    missing = [k for k, v in keys.items() if not v]
    if missing:
        log.error(f"Missing Twitter creds: {', '.join(missing)}")
        sys.exit(1)
    return tweepy.Client(**keys)

def post_tweet(client: tweepy.Client, text: str) -> str | None:
    text = strip_emojis(text)
    try:
        resp = client.create_tweet(text=text[:280])
        tweet_id = resp.data["id"]
        log.info(f"  ✓ Posted tweet {tweet_id}")
        return tweet_id
    except Exception as e:
        log.error(f"  ✗ Tweet failed: {e}")
        return None

def post_thread(client: tweepy.Client, tweets: list[str]) -> bool:
    previous_id = None
    for i, text in enumerate(tweets):
        text = strip_emojis(text)
        try:
            kwargs = {"text": text[:280]}
            if previous_id:
                kwargs["in_reply_to_tweet_id"] = previous_id
            resp = client.create_tweet(**kwargs)
            previous_id = resp.data["id"]
            log.info(f"  ✓ Thread [{i+1}/{len(tweets)}] → {previous_id}")
        except Exception as e:
            log.error(f"  ✗ Thread [{i+1}/{len(tweets)}] failed: {e}")
            return False
    return True

# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(dry_run: bool = False, use_thread: bool = False):
    log.info("=" * 60)
    log.info("B2B Credit & AR Regulatory Watchdog")
    log.info("=" * 60)

    posted = load_posted()
    log.info(f"Previously posted: {len(posted)} document(s)")

    # --- Step 1: Scrape all sources ---
    documents = []
    documents.extend(fetch_federal_register(LOOKBACK_DAYS))
    documents.extend(fetch_congress_bills(LOOKBACK_DAYS))
    documents.extend(fetch_legiscan_bills(LOOKBACK_DAYS))

    log.info(f"\nTotal documents from all sources: {len(documents)}")
    if not documents:
        log.info("No documents found. Done.")
        return

    # --- Step 2: Filter ---
    relevant = []
    for d in documents:
        if is_relevant(d):
            relevant.append(d)
            tag = " [ENFORCEMENT]" if d.get("is_enforcement") else ""
            log.info(f"  ✓ PASS{tag}: {d.get('title', '')[:90]}")
        else:
            log.info(f"  ✗ SKIP: {d.get('title', '')[:90]}")
    log.info(f"Keyword filter: {len(relevant)}/{len(documents)} relevant")

    # Prioritize: enforcement actions first, then rules, then bills
    type_priority = {"Enforcement": 0, "Rule": 1, "Proposed Rule": 2}
    relevant.sort(key=lambda d: type_priority.get(
        d.get("type", "").split(" ")[0], 3
    ))

    new_docs = [d for d in relevant if d.get("id") not in posted]
    log.info(f"After dedup: {len(new_docs)} new document(s) to process")

    if not new_docs:
        log.info("Nothing new to post. Done.")
        return

    # --- Init Twitter ---
    tw_client = None
    if not dry_run:
        tw_client = get_twitter_client()

    # --- Step 3 + 4: Analyze & Post ---
    posted_count = 0
    for i, doc in enumerate(new_docs):
        doc_id = doc.get("id", "unknown")
        source = doc.get("source", "?")
        log.info(f"\n{'='*50}")
        log.info(f"[{source}] {doc_id}: {doc.get('title', '')[:80]}")
        log.info(f"Type: {doc.get('type')} | Date: {doc.get('date')}")

        # Rate limit between Gemini calls
        if i > 0:
            log.info("  ⏳ Waiting 13s (rate limit) ...")
            time.sleep(13)

        analysis = analyze_with_gemini(doc)
        if not analysis:
            log.warning("  Skipping — analysis failed")
            continue

        score = analysis.get("relevance_score", 0)
        category = analysis.get("category", "?")
        log.info(f"  Relevance: {score}/10 | Category: {category}")
        log.info(f"  Who cares: {', '.join(analysis.get('who_cares', []))}")
        log.info(f"  AR Impact: {analysis.get('ar_impact', 'N/A')}")
        if analysis.get("compliance_deadline"):
            log.info(f"  ⚠ Deadline: {analysis['compliance_deadline']}")
        log.info(f"  Summary: {analysis.get('summary', 'N/A')}")

        if score < MIN_SCORE_TO_POST:
            log.info(f"  Below threshold ({MIN_SCORE_TO_POST}), skipping.")
            continue

        # Post
        if dry_run:
            log.info("  [DRY RUN] Would post:")
            if use_thread and analysis.get("thread"):
                for j, t in enumerate(analysis["thread"]):
                    log.info(f"    [{j+1}] {strip_emojis(t)}")
            else:
                log.info(f"    {strip_emojis(analysis.get('tweet', 'N/A'))}")
        else:
            success = False
            if use_thread and analysis.get("thread"):
                success = post_thread(tw_client, analysis["thread"])
            else:
                tweet_text = analysis.get("tweet", "")
                if tweet_text:
                    success = post_tweet(tw_client, tweet_text) is not None

            if success:
                posted.add(doc_id)
                posted_count += 1

    save_posted(posted)
    log.info(f"\n{'='*60}")
    log.info(f"Run complete. Posted {posted_count} new tweet(s).")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="B2B Credit & AR Regulatory Watchdog — auto-post to X/Twitter"
    )
    parser.add_argument("--dry-run", action="store_true",
        help="Preview without posting")
    parser.add_argument("--thread", action="store_true",
        help="Post as 4-tweet threads instead of single tweets")
    parser.add_argument("--lookback", type=int, default=None,
        help=f"Days to look back (default: {LOOKBACK_DAYS})")
    parser.add_argument("--min-score", type=int, default=None,
        help=f"Min relevance score 1-10 (default: {MIN_SCORE_TO_POST})")
    args = parser.parse_args()

    if args.lookback is not None:
        LOOKBACK_DAYS = args.lookback
    if args.min_score is not None:
        MIN_SCORE_TO_POST = args.min_score

    run(dry_run=args.dry_run, use_thread=args.thread)