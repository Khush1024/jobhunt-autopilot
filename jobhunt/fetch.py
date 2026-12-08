"""Fetch jobs from public ATS APIs. No auth, no scraping, no ToS risk."""
from __future__ import annotations

import html
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from typing import Any, Iterable
from urllib.parse import quote

import requests

UA = {"User-Agent": "jobhunt/1.0 (personal job search agent)"}
TIMEOUT = (5, 15)

# Keep giant global SmartRecruiters & Workday boards fast by pre-filtering to India.
# Set to None / "" if you ever want to fetch all global postings instead.
SMARTRECRUITERS_COUNTRY = "in"
SMARTRECRUITERS_MAX_PAGES = 10   # up to 1,000 India postings per board
WORKDAY_SEARCH_TEXT = "India"
WORKDAY_MAX_PAGES = 15           # up to 300 India postings per board
BOARD_CONCURRENCY = 12           # parallel company boards in fetch_all

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n{3,}")
_INDIA_OR_REMOTE = re.compile(
    r"\b(india|in|bengaluru|bangalore|gurugram|gurgaon|noida|delhi|ncr|hyderabad|pune|chennai|mumbai|jaipur|remote)\b",
    re.I,
)

_THREAD_LOCAL = threading.local()
_PRINT_LOCK = threading.Lock()


def _get_thread_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<\s*(br|/p|/div|/li|/h[1-6])\s*/?>", "\n", text, flags=re.I)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = _WS.sub(" ", text)
    text = _NL.sub("\n\n", text)
    return text.strip()


@dataclass
class Job:
    job_id: str          # stable global id for dedupe: "<ats>:<slug>:<id>"
    ats: str
    company: str
    title: str
    location: str
    url: str
    description: str
    posted_at: str | None = None
    salary: str | None = None
    # filled in later by the pipeline
    score: float | None = None
    reason: str | None = None
    draft: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------
# Adapters. Each takes the raw JSON body and returns list[Job].
# Keeping parse separate from HTTP is what makes offline testing possible.
# --------------------------------------------------------------------------

def parse_greenhouse(slug: str, company: str, body: Any) -> list[Job]:
    out = []
    for j in (body or {}).get("jobs", []):
        loc = (j.get("location") or {}).get("name") or ""
        out.append(Job(
            job_id=f"greenhouse:{slug}:{j.get('id')}",
            ats="greenhouse",
            company=company,
            title=(j.get("title") or "").strip(),
            location=loc.strip(),
            url=j.get("absolute_url") or "",
            description=strip_html(j.get("content")),
            posted_at=j.get("updated_at") or j.get("first_published"),
        ))
    return out


def parse_lever(slug: str, company: str, body: Any) -> list[Job]:
    out = []
    for j in (body or []):
        cats = j.get("categories") or {}
        # Lever splits the JD across descriptionPlain + a `lists` array.
        chunks = [j.get("descriptionPlain") or strip_html(j.get("description"))]
        for lst in (j.get("lists") or []):
            chunks.append(str(lst.get("text") or ""))
            chunks.append(strip_html(lst.get("content")))
        chunks.append(j.get("additionalPlain") or strip_html(j.get("additional")))
        ts = j.get("createdAt")
        posted = None
        if isinstance(ts, (int, float)):
            posted = time.strftime("%Y-%m-%d", time.gmtime(ts / 1000))
        out.append(Job(
            job_id=f"lever:{slug}:{j.get('id')}",
            ats="lever",
            company=company,
            title=(j.get("text") or "").strip(),
            location=(cats.get("location") or "").strip(),
            url=j.get("hostedUrl") or j.get("applyUrl") or "",
            description="\n\n".join(c for c in chunks if c).strip(),
            posted_at=posted,
            salary=cats.get("commitment"),
        ))
    return out


def parse_ashby(slug: str, company: str, body: Any) -> list[Job]:
    out = []
    for j in (body or {}).get("jobs", []):
        if j.get("isListed") is False:
            continue
        comp = j.get("compensation") or {}
        salary = None
        summary = comp.get("compensationTierSummary") or comp.get("summaryComponents")
        if isinstance(summary, str):
            salary = summary
        out.append(Job(
            job_id=f"ashby:{slug}:{j.get('id')}",
            ats="ashby",
            company=company,
            title=(j.get("title") or "").strip(),
            location=(j.get("location") or "").strip(),
            url=j.get("jobUrl") or j.get("applyUrl") or "",
            description=(j.get("descriptionPlain") or strip_html(j.get("descriptionHtml")) or "").strip(),
            posted_at=j.get("publishedAt"),
            salary=salary,
        ))
    return out


def parse_smartrecruiters(slug: str, company: str, body: Any) -> list[Job]:
    """Parse one page from SmartRecruiters' public Posting API."""
    out = []
    for j in (body or {}).get("content", []):
        loc = j.get("location") or {}
        location = ", ".join(
            str(x) for x in (loc.get("city"), loc.get("region"), loc.get("country")) if x
        )
        out.append(Job(
            job_id=f"smartrecruiters:{slug}:{j.get('id') or j.get('uuid')}",
            ats="smartrecruiters",
            company=company,
            title=(j.get("name") or "").strip(),
            location=location,
            url=j.get("postingUrl") or j.get("applyUrl") or j.get("ref") or "",
            description="",  # list endpoint is intentionally lightweight; see fetch_smartrecruiters
            posted_at=j.get("releasedDate") or j.get("releasedAt"),
        ))
    return out


def _smartrecruiters_description(body: Any) -> str:
    """Flatten the useful job-ad sections from a SmartRecruiters detail response."""
    job_ad = (body or {}).get("jobAd") or {}
    sections = job_ad.get("sections") or {}
    chunks = []
    if isinstance(sections, dict):
        for section in sections.values():
            if isinstance(section, dict):
                value = section.get("text") or section.get("content") or ""
                if value:
                    chunks.append(strip_html(str(value)))
    return "\n\n".join(x for x in chunks if x)


def _enrich_smartrecruiters_job(
    base: str, job: Job, raw: dict[str, Any]
) -> Job:
    """Fetch one SmartRecruiters detail record; safe to run in a worker."""
    posting_id = raw.get("id") or raw.get("uuid")
    if not posting_id:
        return job
    try:
        sess = _get_thread_session()
        detail = sess.get(
            f"{base}/{quote(str(posting_id), safe='')}",
            headers=UA,
            timeout=(3, 6),
        )
        if detail.status_code == 200:
            data = detail.json()
            job.description = _smartrecruiters_description(data)
            job.url = data.get("postingUrl") or data.get("applyUrl") or job.url
            job.location = job.location or ", ".join(
                str(x) for x in (
                    (data.get("location") or {}).get("city"),
                    (data.get("location") or {}).get("region"),
                    (data.get("location") or {}).get("country"),
                ) if x
            )
        elif detail.status_code not in (404,):
            _log(f"  ! smartrecruiters/{posting_id} -> HTTP {detail.status_code}")
    except requests.RequestException as e:
        _log(f"  ! smartrecruiters/{posting_id} -> {type(e).__name__}: {e}")
    except (ValueError, TypeError) as e:
        _log(f"  ! smartrecruiters/{posting_id} -> invalid detail response: {e}")
    return job


def fetch_smartrecruiters(slug: str, company: str, session: requests.Session) -> list[Job]:
    """Fetch SmartRecruiters postings (India-filtered) and enrich descriptions."""
    out: list[Job] = []
    offset, limit = 0, 100
    base = f"https://api.smartrecruiters.com/v1/companies/{quote(slug, safe='')}/postings"
    for _ in range(SMARTRECRUITERS_MAX_PAGES):
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if SMARTRECRUITERS_COUNTRY:
            params["country"] = SMARTRECRUITERS_COUNTRY
        try:
            r = session.get(base, params=params, headers=UA, timeout=(5, 12))
            if r.status_code != 200:
                _log(f"  ! smartrecruiters/{slug} -> HTTP {r.status_code}")
                break
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            _log(f"  ! smartrecruiters/{slug} -> {type(e).__name__}: {e}")
            break

        raw_posts = body.get("content", []) or []
        page = parse_smartrecruiters(slug, company, body)
        if not page:
            break

        # Only fetch full job detail for India/Remote roles so we never waste
        # thousands of detail calls on out-of-region postings.
        to_enrich = [
            (job, raw) for job, raw in zip(page, raw_posts)
            if not job.location or _INDIA_OR_REMOTE.search(f"{job.location} {job.title}")
        ]
        if to_enrich:
            with ThreadPoolExecutor(max_workers=12) as pool:
                futures = [
                    pool.submit(_enrich_smartrecruiters_job, base, job, raw)
                    for job, raw in to_enrich
                ]
                for future in as_completed(futures):
                    try:
                        out.append(future.result())
                    except Exception as e:
                        _log(f"  ! smartrecruiters/{slug} detail -> {type(e).__name__}: {e}")

        offset += len(page)
        total = body.get("totalFound")
        if len(page) < limit or (isinstance(total, int) and offset >= total):
            break
    return out


def fetch_workday(slug: str, company: str, session: requests.Session) -> list[Job]:
    """Fetch a public Workday board. slug format: tenant|wdN|CareerSiteName."""
    parts = slug.split("|", 2)
    if len(parts) != 3 or not all(parts):
        _log(f"  ! workday/{slug} -> invalid slug; expected tenant|wdN|CareerSiteName")
        return []
    tenant, cluster, site = parts
    host = f"{tenant}.{cluster}.myworkdayjobs.com"
    endpoint = f"https://{host}/wday/cxs/{tenant}/{quote(site, safe='')}/jobs"
    out: list[Job] = []
    offset, limit = 0, 20
    headers = {
        **UA,
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Referer": f"https://{host}/en-US/{quote(site, safe='')}",
    }
    for _ in range(WORKDAY_MAX_PAGES):
        payload = {
            "appliedFacets": {},
            "limit": limit,
            "offset": offset,
            "searchText": WORKDAY_SEARCH_TEXT,
        }
        try:
            r = session.post(endpoint, json=payload, headers=headers, timeout=(5, 12))
            if r.status_code != 200:
                _log(f"  ! workday/{slug} -> HTTP {r.status_code}")
                break
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            _log(f"  ! workday/{slug} -> {type(e).__name__}: {e}")
            break
        postings = body.get("jobPostings") or []
        for j in postings:
            external_path = (j.get("externalPath") or "").strip()
            if external_path.startswith(("https://", "http://")):
                job_url = external_path
            elif external_path:
                site_prefix = f"/en-US/{quote(site, safe='')}"
                if external_path.startswith(site_prefix + "/") or external_path == site_prefix:
                    job_path = external_path
                elif re.match(r"^/[a-z]{2}-[A-Z]{2}/", external_path):
                    job_path = external_path
                elif external_path.startswith(f"/{site}/"):
                    job_path = "/en-US" + external_path
                else:
                    job_path = site_prefix + (external_path if external_path.startswith("/") else "/" + external_path)
                job_url = f"https://{host}{job_path}"
            else:
                job_url = f"https://{host}/en-US/{quote(site, safe='')}"
            out.append(Job(
                job_id=f"workday:{slug}:{external_path or j.get('title', '')}",
                ats="workday",
                company=company,
                title=(j.get("title") or "").strip(),
                location=(j.get("locationsText") or j.get("location") or "").strip(),
                url=job_url,
                description="\n".join(str(x) for x in (j.get("bulletFields") or []) if x),
                posted_at=j.get("postedOn"),
            ))
        offset += len(postings)
        total = body.get("total")
        if not postings or len(postings) < limit or (isinstance(total, int) and offset >= total):
            break
    return out


ENDPOINTS = {
    "greenhouse": ("https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true", parse_greenhouse),
    "lever":      ("https://api.lever.co/v0/postings/{slug}?mode=json", parse_lever),
    "ashby":      ("https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true", parse_ashby),
    "smartrecruiters": ("https://api.smartrecruiters.com/v1/companies/{slug}/postings", parse_smartrecruiters),
}


def fetch_board(ats: str, slug: str, company: str | None = None,
                session: requests.Session | None = None) -> list[Job]:
    """Hit one company's public board. Returns [] on any failure (never raises)."""
    sess = session or _get_thread_session()
    display_name = company or slug
    try:
        if ats == "workday":
            return fetch_workday(slug, display_name, sess)
        if ats == "smartrecruiters":
            return fetch_smartrecruiters(slug, display_name, sess)
        if ats not in ENDPOINTS:
            _log(f"  ! {ats}/{slug} -> unsupported ATS; skipping")
            return []
        url_tpl, parser = ENDPOINTS[ats]
        r = sess.get(url_tpl.format(slug=slug), headers=UA, timeout=TIMEOUT)
        if r.status_code != 200:
            _log(f"  ! {ats}/{slug} -> HTTP {r.status_code}")
            return []
        return parser(slug, display_name, r.json())
    except Exception as e:  # dead slug, rate limit, network blip
        _log(f"  ! {ats}/{slug} -> {type(e).__name__}: {e}")
        return []


def fetch_all(companies: Iterable[dict], sleep: float = 0.0) -> list[Job]:
    """Fetch all configured boards concurrently using thread-local HTTP sessions."""
    company_list = list(companies)
    jobs: list[Job] = []

    def _run_one(c: dict) -> list[Job]:
        got = fetch_board(c["ats"], c["slug"], c.get("name"), session=_get_thread_session())
        if got:
            _log(f"  {c.get('name') or c['slug']:<28} {len(got):>4} jobs  ({c['ats']})")
        if sleep:
            time.sleep(sleep)
        return got

    with ThreadPoolExecutor(max_workers=BOARD_CONCURRENCY) as pool:
        futures = [pool.submit(_run_one, c) for c in company_list]
        for future in as_completed(futures):
            try:
                jobs.extend(future.result())
            except Exception as e:
                _log(f"  ! board worker error -> {type(e).__name__}: {e}")
    return jobs