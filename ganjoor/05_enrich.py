"""
Production enrichment runner for ganjoor-data: extracts theme/keywords/key_phrases
for every poem with ContentType == "Verse" and 1 <= couplets <= 30 (prose excluded).

Resumable: appends to a JSONL checkpoint file. Only SUCCESSFUL entries count as "done" --
a poem that failed every provider is retried on the next pass, not skipped forever.
Multi-provider failover: tries each configured provider in order per poem, with retries
and backoff within each provider, before moving to the next. A permanent-looking error
(e.g. HTTP 402 insufficient credits) fails that provider immediately without wasting
retry/backoff time on it. The whole run loops in passes: after each pass, any poems still
failed are retried again (with a pause in between) until a pass makes no more progress or
MAX_PASSES is hit -- this is what drives the failure rate toward 0 rather than leaving a
fixed set of poems permanently stranded.

Usage:
    python ganjoor/05_enrich.py                 # full run, all poets
    ENRICH_WORKERS=6 python ganjoor/05_enrich.py # override total concurrent workers
    ENRICH_LIMIT=200 python ganjoor/05_enrich.py # process only the first 200 eligible poems (smoke test)
"""
import json, os, sys, time, threading
import requests
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = str(GANJOOR_DIR)
OUTDIR = str(WORK_DIR)

OUT_PATH = os.environ.get("ENRICH_OUT", f"{OUTDIR}/enrichment_output.jsonl")
LOG_PATH = os.environ.get("ENRICH_LOG", f"{OUTDIR}/enrichment_run.log")
FAILLOG_PATH = os.environ.get("ENRICH_FAILLOG", f"{OUTDIR}/enrichment_failures.jsonl")
WORKERS = int(os.environ.get("ENRICH_WORKERS", "4"))
LIMIT = int(os.environ.get("ENRICH_LIMIT", "0")) or None
POETS_FILTER = os.environ.get("ENRICH_POETS")  # comma-separated slugs, optional
MAX_PASSES = int(os.environ.get("ENRICH_MAX_PASSES", "6"))
PASS_PAUSE_SEC = int(os.environ.get("ENRICH_PASS_PAUSE", "90"))

PROMPT_TEMPLATE = """
Analyze the following Persian poem and extract:

1. Theme: the main theme or central subject, expressed as one concise phrase.
2. Keywords: 3-8 important Persian words representing the poem's central concepts.
3. Key phrases: 2-5 meaningful Persian phrases representing important ideas
   or expressions in the poem.

All extracted content must be in Persian. Use only information grounded in
the poem. Prefer specific and informative terms over generic or grammatical
words. The number of keywords and phrases should reflect the poem's length
and semantic richness; do not add items just to reach the maximum.

Return ONLY valid JSON:
{{
  "theme": "...",
  "keywords": ["..."],
  "key_phrases": ["..."]
}}

Poem:
{poem_text}
"""

# ---- provider config, in failover order ----
# Providers are read from ganjoor/providers.json (git-ignored; copy providers.example.json).
# Any OpenAI-compatible /chat/completions endpoint works. Keys are never stored in the
# file: each entry names an environment variable (`key_env`) that holds its key.
# The released annotations were produced with DeepSeek-V4-Flash, reasoning disabled.
PROVIDERS_PATH = os.environ.get("ENRICH_PROVIDERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "providers.json"))


def _load_providers():
    provs = json.load(open(PROVIDERS_PATH, encoding="utf-8"))
    for p in provs:
        p["key"] = os.environ[p.pop("key_env")]
        p.setdefault("max_tokens", 2000)
        p.setdefault("thinking_disabled", True)
        p.setdefault("timeout", 90)
        p.setdefault("attempts", 3)
        p.setdefault("backoff", [10, 30, 60])
    return provs


PROVIDERS = _load_providers() if __name__ == "__main__" else []

# error strings that mean "this provider won't succeed no matter how many times we retry
# right now" (out of credit/quota) -- fail fast to the next provider instead of burning
# backoff time. HTTP 401 is deliberately NOT here: some gateways return a transient 401
# when their own auth service times out, and that clears on a normal retry.
PERMANENT_ERROR_MARKERS = (
    "HTTP 402", "insufficient credit", "Insufficient credits",
    "insufficient balance", "insufficient_user_quota",
)

log_lock = threading.Lock()
write_lock = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with log_lock:
        print(line, flush=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def prune_failures_and_get_success_ids():
    """Rewrite OUT_PATH keeping only successful entries (dedup by poem_id, last success
    wins). Failed entries are dropped from the file so those poems get retried fresh --
    a failure must never be permanent just because it was logged once."""
    if not os.path.exists(OUT_PATH):
        return set()
    successes = {}
    n_dropped = 0
    with open(OUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("error") is None:
                successes[r["poem_id"]] = r
            else:
                n_dropped += 1
                with open(FAILLOG_PATH, "a", encoding="utf-8") as flog:
                    flog.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in successes.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if n_dropped:
        log(f"pruned {n_dropped} previously-failed entries for retry, kept {len(successes)} successes")
    return set(successes.keys())


def gather_candidates(done_ids):
    candidates = []
    poets_dir = os.path.join(ROOT, "poets")
    wanted_poets = set(POETS_FILTER.split(",")) if POETS_FILTER else None

    all_slugs = [s for s in os.listdir(poets_dir) if os.path.isdir(os.path.join(poets_dir, s))]
    priority_present = [s for s in PRIORITY_POETS if s in all_slugs]
    rest = sorted(s for s in all_slugs if s not in set(priority_present))
    poet_order = priority_present + rest  # famous poets first, then everyone else alphabetically

    for poet_slug in poet_order:
        if wanted_poets and poet_slug not in wanted_poets:
            continue
        poet_path = os.path.join(poets_dir, poet_slug)
        if not os.path.isdir(poet_path):
            continue
        for dirpath, dirnames, filenames in os.walk(poet_path):
            rel = os.path.relpath(dirpath, poet_path)
            for fn in filenames:
                if not fn.endswith(".json") or fn in ("_cat.json", "poet.json"):
                    continue
                fpath = os.path.join(dirpath, fn)
                book = fn[:-5] if rel == "." else rel.split(os.sep)[0]
                with open(fpath, encoding="utf-8") as f:
                    d = json.load(f)
                pid = d.get("Id")
                if pid in done_ids:
                    continue
                if d.get("ContentType") != "Verse":  # excludes prose + the 4 empty stubs
                    continue
                verses = d.get("Verses") or []
                cidx = set(v.get("CoupletIndex") for v in verses if v.get("CoupletIndex") is not None)
                couplets = len(cidx) if cidx else len(verses)
                if not (1 <= couplets <= 30):
                    continue
                sections = d.get("Sections") or []
                poem_text = "\n".join(s.get("PlainText", "") for s in sections).strip()
                if not poem_text:
                    continue
                candidates.append({
                    "poem_id": pid, "poet_slug": poet_slug, "book": book, "couplets": couplets,
                    "full_url": d.get("FullUrl"), "poem_text": poem_text,
                })
    return candidates


def call_provider(provider, prompt):
    body = {
        "model": provider["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": provider["max_tokens"],
    }
    if provider["thinking_disabled"]:
        body["thinking"] = {"type": "disabled"}
    resp = requests.post(
        provider["url"],
        headers={"Authorization": f"Bearer {provider['key']}", "Content-Type": "application/json"},
        json=body, timeout=provider["timeout"],
    )
    if resp.status_code == 429:
        raise RuntimeError("RATE_LIMIT")
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    if "choices" not in data:
        raise RuntimeError(f"NO_CHOICES: {json.dumps(data)[:200]}")
    choice = data["choices"][0]
    content = choice["message"].get("content")
    finish_reason = choice.get("finish_reason")
    usage = data.get("usage", {})
    if finish_reason == "length" or not content:
        raise RuntimeError("TRUNCATED_EMPTY")
    return content, usage


# Providers that share the load rather than act as backups: listed in `ENRICH_ROUND_ROBIN`
# (comma-separated names). Their order alternates by poem_id so all of them stay busy.
ROUND_ROBIN_NAMES = [n for n in os.environ.get("ENRICH_ROUND_ROBIN", "").split(",") if n]


def providers_for_poem(poem):
    primaries = [p for p in PROVIDERS if p["name"] in ROUND_ROBIN_NAMES]
    rest = [p for p in PROVIDERS if p["name"] not in ROUND_ROBIN_NAMES]
    if primaries and poem["poem_id"] % 2 == 1:
        primaries = list(reversed(primaries))
    return primaries + rest


def process_poem(poem):
    prompt = PROMPT_TEMPLATE.format(poem_text=poem["poem_text"])
    attempts_log = []
    for provider in providers_for_poem(poem):
        for attempt in range(provider["attempts"]):
            try:
                content, usage = call_provider(provider, prompt)
                return {
                    **{k: poem[k] for k in ("poem_id", "poet_slug", "book", "couplets", "full_url")},
                    "raw_content": content, "usage": usage, "provider": provider["name"],
                    "attempts_log": attempts_log, "error": None,
                }
            except RuntimeError as e:
                attempts_log.append(f"{provider['name']}#{attempt+1}:{e}")
                is_last_attempt = attempt == provider["attempts"] - 1
                if is_last_attempt or any(m in str(e) for m in PERMANENT_ERROR_MARKERS):
                    break  # nothing to gain sleeping before falling through to the next provider
                if str(e) == "RATE_LIMIT":
                    time.sleep(provider["backoff"][min(attempt, len(provider["backoff"])-1)])
                else:
                    time.sleep(2)
            except Exception as e:
                attempts_log.append(f"{provider['name']}#{attempt+1}:{e!r}")
                if attempt < provider["attempts"] - 1:
                    time.sleep(2)
    return {
        **{k: poem[k] for k in ("poem_id", "poet_slug", "book", "couplets", "full_url")},
        "raw_content": None, "usage": {}, "provider": None,
        "attempts_log": attempts_log, "error": "ALL_PROVIDERS_EXHAUSTED",
    }


def run_one_pass(pass_num, done_ids):
    candidates = gather_candidates(done_ids)
    if LIMIT:
        candidates = candidates[:LIMIT]
    log(f"--- pass {pass_num}: {len(candidates)} poems to attempt (workers={WORKERS}) ---")
    if not candidates:
        return 0, 0

    t_start = time.time()
    n_done = 0
    n_err = 0
    provider_counts = {}
    with open(OUT_PATH, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(process_poem, p): p for p in candidates}
            for fut in as_completed(futures):
                r = fut.result()
                n_done += 1
                if r["error"]:
                    n_err += 1
                else:
                    provider_counts[r["provider"]] = provider_counts.get(r["provider"], 0) + 1
                with write_lock:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    out_f.flush()
                if n_done % 25 == 0 or r["error"]:
                    elapsed = time.time() - t_start
                    rate = n_done / elapsed if elapsed else 0
                    remaining = len(candidates) - n_done
                    eta_h = (remaining / rate / 3600) if rate else float("inf")
                    status = "OK" if not r["error"] else f"FAILED:{r['attempts_log']}"
                    log(f"[pass {pass_num} {n_done}/{len(candidates)}] err={n_err} providers={provider_counts} "
                        f"rate={rate*3600:.0f}/hr eta={eta_h:.1f}h last_id={r['poem_id']} {status}")

    log(f"pass {pass_num} done. attempted={n_done} succeeded={n_done-n_err} failed={n_err} "
        f"providers={provider_counts} wall={time.time()-t_start:.0f}s")
    return n_done, n_err


def main():
    for pass_num in range(1, MAX_PASSES + 1):
        done_ids = prune_failures_and_get_success_ids()
        log(f"pass {pass_num}: {len(done_ids)} poems already succeeded")
        n_attempted, n_err = run_one_pass(pass_num, done_ids)
        if n_attempted == 0:
            log("no candidates left -- all done")
            break
        if n_err == 0:
            log("pass had zero failures -- done")
            break
        if pass_num < MAX_PASSES:
            log(f"pass {pass_num} left {n_err} failures, pausing {PASS_PAUSE_SEC}s before retry pass")
            time.sleep(PASS_PAUSE_SEC)
    else:
        final_ids = prune_failures_and_get_success_ids()
        log(f"MAX_PASSES ({MAX_PASSES}) reached. {len(final_ids)} poems succeeded overall; "
            f"remaining failures need attention (see attempts_log entries pruned each pass, "
            f"or rerun the script again later -- it always retries what hasn't succeeded yet).")


if __name__ == "__main__":
    main()
