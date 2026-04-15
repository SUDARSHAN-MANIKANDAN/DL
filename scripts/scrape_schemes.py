import requests, json, csv, time, re
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString
from tqdm import tqdm

BASE_URL  = "https://projectsarthi.com"
DATA_DIR  = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DELAY_SEC = 1.0

SECTORS = {
    "agriculturerural-environment" : ("Agriculture & Rural Development",  822),
    "health-wellness"              : ("Healthcare & Social Welfare",       284),
    "social-welfare-empowerment"   : ("Healthcare & Social Welfare",      1458),
    "skills-employment"            : ("Employment & Skill Development",    370),
    "education-learning"           : ("Education & Scholarships",         1082),
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

session = requests.Session()
session.headers.update(HEADERS)

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U00002702-\U000027B0"
    "]+",
    flags=re.UNICODE,
)

def strip_emoji(text):
    return EMOJI_RE.sub("", text).strip(" :|📅🎯🏘️👤💰🏛️")

def clean(text):
    """Remove emojis and clean whitespace."""
    t = strip_emoji(text)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def fetch(url, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=20)
            r.raise_for_status()
            return r.text
        except Exception as e:
            print(f"  [warn] attempt {attempt+1}: {e}")
            time.sleep(2 ** attempt)
    return None


def parse_page(html, sector_label, slug):
    soup = BeautifulSoup(html, "html.parser")
    schemes = []
    seen = set()

    for h3 in soup.find_all("h3"):
        a = h3.find("a", href=lambda h: h and "/schemes/" in h)
        if not a:
            continue

        scheme_url = a["href"].strip()
        if scheme_url in seen:
            continue
        seen.add(scheme_url)

        name = a.get_text(strip=True)
        if not name:
            continue

        # ── Level: walk backwards for "Central" or "State" ──────────
        level = ""
        for sib in h3.previous_siblings:
            t = (sib.strip() if isinstance(sib, NavigableString)
                 else sib.get_text(strip=True) if hasattr(sib, "get_text") else "")
            if t in ("Central", "State"):
                level = t
                break
            if len(t) > 10:
                break

        # ── Description: first <p> after h3 ─────────────────────────
        desc = ""
        for sib in h3.next_siblings:
            if not hasattr(sib, "name"):
                continue
            if sib.name == "h3":
                break
            if sib.name == "p":
                t = sib.get_text(strip=True)
                if len(t) > 15:
                    desc = t[:300]
                    break

        # ── Tags + Ministry: collect all spans/text after h3 ────────
        raw_tags  = []
        ministry  = ""
        for sib in h3.next_siblings:
            if not hasattr(sib, "name"):
                continue
            if sib.name == "h3":
                break

            full_text = sib.get_text(strip=True)

            # Ministry detection
            if not ministry and ("Ministry" in full_text or "Department" in full_text):
                ministry = clean(full_text)[:100]

            # Grab individual spans for tags
            for span in sib.find_all("span"):
                t = clean(span.get_text(strip=True))
                if (2 < len(t) < 45
                        and t not in (name, desc, level, "Central", "State", ministry)
                        and "Ministry" not in t
                        and "Department" not in t):
                    raw_tags.append(t)

            # Also treat the sib itself if it's a span
            if sib.name == "span":
                t = clean(sib.get_text(strip=True))
                if 2 < len(t) < 45:
                    raw_tags.append(t)

        tags = " | ".join(list(dict.fromkeys(t for t in raw_tags if t))[:8])

        schemes.append({
            "sector"      : sector_label,
            "category"    : slug,
            "name"        : name,
            "level"       : level,
            "description" : desc,
            "ministry"    : ministry,
            "tags"        : tags,
            "url"         : scheme_url,
        })

    return schemes


def scrape():
    all_schemes = []

    for slug, (sector_label, approx_total) in SECTORS.items():
        total_pages = -(-approx_total // 10)
        print(f"\n[{sector_label}]  /{slug}/  (~{approx_total} schemes, {total_pages} pages)")
        before = len(all_schemes)

        for page_num in tqdm(range(1, total_pages + 1), desc="  Pages"):
            url = (
                f"{BASE_URL}/scheme-category/{slug}/"
                if page_num == 1
                else f"{BASE_URL}/scheme-category/{slug}/page/{page_num}/"
            )
            html = fetch(url)
            if not html:
                print(f"  [error] Failed page {page_num}, stopping.")
                break

            batch = parse_page(html, sector_label, slug)
            if not batch:
                print(f"  [warn] No schemes on page {page_num}, stopping.")
                break

            all_schemes.extend(batch)
            time.sleep(DELAY_SEC)

        print(f"  → {len(all_schemes) - before} schemes collected")

    print(f"\nTotal: {len(all_schemes)} schemes")

    json_path = DATA_DIR / "schemes_raw.json"
    json_path.write_text(json.dumps(all_schemes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✓ {json_path}")

    csv_path = DATA_DIR / "schemes.csv"
    fields = ["sector", "category", "name", "level", "description", "ministry", "tags", "url"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_schemes)
    print(f"✓ {csv_path}")

    return all_schemes


if __name__ == "__main__":
    scrape()