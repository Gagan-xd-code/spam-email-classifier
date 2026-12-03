"""Rule-based phishing detection: suspicious links and common phishing patterns.
analyze(subject, body) -> {"score": 0-100, "findings": [{"severity", "text"}]}
"""
import re
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s<>\"')]+|www\.[^\s<>\"')]+", re.I)
ANCHOR_RE = re.compile(r"<a\s[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.I | re.S)
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy", "buff.ly"}
RISKY_TLDS = {"zip", "top", "xyz", "click", "tk", "ml", "ga", "cf", "gq", "work", "country", "link"}
BRANDS = ["paypal", "amazon", "microsoft", "apple", "google", "netflix", "facebook", "instagram", "dhl", "fedex"]
WEIGHT = {"high": 35, "medium": 20, "low": 10}

PATTERNS = [
    ("high", r"verify your (account|identity|password)|confirm your (account|identity|password)|update your (payment|billing)|login to (restore|unlock)", "Asks you to verify or confirm account details"),
    ("high", r"\b(ssn|social security|card number|cvv|pin code|one[- ]time (code|password))\b", "Asks for sensitive personal or payment details"),
    ("medium", r"account (has been |will be )?(suspended|locked|limited|closed|compromised)|unusual (sign[- ]in|activity)", "Threatens account suspension or reports unusual activity"),
    ("medium", r"within \d+ hours|immediately|urgent|act now|final notice|last warning", "Creates urgency"),
    ("low", r"dear (customer|user|client|member)|valued customer", "Uses a generic greeting"),
    ("low", r"\b(gift card|wire transfer|bitcoin|crypto)\b", "Mentions an untraceable payment method"),
]

def _host(url):
    url = url if url.lower().startswith("http") else "http://" + url
    return (urlparse(url).hostname or "").lower(), url

def _brand_ok(host, brand):
    return bool(re.search(rf"(^|\.){brand}\.(com|net|org|co\.[a-z]{{2}}|com\.[a-z]{{2}}|[a-z]{{2}})$", host))

def _check_url(raw):
    host, url = _host(raw)
    out, labels = [], host.split(".")
    shown = host or raw[:40]
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        out.append(("high", f"Link points to a raw IP address ({shown})"))
    if "@" in urlparse(url).netloc:
        out.append(("high", f"Link hides its real destination with an @ sign ({shown})"))
    if host in SHORTENERS:
        out.append(("medium", f"Link uses a URL shortener ({host}), which hides the destination"))
    if "xn--" in host:
        out.append(("high", f"Link uses a look-alike (punycode) domain ({host})"))
    if len(labels) > 4:
        out.append(("medium", f"Link has an unusually long chain of subdomains ({host})"))
    if labels[-1] in RISKY_TLDS:
        out.append(("medium", f"Link ends in a domain extension often used for abuse (.{labels[-1]})"))
    for b in BRANDS:
        if b in host and not _brand_ok(host, b):
            out.append(("high", f"Domain imitates {b.title()} but is not a {b.title()} domain ({host})"))
            break
    if url.lower().startswith("http://") and not out:
        out.append(("low", f"Link does not use HTTPS ({shown})"))
    return out

def analyze(subject, body):
    text = f"{subject}\n{body}"
    found, seen = [], set()
    def add(sev, msg):
        if msg not in seen:
            seen.add(msg); found.append({"severity": sev, "text": msg})
    for href, label in ANCHOR_RE.findall(text):
        shown = re.sub(r"<[^>]+>", "", label).strip()
        m = URL_RE.search(shown) or re.fullmatch(r"[\w.-]+\.[a-z]{2,}", shown, re.I)
        if m:
            h1, h2 = _host(m.group(0) if hasattr(m, "group") else shown)[0], _host(href)[0]
            if h1 and h2 and h1.removeprefix("www.") != h2.removeprefix("www."):
                add("high", f"Link text says {h1} but actually goes to {h2}")
    for raw in set(URL_RE.findall(text)) | {h for h, _ in ANCHOR_RE.findall(text)}:
        for sev, msg in _check_url(raw.rstrip(".,;")):
            add(sev, msg)
    for sev, pat, msg in PATTERNS:
        if re.search(pat, text, re.I):
            add(sev, msg)
    score = min(100, sum(WEIGHT[f["severity"]] for f in found))
    return {"score": score, "findings": found}
