"""Rule-based query understanding for English / Hindi (Roman) / Hinglish text.

Turns a free-text message into a structured profile:
    {"age": int|None, "income": int|None (annual INR), "state": str|None,
     "gender": "female"|"male"|None, "social_category": str|None,
     "occupation": str|None}

This is the baseline. The README explains how to replace it with a fine-tuned
code-mixed NER / classifier model and compare the two in evaluation.
"""
import re
from typing import Optional

STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Delhi", "Goa",
    "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal", "Jammu and Kashmir",
]

# short forms / alternate spellings -> canonical state
STATE_ALIASES = {
    "mp": "Madhya Pradesh", "m.p.": "Madhya Pradesh", "ap": "Andhra Pradesh",
    "hp": "Himachal Pradesh", "tn": "Tamil Nadu", "wb": "West Bengal", "uk": "Uttarakhand",
    "j&k": "Jammu and Kashmir", "orissa": "Odisha", "new delhi": "Delhi",
    "bengal": "West Bengal", "up": "Uttar Pradesh",
}

GENDER_FEMALE = r"\b(female|woman|women|girl|ladki|ladkiyan|mahila|aurat|beti|bahu|lady|she|meri\s+beti)\b"
GENDER_MALE = r"\b(male|man|boy|ladka|aadmi|purush|he)\b"

CATEGORY_PATTERNS = [
    ("SC", r"\b(sc|scheduled\s+caste|dalit)\b"),
    ("ST", r"\b(st|scheduled\s+tribe|adivasi|tribal)\b"),
    ("OBC", r"\b(obc|other\s+backward)\b"),
    ("EWS", r"\bews\b"),
    ("General", r"\b(general|gen)\s+(category|caste|catagory)\b|\bgeneral\b$"),
]

OCCUPATION_PATTERNS = [
    ("farmer", r"\b(farmer|kisan|kheti|khet|agricultur\w*|cultivat\w*)\b"),
    ("student", r"\b(student|vidyarthi|chhatra|chatra|padh(?:ta|ti|ai)?|college|school|studying)\b"),
    ("unemployed", r"\b(unemployed|berozgar|berojgar|jobless|no\s+job|job\s+(?:chahiye|nahi)|naukri\s+(?:chahiye|nahi)|looking\s+for\s+(?:a\s+)?job)\b"),
    ("entrepreneur", r"\b(business|vyapar|vyapari|dukaan|dukan|shop|startup|entrepreneur|udyami|self[- ]employed)\b"),
    ("artisan", r"\b(artisan|karigar|carpenter|barhai|potter|kumhar|blacksmith|lohar|tailor|darzi|cobbler|mochi)\b"),
    ("vendor", r"\b(street\s+vendor|vendor|thela|rehri|pherivala|hawker)\b"),
    ("worker", r"\b(worker|labou?rer|mazdoor|majdoor|mazdur|daily\s+wage|driver|unorganised|unorganized)\b"),
]

_LAKH = r"(?:lakh|lakhs|lac|lacs|lkh)"
_CRORE = r"(?:crore|crores|cr)"
_THOUSAND = r"(?:thousand|hazaar|hazar|hajar|k)"


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_age(text: str) -> Optional[int]:
    t = text.lower()
    patterns = [
        r"\b(?:age|umar|umra|aayu|उम्र)\b\D{0,12}?(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years?|yrs?|yr|saal|sal|baras|varsh)\b",
        r"\b(\d{1,3})\s*(?:age|aged)\b",
        r"\b(\d{1,3})\s*(?:ka|ki|ke)\s+(?:hoon|hun|hu|hai|hu)\b",
        r"\bi\s*(?:am|m)\s*(\d{1,3})\b",
        r"\bmain\s+(\d{1,3})\b",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            age = int(m.group(1))
            if 0 < age < 110:
                return age
    return None


def parse_income(text: str) -> Optional[int]:
    t = text.lower().replace("₹", " rs ").replace("rs.", "rs")
    monthly = bool(re.search(r"\b(per\s+month|monthly|mahina|mahine|maasik|a\s+month|/month|pm)\b", t))
    value = None

    m = re.search(rf"(\d+(?:\.\d+)?)\s*{_CRORE}\b", t)
    if m:
        value = float(m.group(1)) * 10_000_000
    if value is None:
        # compound form: "1 lakh 20 hazaar", "2 lakh and 50 thousand"
        m = re.search(rf"(\d+(?:\.\d+)?)\s*{_LAKH}\s*(?:and\s*|aur\s*)?(\d+(?:\.\d+)?)\s*{_THOUSAND}\b", t)
        if m:
            value = float(m.group(1)) * 100_000 + float(m.group(2)) * 1_000
    if value is None:
        m = re.search(rf"(\d+(?:\.\d+)?)\s*{_LAKH}\b", t)
        if m:
            value = float(m.group(1)) * 100_000
    if value is None and re.search(r"(income|salary|aay|aamdani|kamai|earn|family|annual|per\s+annum|lpa|p\.a)", t):
        # shorthand "2.5L", "3 LPA" (only trusted when the sentence is clearly about income)
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:l|lpa)\b", t)
        if m:
            value = float(m.group(1)) * 100_000
    if value is None:
        m = re.search(rf"(\d+(?:\.\d+)?)\s*{_THOUSAND}\b", t)
        if m and re.search(r"(income|salary|aay|aamdani|kamai|earn|tankhwah|family)", t):
            value = float(m.group(1)) * 1_000
    if value is None:
        # plain number near an income keyword, e.g. "income 200000" or "income of rs 2,50,000"
        m = re.search(
            r"(?:income|salary|aay|aamdani|kamai|earn\w*|tankhwah|rs|inr)\D{0,15}?(\d[\d,]{3,})", t)
        if m:
            value = _num(m.group(1))
    if value is None:
        return None
    if monthly:
        value *= 12
    return int(round(value))


def parse_state(text: str) -> Optional[str]:
    t = text.lower()
    for s in STATES:
        if re.search(rf"\b{s.lower()}\b", t):
            return s
    # "UP" is only trusted when written in capitals or followed by a Hindi postposition,
    # so the English word "up" is not read as Uttar Pradesh.
    if re.search(r"\bUP\b", text) or re.search(r"\bup\s+(?:se|ka|ki|ke|mein|me)\b", t):
        return "Uttar Pradesh"
    for alias, canon in STATE_ALIASES.items():
        if alias == "up":
            continue
        if re.search(rf"(?<![\w&]){re.escape(alias)}(?![\w&])", t):
            return canon
    return None


def parse_gender(text: str) -> Optional[str]:
    t = text.lower()
    f = re.search(GENDER_FEMALE, t)
    m = re.search(GENDER_MALE, t)
    if f and not m:
        return "female"
    if m and not f:
        return "male"
    # Hindi verb agreement: "rehti hu" / "padhti hoon" (feminine) vs "rehta hu" (masculine)
    fem_verb = re.search(r"\b[a-z]{3,}ti\s+(?:hu|hun|hoon)\b", t)
    masc_verb = re.search(r"\b[a-z]{3,}ta\s+(?:hu|hun|hoon)\b", t)
    if fem_verb and not masc_verb:
        return "female"
    if masc_verb and not fem_verb:
        return "male"
    if re.search(r"\b(hoon|hun|hu)\b", t):
        if re.search(r"\b(ladki|mahila|aurat)\s+(?:hoon|hun|hu)\b", t):
            return "female"
        if re.search(r"\b(ladka|aadmi)\s+(?:hoon|hun|hu)\b", t):
            return "male"
    return None


def parse_category(text: str) -> Optional[str]:
    t = text.lower().strip()
    for name, pat in CATEGORY_PATTERNS:
        if re.search(pat, t):
            return name
    return None


def parse_occupation(text: str) -> Optional[str]:
    t = text.lower()
    # entrepreneur/vendor/artisan are more specific than generic words, so check them first
    order = ["vendor", "artisan", "farmer", "entrepreneur", "unemployed", "student", "worker"]
    table = dict(OCCUPATION_PATTERNS)
    for name in order:
        if re.search(table[name], t):
            return name
    return None


def parse_query(text: str) -> dict:
    return {
        "age": parse_age(text),
        "income": parse_income(text),
        "state": parse_state(text),
        "gender": parse_gender(text),
        "social_category": parse_category(text),
        "occupation": parse_occupation(text),
    }


if __name__ == "__main__":
    import json
    import sys
    q = " ".join(sys.argv[1:]) or "meri age 24 hai, family income 2 lakh, UP se hoon, kya scholarship milegi?"
    print(json.dumps(parse_query(q), indent=2, ensure_ascii=False))
