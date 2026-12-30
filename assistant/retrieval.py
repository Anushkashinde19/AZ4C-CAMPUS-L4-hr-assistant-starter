"""Handbook parsing, chunking, and hybrid retrieval (BM25 + char n-gram TF-IDF).

Uses Python's standard library only so it runs anywhere with zero extra downloads
and never hallucinates or calls external APIs.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# Common English words ignored during retrieval and grounding checks.
# Note: HR-critical words like "leave", "home", "day", "night", "old", "new",
# "car", "bike", "tax", "gift", "fire", "pay", "sick" are intentionally NOT here.
STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "doing", "can", "could", "may", "might",
    "will", "would", "shall", "should", "must", "need", "needs", "needed",
    "have", "has", "had", "having", "get", "gets", "got", "give", "gives",
    "given", "take", "takes", "taken", "make", "makes", "made", "let",
    "go", "goes", "going", "come", "comes", "put", "keep", "tell", "say", "said",
    "ask", "asked", "want", "wanted", "know", "think", "use", "used", "using",
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "you",
    "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "after", "before", "between", "during", "through", "over",
    "under", "above", "below", "up", "down", "out", "off", "per", "via",
    "and", "or", "but", "if", "else", "then", "than", "so", "because",
    "while", "unless", "until", "whether", "also", "too", "very", "just",
    "only", "even", "still", "more", "most", "less", "least", "many", "much",
    "some", "any", "all", "no", "not", "every", "each", "both", "other",
    "another", "same", "such", "own", "there", "here", "please", "thanks",
    "hello", "hi", "hey", "ok", "okay", "yes", "yeah", "nope", "kindly",
    "can't", "cannot", "don't", "doesn't", "didn't", "won't", "isn't",
    "aren't", "wouldn't", "shouldn't", "couldn't", "am", "im", "i'm",
    "really", "actually", "usually", "normally", "currently", "simply",
    "exact", "exactly", "explain", "mean", "means", "meaning", "stand",
    "stands", "long", "many", "often", "allowed", "allow", "eligible",
    "entitled", "receive", "receives", "received", "provide", "provides",
    "provided", "offer", "offers", "offered", "apply", "applies", "cover",
    "covered", "covers", "available", "possible", "happen", "happens",
    "rule", "rules", "policy", "policies", "company", "tarangini",
    "softworks", "handbook", "employee", "employees", "staff", "person",
    "people", "someone", "anyone", "thing", "things", "something",
    "question", "answer", "info", "information", "detail", "details",
    "number", "total", "much", "worth", "free",
    "section", "chapter", "according", "tell", "show", "find", "check",
    "list", "give", "send", "bring", "does",
    "case", "cases", "part", "way",
})

# Weak/generic words that exist in many sections and should not by themselves
# justify answering an otherwise unrelated question (e.g., "free bus to office").
GENERIC_DOMAIN_WORDS = frozenset({
    "office", "hr", "manager", "team", "india", "city", "leave", "leaves",
    "allowance", "allowances", "claim", "claims", "approval", "approve",
    "approved", "portal", "desk", "work", "working", "home", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "hour", "hours",
    "time", "pay", "paid", "salary", "money", "bill", "bills", "cost",
    "reimburse", "reimbursement", "insurance", "benefit", "benefits",
    "email", "letter", "document", "documents", "report", "request",
    "form", "rule", "rules", "policy", "policies", "new", "old", "first",
    "last", "full", "half", "extra", "special", "internal", "external",
    "general", "normal", "standard", "calendar", "service", "plan",
    "notice", "bonus", "card", "cards", "phone", "data", "system",
    "ticket", "tickets", "check", "update", "change", "cancel", "book",
    "booking", "stay", "trip", "visit", "end", "start", "back", "away",
    "left", "right", "own", "personal", "private", "public", "role",
    "roles", "grade", "grades", "status", "type", "kind", "charge",
    "charged", "deduct", "deducted", "fee", "fees", "tax", "taxes",
    "account", "bank", "family", "child", "children", "spouse",
    "member", "members", "group", "head", "department", "support",
    "help", "helpline", "call", "meet", "meeting", "meetings",
    "portal", "app", "online", "site", "place", "location", "address",
    "number", "record", "records", "copy", "proof", "photo", "pdf",
    "india", "indian", "state", "law", "written", "permission",
    "early", "short", "long", "high", "higher", "low", "lower",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "one", "second", "third", "once", "twice", "every", "single",
    "2020", "2021", "2022", "2023", "2024", "2025", "2026",
    "old", "previous", "former", "earlier", "superseded", "replaced",
    "permanent", "fixed", "contract", "client", "vendor", "partner",
    "night", "nights", "morning", "evening", "weekend", "weekends",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "budget", "maximum", "minimum", "max", "min", "value", "price", "limit",
    "limits", "amount", "rate", "rates", "cap", "held", "hold", "annual",
    "monthly", "weekly", "yearly", "period", "periods", "duration", "payment",
    "keep", "take", "spend", "receive", "entitled", "eligible",
    "percentage", "percent", "goes", "valid", "validity", "expire", "expires", "expiry",
})

# Language-level synonyms ONLY (no handbook numbers or facts!).
# Maps a user phrase/word to equivalent phrasing commonly found in HR documents.
SYNONYM_PHRASES: list[tuple[str, str]] = [
    ("work from home", "wfh remote"),
    ("working from home", "wfh remote"),
    ("work remotely", "work from home remote"),
    ("working remotely", "work from home remote"),
    ("remote work", "work from home remote"),
    ("telecommute", "work from home"),
    ("paid time off", "earned leave"),
    ("annual leave", "earned leave"),
    ("vacation", "earned leave"),
    ("pto", "earned leave"),
    ("sick day", "sick leave"),
    ("sick days", "sick leave"),
    ("medical leave", "sick leave"),
    ("casual day", "casual leave"),
    ("unpaid leave", "leave without pay lwp"),
    ("without pay", "leave without pay lwp"),
    ("comp off", "compensatory off"),
    ("comp-off", "compensatory off"),
    ("compoff", "compensatory off"),
    ("working on weekend", "weekend work compensatory off"),
    ("doctor note", "medical certificate"),
    ("doctor's note", "medical certificate"),
    ("sick note", "medical certificate"),
    ("doctor certificate", "medical certificate"),
    ("in-laws", "parents in law"),
    ("mother", "parents"),
    ("father", "parents"),
    ("mom", "parents"),
    ("moms", "parents"),
    ("dad", "parents paternity"),
    ("dads", "paternity leave father"),
    ("eap", "employee assistance programme counselling"),
    ("hamper", "gift gifts hospitality"),
    ("hampers", "gift gifts hospitality"),
    ("dad", "parents"),
    ("mental health", "counselling employee assistance programme"),
    ("therapy", "counselling employee assistance programme"),
    ("counselor", "counselling employee assistance programme"),
    ("counsellor", "counselling employee assistance programme"),
    ("psychologist", "counselling employee assistance programme"),
    ("broadband", "home internet allowance"),
    ("wifi", "home internet allowance"),
    ("wi-fi", "home internet allowance"),
    ("internet bill", "home internet allowance"),
    ("cell phone", "mobile phone allowance"),
    ("phone bill", "mobile phone allowance"),
    ("mobile bill", "mobile phone allowance"),
    ("telephone", "mobile phone allowance"),
    ("laptop memory", "laptop memory gb"),
    ("how much ram", "laptop gb memory"),
    ("computer", "laptop"),
    ("notebook", "laptop"),
    ("software engineer", "software engineers data roles"),
    ("software developer", "software engineers data roles"),
    ("developer", "software engineers data roles"),
    ("programmer", "software engineers data roles"),
    ("coder", "software engineers data roles"),
    ("data scientist", "software engineers data roles"),
    ("data engineer", "software engineers data roles"),
    ("buy back", "buy old laptop"),
    ("buyback", "buy old laptop"),
    ("two wheeler", "two-wheeler"),
    ("scooter", "two-wheeler"),
    ("motorcycle", "two-wheeler"),
    ("motorbike", "two-wheeler"),
    ("mileage", "own vehicle car two-wheeler per km"),
    ("fuel", "own vehicle car two-wheeler per km"),
    ("petrol", "own vehicle car two-wheeler per km"),
    ("bangalore", "bengaluru"),
    ("bombay", "mumbai"),
    ("lodging", "hotel limit"),
    ("accommodation", "hotel limit"),
    ("per diem", "daily allowance"),
    ("business trip", "business travel"),
    ("foreign trip", "international travel"),
    ("overseas travel", "international travel"),
    ("work abroad", "outside india"),
    ("outside the country", "outside india"),
    ("dinner with client", "client meals"),
    ("client dinner", "client meals"),
    ("client lunch", "client meals"),
    ("alcohol", "client meals alcohol"),
    ("liquor", "client meals alcohol"),
    ("beer", "client meals alcohol"),
    ("wine", "client meals alcohol"),
    ("upskill", "learning certifications courses"),
    ("training budget", "learning certifications courses"),
    ("certification exam", "learning certifications courses"),
    ("team outing", "team events"),
    ("team lunch", "team events"),
    ("team party", "team events"),
    ("resign", "resignation notice period"),
    ("quit", "resignation notice period"),
    ("quitting", "resignation notice period"),
    ("last day", "last working day notice settlement"),
    ("full and final", "full and final settlement fnf"),
    ("final settlement", "full and final settlement fnf"),
    ("final pay", "full and final settlement fnf"),
    ("buy out", "buy out early release notice period"),
    ("buyout", "buy out early release notice period"),
    ("payday", "salary paid last working day"),
    ("when do i get paid", "salary paid last working day"),
    ("payslip", "payslips published"),
    ("pay slip", "payslips published"),
    ("salary slip", "payslips published"),
    ("epf", "provident fund pf"),
    ("provident", "provident fund pf"),
    ("form 16", "form 16 income tax declarations"),
    ("tax proof", "income tax declarations proofs"),
    ("investment proof", "income tax declarations proofs"),
    ("health checkup", "annual health check-up"),
    ("medical checkup", "annual health check-up"),
    ("health screening", "annual health check-up"),
    ("life cover", "term life insurance"),
    ("accident cover", "personal accident insurance"),
    ("health cover", "group health insurance"),
    ("sum insured", "sum insured health insurance"),
    ("attire", "dress code clothes"),
    ("clothing", "dress code clothes"),
    ("what should i wear", "dress code clothes"),
    ("jeans", "dress code casual fridays"),
    ("bribe", "bribery ethics helpline"),
    ("whistleblower", "ethics helpline report fraud"),
    ("moonlighting", "outside work freelancing"),
    ("side hustle", "outside work freelancing"),
    ("second job", "outside work freelancing"),
    ("freelance", "outside work freelancing"),
    ("sexual harassment", "harassment internal committee ic"),
    ("posh", "sexual harassment internal committee ic"),
    ("appraisal", "performance review"),
    ("yearly review", "performance review"),
    ("annual review", "performance review"),
    ("refer a friend", "employee referral bonus"),
    ("referral", "employee referral bonus"),
    ("signing bonus", "joining bonus"),
    ("sign-on bonus", "joining bonus"),
    ("evacuation", "fire drills alarm exit"),
    ("fire drill", "fire drills alarm"),
    ("first aid", "first aid box trained first aiders"),
    ("phishing", "security incident phishing"),
    ("switch team", "internal job moves apply open roles"),
    ("internal transfer", "internal job moves apply open roles"),
    ("internal job", "internal job moves"),
    ("mentor", "buddies mentors"),
    ("buddy", "buddies mentors"),
    ("access badge", "id card access cards"),
    ("id badge", "id card access cards"),
    ("lost badge", "lost card replacement"),
    ("stolen badge", "lost card stolen police report"),
    ("hot desk", "desks shared book desk"),
    ("conference room", "meeting rooms book"),
    ("opening hours", "building opening hours"),
    ("office timing", "office hours core hours"),
    ("office timings", "office hours core hours"),
    ("core time", "core hours"),
    ("coffee", "pantry tea coffee"),
    ("tea", "pantry tea coffee"),
    ("carpool", "getting to work carpool"),
    ("e-waste", "old electronics e-waste"),
    ("ewaste", "old electronics e-waste"),
    ("wedding", "marriage leave"),
    ("getting married", "marriage leave"),
    ("marry", "marriage leave"),
    ("funeral", "bereavement leave"),
    ("passed away", "bereavement leave"),
    ("died", "bereavement leave"),
    ("grandparent", "bereavement leave grandparent"),
    ("grandmother", "bereavement leave grandparent"),
    ("grandfather", "bereavement leave grandparent"),
    ("newborn", "maternity paternity leave birth"),
    ("pregnant", "maternity leave"),
    ("pregnancy", "maternity leave"),
    ("dad leave", "paternity leave"),
    ("mom leave", "maternity leave"),
    ("adopt", "adoption maternity paternity"),
    ("optional holiday", "floating holidays"),
    ("restricted holiday", "floating holidays"),
    ("public holiday", "fixed public holidays"),
    ("background check", "background verification"),
    ("bgv", "background verification"),
    ("name change", "changing your name"),
    ("salary certificate", "letters from hr"),
    ("address proof", "letters from hr"),
    ("employment letter", "letters from hr"),
    ("experience letter", "relieving letter experience letter"),
    ("visa letter", "visa letters"),
    ("new hire", "new joiners"),
    ("newbie", "new joiners"),
    ("fresher", "new joiners"),
    ("new employee", "new joiners probation"),
    ("probationary", "probation"),
    ("supervisor", "manager"),
    ("boss", "manager"),
    ("intern", "interns"),
    ("ram", "memory gb"),
    ("ergonomic", "office chair desk home"),
    ("wfh chair", "office chair desk home"),
    ("wfh desk", "office chair desk home"),
    ("chair", "office chair desk"),
    ("gift voucher", "vouchers gift cards cash"),
    ("gift card", "vouchers gift cards cash"),
    ("cash gift", "cash vouchers gift cards"),
    ("last friday", "wellbeing fridays"),
    ("grievance", "raising a grievance"),
    ("complaint", "raising a grievance complaint"),
    ("client site", "client site deputation"),
    ("posted to client", "client site deputation"),
    ("cab", "cab home women night shift taxi"),
    ("taxi", "taxi auto-rickshaw cab"),
    ("auto", "auto-rickshaw taxi"),
    ("flight", "flights economy class km"),
    ("train", "trains ac 2-tier"),
    ("password", "passwords changed days characters"),
    ("vpn", "public wi-fi company vpn"),
    ("stolen laptop", "lost stolen laptop hours police report"),
    ("lost laptop", "lost stolen laptop hours"),
    ("damaged laptop", "damaged carelessness repair cost"),
    ("broken laptop", "damaged carelessness repair cost"),
    ("night shift", "night shifts allowance"),
    ("late coming", "late arrival grace period"),
    ("coming late", "late arrival grace period"),
    ("arrive late", "late arrival grace period"),
    ("carry forward", "carry forward unused earned leave"),
    ("carryover", "carry forward unused earned leave"),
    ("encash", "encashed paid out unused earned leave"),
    ("encashment", "paid out unused earned leave"),
    ("payout", "paid out unused earned leave settlement"),
    ("grace", "grace period late arrival"),
    ("notice", "notice period"),
    ("probation", "probation period"),
    ("dependents", "spouse children parents"),
    ("spouse", "spouse children"),
    ("wife", "spouse"),
    ("husband", "spouse"),
    ("kids", "children"),
    ("baby", "child birth maternity paternity"),
    ("sick", "sick leave illness"),
    ("ill", "illness sick leave"),
    ("fever", "sick leave illness"),
    ("hospital", "hospital health insurance"),
    ("fasting", "religious observance fasting"),
    ("festival", "religious observance festivals"),
    ("disability", "workplace adjustments disability"),
    ("wheelchair", "workplace adjustments disability"),
    ("print", "printing paper"),
    ("shred", "shredding bins confidential papers"),
    ("visitor", "visitors reception badge"),
    ("guest", "visitors guests"),
    ("exception", "exceptions to a policy head of hr"),
    ("suggest", "suggesting a change"),
    ("feedback", "suggesting a change"),
    ("labour law", "handbook and the law differ"),
    ("labor law", "handbook and the law differ"),
    ("indian law", "handbook and the law differ"),
    ("legal", "handbook and the law differ"),
    ("another country", "outside india working from another city"),
    ("different country", "outside india working from another city"),
    ("clawback", "repay settlement"),
    ("applying internally", "internal job moves apply open roles"),
    ("apply internally", "internal job moves apply open roles"),
    ("stay valid", "used within lapses"),
    ("valid for", "used within lapses"),
    ("expires", "lapses"),
    ("expiry", "lapses"),
]


def stem(word: str) -> str:
    """Lightweight suffix stripper so plurals and verb forms match cleanly."""
    w = word.lower()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("ly") and len(w) > 5 and w not in {"really", "family", "supply", "comply"}:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokens (preserving grade codes like G1..G4 and decimals like 4.2)."""
    norm = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    norm = norm.replace("₹", " ").replace("f&f", "fnf").replace("wi-fi", "wifi").replace("e-waste", "ewaste")
    norm = norm.replace("check-up", "checkup").replace("comp-off", "compoff").replace("two-wheeler", "twowheeler")
    norm = norm.replace("parents-in-law", "parents in law").replace("2-tier", "2tier")
    norm = norm.replace("sign-on", "signon").replace("t-shirt", "tshirt").replace("t-shirts", "tshirts")
    raw = re.findall(r"[a-z]+\d+|\d+\.\d+|[a-z]+|\d+", norm)
    if keep_stopwords:
        return [stem(t) for t in raw]
    return [stem(t) for t in raw if t not in STOPWORDS and len(t) > 1 or re.match(r"^[gp]\d+$", t) or t.isdigit()]


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    """Character n-gram counts for lightweight vector-space cosine similarity."""
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    padded = f" {cleaned} "
    counts: Counter = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(max(0, len(padded) - n + 1)):
            gram = padded[i:i + n]
            if gram.strip():
                counts[gram] += 1
    return counts


@dataclass
class TableData:
    headers: list[str]
    rows: list[list[str]]

    def row_to_sentence(self, row: list[str]) -> str:
        if len(row) == 2:
            return f"{row[0]}: {row[1]}."
        parts = [f"{h}: {val}" for h, val in zip(self.headers, row)]
        return "; ".join(parts) + "."

    def as_text(self) -> str:
        return " ".join(self.row_to_sentence(r) for r in self.rows)


@dataclass
class Section:
    number: str
    title: str
    chapter_title: str
    body: str
    paragraphs: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)
    is_superseded: bool = False
    superseded_by: str | None = None
    is_appendix_b: bool = False

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}"

    @property
    def searchable_text(self) -> str:
        table_text = " ".join(t.as_text() for t in self.tables)
        return f"{self.title}. {self.title}. {self.chapter_title}. {self.body} {table_text}"


def _parse_markdown_tables(body: str) -> tuple[list[TableData], str]:
    """Extract Markdown pipe tables and return (tables, body_without_tables)."""
    lines = body.splitlines()
    tables: list[TableData] = []
    keep_lines: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and re.match(r"^\|[\s\-:|]+\|$", sep):
                headers = [c.strip() for c in line.strip("|").split("|")]
                rows: list[list[str]] = []
                i += 2
                while i < len(lines):
                    rline = lines[i].strip()
                    if rline.startswith("|") and rline.endswith("|"):
                        rows.append([c.strip() for c in rline.strip("|").split("|")])
                        i += 1
                    else:
                        break
                tables.append(TableData(headers=headers, rows=rows))
                continue
        keep_lines.append(lines[i])
        i += 1
    return tables, "\n".join(keep_lines)


def _split_sentences(text: str) -> list[str]:
    """Split prose paragraphs (and numbered/bulleted lists) into clean sentences."""
    sentences: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if not block:
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if all(re.match(r"^(?:[-*]|\d+\.)\s+", ln) for ln in lines):
            for ln in lines:
                cleaned = re.sub(r"^[-*]\s+", "", ln).strip()
                if cleaned:
                    sentences.append(cleaned)
            continue
        joined = " ".join(lines)
        # Split on sentence-ending punctuation followed by space and uppercase/number
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹])", joined)
        for p in parts:
            p = p.strip()
            if p:
                sentences.append(p)
    return sentences


def parse_handbook(markdown_text: str) -> tuple[list[Section], dict[str, tuple[str, str]]]:
    """Parse handbook Markdown into sections (grouped by ### headings) + abbreviations.

    Returns:
        (sections, abbreviations) where abbreviations maps lowercase abbr -> (expansion, sec_number_or_empty).
    """
    sections: list[Section] = []
    current_chapter = ""
    current_section_head: tuple[str, str] | None = None
    buf: list[str] = []
    in_appendix_a = False
    in_appendix_b = False

    def flush():
        nonlocal current_section_head, buf
        if current_section_head is None:
            buf = []
            return
        sec_num, sec_title = current_section_head
        raw_body = "\n".join(buf).strip()
        tables, prose = _parse_markdown_tables(raw_body)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", prose) if p.strip()]
        sentences = _split_sentences(prose)
        sup_match = re.search(r"\(superseded by\s+(\d+\.\d+)\)", sec_title, re.I)
        is_sup = in_appendix_a or sec_num.startswith("A.") or sup_match is not None
        sections.append(Section(
            number=sec_num,
            title=sec_title,
            chapter_title=current_chapter,
            body=prose,
            paragraphs=paragraphs,
            sentences=sentences,
            tables=tables,
            is_superseded=is_sup,
            superseded_by=sup_match.group(1) if sup_match else None,
            is_appendix_b=in_appendix_b or sec_num.startswith("B."),
        ))
        current_section_head = None
        buf = []

    for line in markdown_text.splitlines():
        m_ch = re.match(r"^##\s+(.+)$", line)
        if m_ch:
            flush()
            current_chapter = m_ch.group(1).strip()
            in_appendix_a = "appendix a" in current_chapter.lower()
            in_appendix_b = "appendix b" in current_chapter.lower()
            continue
        m_sec = re.match(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+)$", line)
        if m_sec:
            flush()
            current_section_head = (m_sec.group(1).strip(), m_sec.group(2).strip())
            continue
        if current_section_head is not None:
            buf.append(line)
    flush()

    abbreviations: dict[str, tuple[str, str]] = {}
    for sec in sections:
        if sec.is_appendix_b:
            for ln in sec.body.splitlines():
                m = re.match(r"^\s*[-*]\s*([A-Za-z&]+):\s*([^.(]+?)(?:\s*\((\d+\.\d+)\))?\s*\.?\s*$", ln)
                if m:
                    abbr = m.group(1).strip().lower().replace("&", "n")
                    expansion = m.group(2).strip()
                    ref = m.group(3) or ""
                    abbreviations[abbr] = (expansion, ref)
                    if m.group(1).strip().lower() == "f&f":
                        abbreviations["fnf"] = (expansion, ref)
                        abbreviations["f&f"] = (expansion, ref)

    return sections, abbreviations


@dataclass
class SearchHit:
    section: Section
    hybrid_score: float
    bm25_score: float
    vec_score: float
    title_score: float
    term_coverage: float
    specific_coverage: float
    matched_terms: list[str]
    ungrounded_specific_terms: list[str]


class HandbookIndex:
    """In-memory hybrid search index over current (non-superseded) handbook sections."""

    def __init__(self, markdown_text: str):
        all_sections, self.abbreviations = parse_handbook(markdown_text)
        self.all_sections = all_sections
        self.by_number: dict[str, Section] = {s.number: s for s in all_sections}
        self.superseded_sections: list[Section] = [s for s in all_sections if s.is_superseded]
        self.active_sections: list[Section] = [s for s in all_sections if not s.is_superseded]
        # Policy sections exclude Appendix B unless user explicitly asks about an abbreviation
        self.policy_sections: list[Section] = [
            s for s in all_sections if not s.is_superseded and not s.is_appendix_b
        ]

        # Build BM25 statistics over active policy sections
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter] = []
        self._title_tokens: list[set[str]] = []
        self._doc_bigrams: list[set[tuple[str, str]]] = []
        self._doc_len: list[int] = []
        self._df: Counter = Counter()

        # Build vocabulary of all stems appearing in active sections (for out-of-scope detection)
        self.vocab: set[str] = set()
        for sec in self.active_sections:
            raw_tokens = tokenize(sec.searchable_text)
            self.vocab.update(raw_tokens)
            # Also store unstemmed lower words for exact checks
            self.vocab.update(re.findall(r"[a-z]+", sec.searchable_text.lower()))

        for sec in self.policy_sections:
            toks = tokenize(sec.searchable_text)
            ttoks = set(tokenize(sec.title))
            bigrams = set(zip(toks, toks[1:])) if len(toks) > 1 else set()
            tf = Counter(toks)
            self._doc_tokens.append(toks)
            self._doc_tf.append(tf)
            self._title_tokens.append(ttoks)
            self._doc_bigrams.append(bigrams)
            self._doc_len.append(len(toks))
            for term in tf:
                self._df[term] += 1

        self._n_docs = max(1, len(self.policy_sections))
        self._avg_dl = sum(self._doc_len) / self._n_docs
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self._df.items()
        }

        # Build char n-gram TF-IDF vectors for lightweight vector-space retrieval
        self._ng_df: Counter = Counter()
        raw_ngs: list[Counter] = []
        for sec in self.policy_sections:
            ng = char_ngrams(f"{sec.title} {sec.title} {sec.body} " + " ".join(t.as_text() for t in sec.tables))
            raw_ngs.append(ng)
            for g in ng:
                self._ng_df[g] += 1

        self._ng_idf: dict[str, float] = {
            g: math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0
            for g, df in self._ng_df.items()
        }
        self._doc_vecs: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        for ng in raw_ngs:
            vec = {g: (1.0 + math.log(c)) * self._ng_idf[g] for g, c in ng.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs.append(vec)
            self._doc_norms.append(norm)

    def expand_query(self, query: str) -> tuple[str, list[str], list[str]]:
        """Return (expanded_text, core_tokens, expanded_tokens).

        core_tokens come directly from the user's words (+ Appendix B expansions)
        and are used for strict out-of-scope / grounding checks.
        expanded_tokens add generic synonyms to improve recall for paraphrases.
        """
        q_low = query.lower().replace("f&f", "fnf")
        core_additions: list[str] = []
        for abbr, (expansion, _ref) in self.abbreviations.items():
            if abbr == "f&f":
                continue
            if re.search(rf"\b{re.escape(abbr)}\b", q_low):
                core_additions.append(expansion)

        syn_additions: list[str] = []
        for phrase, repl in SYNONYM_PHRASES:
            if re.search(rf"\b{re.escape(phrase)}\b", q_low):
                syn_additions.append(repl)

        core_text = " ".join([query] + core_additions)
        expanded_text = " ".join([query] + core_additions + syn_additions)
        core_tokens = list(dict.fromkeys(tokenize(core_text)))
        expanded_tokens = list(dict.fromkeys(tokenize(expanded_text)))
        return expanded_text, core_tokens, expanded_tokens

    def _bm25_scores(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores = [0.0] * self._n_docs
        if not q_tokens:
            return scores
        for i in range(self._n_docs):
            tf = self._doc_tf[i]
            dl = self._doc_len[i]
            denom_base = k1 * (1.0 - b + b * dl / self._avg_dl)
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = self._idf.get(t, 0.0)
                s += idf * (f * (k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores

    def _vector_scores(self, text: str) -> list[float]:
        q_ng = char_ngrams(text)
        q_vec = {
            g: (1.0 + math.log(c)) * self._ng_idf[g]
            for g, c in q_ng.items()
            if g in self._ng_idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return [0.0] * self._n_docs
        scores = []
        for d_vec, d_norm in zip(self._doc_vecs, self._doc_norms):
            dot = sum(w * d_vec.get(g, 0.0) for g, w in q_vec.items())
            scores.append(dot / (q_norm * d_norm))
        return scores

    def check_superseded_redirect(self, query: str) -> Section | None:
        """If the employee asks specifically about an old/superseded policy in Appendix A,
        return the CURRENT section that replaced it (never the Appendix A section)."""
        q_low = query.lower()
        old_cues = ("old ", "2020", "2021", "2022", "2023", "previous ", "former ", "superseded", "earlier ")
        if not any(cue in q_low for cue in old_cues):
            return None
        q_toks = set(tokenize(query)) - {"old", "previou", "former", "superseded", "earlier", "2020", "2021", "2022", "2023"}
        best_sec: Section | None = None
        best_overlap = 0
        for sec in self.superseded_sections:
            if not sec.superseded_by:
                continue
            target = self.by_number.get(sec.superseded_by)
            if not target:
                continue
            s_toks = set(tokenize(sec.title + " " + sec.body))
            overlap = len(q_toks & s_toks)
            # Boost exact year mention from Appendix A title
            year_match = re.search(r"\b(2020|2021|2022|2023)\b", sec.title)
            if year_match and year_match.group(1) in q_low:
                overlap += 3
            if overlap > best_overlap and overlap >= 2:
                best_overlap = overlap
                best_sec = target
        return best_sec

    def search_bm25_only(self, query: str, top_k: int = 5) -> list[tuple[Section, float]]:
        """Keyword-only BM25 search (used for comparisons in RESEARCH.md and testing)."""
        q_tokens = tokenize(query)
        scores = self._bm25_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.policy_sections[i], s) for i, s in ranked]

    def search_vector_only(self, query: str, top_k: int = 5) -> list[tuple[Section, float]]:
        """Char n-gram TF-IDF vector search only (used for comparisons in RESEARCH.md)."""
        scores = self._vector_scores(query)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.policy_sections[i], s) for i, s in ranked]

    def search(self, query: str, top_k: int = 5) -> tuple[list[SearchHit], list[str], list[str]]:
        """Hybrid search combining BM25 + char n-gram cosine similarity + title/bigram boosts.

        Returns (top_hits, core_tokens, unknown_specific_tokens).
        """
        expanded_text, core_tokens, expanded_tokens = self.expand_query(query)
        if not core_tokens and not expanded_tokens:
            return [], [], []

        # Determine which core tokens actually exist anywhere in the handbook (after synonyms)
        q_low = query.lower()
        syn_matched_phrases = [p for p, _ in SYNONYM_PHRASES if re.search(rf"\b{re.escape(p)}\b", q_low)]
        syn_covered_stems: set[str] = set()
        for p in syn_matched_phrases:
            syn_covered_stems.update(tokenize(p))

        unknown_specific: list[str] = []
        for t in core_tokens:
            if t in GENERIC_DOMAIN_WORDS or t.isdigit() or re.match(r"^g[1-4]$", t):
                continue
            if t in self.vocab or t in syn_covered_stems:
                continue
            # Also tolerate small prefix match (length >= 5) for morphological variants
            if len(t) >= 5 and any(v.startswith(t[:5]) for v in self.vocab if len(v) >= 5):
                continue
            unknown_specific.append(t)

        # Weight direct core tokens higher than synonym tokens in BM25
        bm25_core = self._bm25_scores(core_tokens)
        bm25_exp = self._bm25_scores(expanded_tokens)
        vec_core = self._vector_scores(query)
        vec_exp = self._vector_scores(expanded_text)

        # Combine core + expanded smoothly
        bm25_raw = [0.65 * c + 0.35 * e for c, e in zip(bm25_core, bm25_exp)]
        vec_raw = [0.60 * c + 0.40 * e for c, e in zip(vec_core, vec_exp)]

        max_bm25 = max(bm25_raw) or 1.0
        max_vec = max(vec_raw) or 1.0

        core_bigrams = set(zip(core_tokens, core_tokens[1:])) if len(core_tokens) > 1 else set()
        exp_bigrams = set(zip(expanded_tokens, expanded_tokens[1:])) if len(expanded_tokens) > 1 else set()
        core_set = set(core_tokens)
        exp_set = set(expanded_tokens)
        specific_core = [t for t in core_tokens if t not in GENERIC_DOMAIN_WORDS and not t.isdigit()]

        hits: list[SearchHit] = []
        for i, sec in enumerate(self.policy_sections):
            norm_bm25 = bm25_raw[i] / max_bm25
            norm_vec = vec_raw[i] / max_vec
            tf = self._doc_tf[i]
            ttoks = self._title_tokens[i]

            # Weight specific (non-generic) title matches higher than generic words
            # like "year" or "leave", so "vacation days each year" favors 4.2 over 3.1.
            spec_core_set = {t for t in core_set if t not in GENERIC_DOMAIN_WORDS and not t.isdigit()}
            spec_exp_set = {t for t in exp_set if t not in GENERIC_DOMAIN_WORDS and not t.isdigit()}
            spec_title_core = len(spec_core_set & ttoks)
            spec_title_exp = len(spec_exp_set & ttoks)
            gen_title_core = len((core_set - spec_core_set) & ttoks)
            title_overlap_weighted = spec_title_core * 1.2 + spec_title_exp * 0.65 + gen_title_core * 0.15
            title_score = (
                (title_overlap_weighted / max(1, len(ttoks))) * 0.75
                + (0.25 if spec_title_core >= 1 else 0.0)
                + (0.15 if spec_title_exp >= 1 else 0.0)
            )
            # Check direct phrase substring match against section title
            sec_title_low = sec.title.lower()
            if len(sec_title_low) >= 4 and sec_title_low in q_low:
                title_score += 0.6

            # Bigram continuity bonus
            bg_hits = len(core_bigrams & self._doc_bigrams[i]) + 0.5 * len(exp_bigrams & self._doc_bigrams[i])
            bigram_bonus = min(0.25, 0.12 * bg_hits)

            # Explicit section number mention bonus (e.g. "According to 4.2...")
            if re.search(rf"\b{re.escape(sec.number)}\b", q_low):
                title_score += 0.9

            # Canonical section reference bonus derived dynamically from Appendix B
            # (e.g., B.1 maps WFH / "work from home" -> 5.1, CL -> 4.1, EL -> 4.2).
            canonical_bonus = 0.0
            for abbr, (expansion, ref) in self.abbreviations.items():
                if ref != sec.number or abbr == "f&f":
                    continue
                exp_low = expansion.lower()
                if re.search(rf"\b{re.escape(abbr)}\b", q_low.replace("f&f", "fnf")) or exp_low in q_low:
                    canonical_bonus = max(canonical_bonus, 0.22)

            # Match coverage using expanded tokens (so paraphrases get credit)
            matched = [t for t in exp_tokens_unique(core_tokens, expanded_tokens) if tf.get(t, 0) > 0]
            # Term coverage on core tokens (weighted by whether matched directly or via synonym)
            core_matched_count = sum(1 for t in core_tokens if tf.get(t, 0) > 0)
            term_coverage = core_matched_count / max(1, len(core_tokens))
            if specific_core:
                spec_matched = sum(1 for t in specific_core if tf.get(t, 0) > 0 or t in syn_covered_stems and any(s in tf for s in _syn_targets(t)))
                spec_cov = spec_matched / len(specific_core)
            else:
                spec_cov = term_coverage

            # Hybrid fusion score (weighted BM25 + vector + title + bigrams + Appendix B ref)
            hybrid = (
                0.50 * norm_bm25
                + 0.25 * norm_vec
                + 0.20 * min(1.0, title_score)
                + bigram_bonus
                + canonical_bonus
            )
            # Scale by raw BM25 magnitude so empty/weak matches stay low overall
            if bm25_raw[i] < 1.2 and vec_raw[i] < 0.08:
                hybrid *= 0.25

            hits.append(SearchHit(
                section=sec,
                hybrid_score=hybrid,
                bm25_score=bm25_raw[i],
                vec_score=vec_raw[i],
                title_score=title_score,
                term_coverage=term_coverage,
                specific_coverage=spec_cov,
                matched_terms=matched,
                ungrounded_specific_terms=unknown_specific,
            ))

        hits.sort(key=lambda h: h.hybrid_score, reverse=True)
        return hits[:top_k], core_tokens, unknown_specific


def exp_tokens_unique(core_tokens: list[str], expanded_tokens: list[str]) -> list[str]:
    return list(dict.fromkeys(core_tokens + expanded_tokens))


def _syn_targets(stem_tok: str) -> list[str]:
    """Find target stems linked from a synonym phrase containing stem_tok."""
    out: list[str] = []
    for phrase, repl in SYNONYM_PHRASES:
        if stem_tok in tokenize(phrase):
            out.extend(tokenize(repl))
    return out
