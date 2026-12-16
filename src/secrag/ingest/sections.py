"""Split a 10-K (as markdown/plain text) into its Items (1, 1A, 1B, 7, 7A, 8 ...).

10-Ks list every Item in a table of contents AND again as real headings, so the same Item id
matches twice. The TOC match spans only a few characters, so for each Item we keep the
occurrence with the longest span.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ITEM_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity", "2": "Properties", "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures", "5": "Market for Registrant's Common Equity",
    "6": "Reserved", "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants", "9A": "Controls and Procedures",
    "9B": "Other Information", "9C": "Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation", "12": "Security Ownership",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services", "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
# longest ids first so "10" is not read as "1" and "7A" not as "7"
_IDS = "|".join(sorted(ITEM_TITLES, key=len, reverse=True))
ITEM_RE = re.compile(
    rf"^[ \t]*(?:\#{{1,6}}[ \t]*)?(?:\*\*|__)?[ \t]*item[ \t]+({_IDS})(?![0-9A-Za-z])",
    re.IGNORECASE | re.MULTILINE,
)
MIN_SECTION_CHARS = 300  # drops TOC entries


@dataclass
class Section:
    item: str
    title: str
    text: str


def split_items(text: str) -> list[Section]:
    matches = [(m.start(), m.group(1).upper()) for m in ITEM_RE.finditer(text)]
    if not matches:
        return [Section("FULL", "Full document", text.strip())]

    spans: list[tuple[int, int, str]] = []
    for i, (start, item) in enumerate(matches):
        end = matches[i + 1][0] if i + 1 < len(matches) else len(text)
        spans.append((start, end, item))

    best: dict[str, tuple[int, int]] = {}
    for start, end, item in spans:
        if item not in best or (end - start) > (best[item][1] - best[item][0]):
            best[item] = (start, end)

    sections = [
        Section(item, ITEM_TITLES[item], text[s:e].strip())
        for item, (s, e) in sorted(best.items(), key=lambda kv: kv[1][0])
        if (e - s) >= MIN_SECTION_CHARS
    ]
    return sections or [Section("FULL", "Full document", text.strip())]
