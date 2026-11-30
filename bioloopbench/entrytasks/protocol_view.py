"""Evaluation-only projection. Private references are never used to remove method text."""
from collections import Counter
from hashlib import sha256
import re

from ..taskgen.corpus import parse_article, protocol_text


RULESET = "entry-protocol-v1"
RULES = ["exclude top-level and nested Troubleshooting sections before text flattening",
         "apply archived section ordering and configured length projection",
         "replace source DOI, PMCID and PMID literals; retain methods regardless of reference overlap",
         "flag ambiguous headings and literal source titles for review"]


def dataset_path(dataset, *parts):
    path = dataset
    for part in ("", *parts):
        path = path / part
        if path.is_symlink():
            raise ValueError("Linked dataset inputs are prohibited")
    return path


def derive(path, raw, task, max_chars):
    removed = []
    article = parse_article(path, xml_bytes=raw, removed_sections=removed, require_article_id=True)
    # parse_article supports legacy sources without an ID. Filename fallback
    # alone cannot establish article identity for a reviewed evaluation view.
    article_doi = article["doi"].strip()
    if (article["pmcid"] != task["pmcid"] or not article_doi or
            article_doi.casefold() != (task.get("doi") or "").strip().casefold()):
        raise ValueError("Cannot verify protocol XML article identity")
    text = protocol_text(article, max_chars)
    substitutions = {}
    for name, identifier in (("doi", article_doi), ("pmcid", task["pmcid"]), ("pmid", article["pmid"])):
        if identifier:
            pattern = r"(?<![\w])" + re.escape(identifier) + r"(?![\w])"
            text, substitutions[name] = re.subn(pattern, "[source identifier removed]", text, flags=re.I)
    if not text.strip():
        raise ValueError("Empty evaluation protocol view")
    title = " ".join(re.findall(r"\w+", article["title"].casefold()))
    normalized = " " + " ".join(re.findall(r"\w+", text.casefold())) + " "
    ambiguous = bool(re.search(r"(?im)^(?:#+[ \t]*trouble[ -]?shooting\b|[ \t]*trouble[ -]?shooting[ \t]*[:.]?[ \t]*$|"
                               r"#{0,6}[ \t]*(?:"
                               r"problem\s+\d+\b|(?:potential|possible) solutions?\b))", text))
    diagnostics = {"removed_sections": dict(Counter(removed)), "redacted_identifiers": substitutions,
                   "ambiguous_heading": ambiguous,
                   "own_title_present": bool(title and " " + title + " " in normalized)}
    return text, {"source": "archived_xml", "ruleset": RULESET,
                  "xml_sha256": sha256(raw).hexdigest(), "view_sha256": sha256(text.encode()).hexdigest(),
                  "diagnostics": diagnostics}
