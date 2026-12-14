
import re
import time
import xml.etree.ElementTree as ET

import requests


BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search_papers(
    query: str,
    max_results: int = 10,
) -> list[str]:
    """Search PubMed and return matching publication IDs."""

    if not query.strip():
        raise ValueError("Research query cannot be empty.")

    if not 1 <= max_results <= 100:
        raise ValueError("Select between 1 and 100 papers.")

    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }

    response = requests.get(
        f"{BASE_URL}/esearch.fcgi",
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()

    return data["esearchresult"]["idlist"]


def extract_authors(article: ET.Element) -> list[str]:
    """Extract available author names."""

    authors = []

    for author in article.findall("./AuthorList/Author"):
        collective = author.findtext(
            "CollectiveName", default=""
        )

        if collective:
            authors.append(collective)
            continue

        first_name = author.findtext(
            "ForeName", default=""
        )

        last_name = author.findtext(
            "LastName", default=""
        )

        full_name = f"{first_name} {last_name}".strip()

        if full_name:
            authors.append(full_name)

    return authors


def extract_year(article: ET.Element) -> str:
    """Extract publication year with fallback handling."""

    year = article.findtext(
        "./Journal/JournalIssue/PubDate/Year",
        default="",
    )

    if year:
        return year

    medline_date = article.findtext(
        "./Journal/JournalIssue/PubDate/MedlineDate",
        default="",
    )

    match = re.search(r"\b\d{4}\b", medline_date)

    if match:
        return match.group()

    return article.findtext(
        "./ArticleDate/Year",
        default="Unknown",
    )


def fetch_papers(paper_ids: list[str]) -> list[dict]:
    """Retrieve publication details using PubMed IDs."""

    if not paper_ids:
        return []

    params = {
        "db": "pubmed",
        "id": ",".join(paper_ids),
        "retmode": "xml",
    }

    response = requests.get(
        f"{BASE_URL}/efetch.fcgi",
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    papers = []

    for record in root.findall(".//PubmedArticle"):

        pmid = record.findtext(
            "./MedlineCitation/PMID",
            default="",
        )

        article = record.find(
            "./MedlineCitation/Article"
        )

        if article is None or not pmid:
            continue

        title_element = article.find("ArticleTitle")

        title = (
            "".join(title_element.itertext())
            if title_element is not None
            else "Title unavailable"
        )

        abstract_sections = []

        for section in article.findall(
            "./Abstract/AbstractText"
        ):
            content = "".join(
                section.itertext()
            ).strip()

            label = section.get("Label", "")

            if content:
                if label:
                    abstract_sections.append(
                        f"{label}: {content}"
                    )
                else:
                    abstract_sections.append(content)

        abstract = "\n".join(abstract_sections)

        doi = record.findtext(
            "./PubmedData/ArticleIdList/ArticleId[@IdType='doi']",
            default="",
        )

        journal = article.findtext(
            "./Journal/Title",
            default="Unknown",
        )

        languages = [
            element.text.strip()
            for element in article.findall("./Language")
            if element.text
        ]

        publication_types = [
            element.text.strip()
            for element in article.findall(
                "./PublicationTypeList/PublicationType"
            )
            if element.text
        ]

        papers.append({
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "year": extract_year(article),
            "doi": doi,
            "authors": extract_authors(article),
            "journal": journal,
            "languages": languages,
            "publication_types": publication_types,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })

    # Preserve the original search relevance order.
    papers_by_id = {
        paper["pmid"]: paper
        for paper in papers
    }

    return [
        papers_by_id[pmid]
        for pmid in paper_ids
        if pmid in papers_by_id
    ]


def discover_papers(
    query: str,
    max_results: int = 10,
) -> list[dict]:
    """Execute the complete research discovery workflow."""

    paper_ids = search_papers(query, max_results)

    time.sleep(0.4)

    return fetch_papers(paper_ids)
