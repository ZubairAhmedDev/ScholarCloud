
from unittest.mock import Mock, patch

import pytest
import requests

from src.pubmed import (
    search_papers,
    fetch_papers,
    discover_papers,
)


def test_empty_query():
    """Reject an empty research query."""

    with pytest.raises(ValueError):
        search_papers("")


def test_whitespace_query():
    """Reject a whitespace-only query."""

    with pytest.raises(ValueError):
        search_papers("   ")


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_invalid_result_limit(limit):
    """Reject invalid result limits."""

    with pytest.raises(ValueError):
        search_papers("Medical AI", limit)


@patch("src.pubmed.requests.get")
def test_search_papers(mock_get):
    """Verify publication ID retrieval."""

    response = Mock()

    response.json.return_value = {
        "esearchresult": {
            "idlist": ["39163598", "40656250"]
        }
    }

    mock_get.return_value = response

    result = search_papers(
        "ChatGPT medical education",
        2,
    )

    assert result == ["39163598", "40656250"]

    response.raise_for_status.assert_called_once()

    params = mock_get.call_args.kwargs["params"]

    assert params["db"] == "pubmed"
    assert params["retmax"] == 2
    assert params["sort"] == "relevance"


@patch("src.pubmed.requests.get")
def test_empty_paper_ids(mock_get):
    """Avoid API requests when no IDs are supplied."""

    assert fetch_papers([]) == []

    mock_get.assert_not_called()


@patch("src.pubmed.requests.get")
def test_api_failure(mock_get):
    """Ensure API errors are propagated."""

    response = Mock()

    response.raise_for_status.side_effect = (
        requests.HTTPError("Service unavailable")
    )

    mock_get.return_value = response

    with pytest.raises(requests.HTTPError):
        search_papers("Medical AI")


@patch("src.pubmed.requests.get")
def test_fetch_paper_metadata(mock_get):
    """Verify publication metadata extraction."""

    xml_data = b"""
    <PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>12345</PMID>
                <Article>
                    <ArticleTitle>
                        AI in Medical Education
                    </ArticleTitle>
                    <Abstract>
                        <AbstractText Label="METHODS">
                            Randomized controlled trial.
                        </AbstractText>
                    </Abstract>
                    <Journal>
                        <Title>Medical Research Journal</Title>
                        <JournalIssue>
                            <PubDate>
                                <Year>2025</Year>
                            </PubDate>
                        </JournalIssue>
                    </Journal>
                    <AuthorList>
                        <Author>
                            <ForeName>Jane</ForeName>
                            <LastName>Smith</LastName>
                        </Author>
                    </AuthorList>
                    <Language>eng</Language>
                    <PublicationTypeList>
                        <PublicationType>
                            Randomized Controlled Trial
                        </PublicationType>
                    </PublicationTypeList>
                </Article>
            </MedlineCitation>
            <PubmedData>
                <ArticleIdList>
                    <ArticleId IdType="doi">
                        10.1234/test
                    </ArticleId>
                </ArticleIdList>
            </PubmedData>
        </PubmedArticle>
    </PubmedArticleSet>
    """

    response = Mock()
    response.content = xml_data

    mock_get.return_value = response

    papers = fetch_papers(["12345"])

    assert len(papers) == 1

    paper = papers[0]

    assert paper["pmid"] == "12345"
    assert paper["year"] == "2025"
    assert paper["languages"] == ["eng"]
    assert paper["authors"] == ["Jane Smith"]

    assert paper["journal"] == "Medical Research Journal"

    assert paper["publication_types"] == [
        "Randomized Controlled Trial"
    ]

    assert "METHODS:" in paper["abstract"]

    assert paper["url"] == (
        "https://pubmed.ncbi.nlm.nih.gov/12345/"
    )


@patch("src.pubmed.time.sleep")
@patch("src.pubmed.fetch_papers")
@patch("src.pubmed.search_papers")
def test_discover_papers(
    mock_search,
    mock_fetch,
    mock_sleep,
):
    """Test the complete discovery workflow."""

    mock_search.return_value = ["12345"]

    mock_fetch.return_value = [
        {
            "pmid": "12345",
            "title": "Example Research Paper",
        }
    ]

    results = discover_papers("Medical AI", 1)

    mock_search.assert_called_once_with(
        "Medical AI", 1
    )

    mock_fetch.assert_called_once_with(["12345"])

    assert len(results) == 1
    assert results[0]["pmid"] == "12345"
