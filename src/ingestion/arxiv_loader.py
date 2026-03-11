"""Fetch research papers from arXiv by ID or search query.

Uses the ``arxiv`` Python library to download PDFs and extract metadata.
All calls are traced via Langfuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import arxiv
from langfuse.decorators import observe
from loguru import logger


@dataclass
class ArxivPaper:
    """Metadata and local path for a downloaded arXiv paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    pdf_path: Path
    published: datetime
    categories: list[str] = field(default_factory=list)


class ArxivLoader:
    """Fetch and download arXiv papers.

    Args:
        download_dir: Local directory to save downloaded PDFs.
    """

    def __init__(self, download_dir: str = "data/benchmark/corpora") -> None:
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

    @observe(name="arxiv_fetch_papers")
    def fetch_papers(self, arxiv_ids: list[str]) -> list[ArxivPaper]:
        """Download papers by arXiv ID.

        Args:
            arxiv_ids: List of arXiv identifiers (e.g. ``["2512.24601"]``).

        Returns:
            List of ArxivPaper with downloaded PDFs.
        """
        papers: list[ArxivPaper] = []
        client = arxiv.Client()

        search = arxiv.Search(id_list=arxiv_ids)
        for result in client.results(search):
            pdf_path = self._download_pdf(result)
            paper = ArxivPaper(
                arxiv_id=result.entry_id.split("/")[-1],
                title=result.title,
                authors=[a.name for a in result.authors],
                abstract=result.summary,
                pdf_path=pdf_path,
                published=result.published,
                categories=result.categories,
            )
            papers.append(paper)
            logger.info("Fetched: {} ({})", paper.title[:60], paper.arxiv_id)

        return papers

    @observe(name="arxiv_search_and_fetch")
    def search_and_fetch(
        self,
        query: str,
        max_results: int = 10,
    ) -> list[ArxivPaper]:
        """Search arXiv and download matching papers.

        Args:
            query: Search query string.
            max_results: Maximum number of papers to return.

        Returns:
            List of ArxivPaper with downloaded PDFs.
        """
        papers: list[ArxivPaper] = []
        client = arxiv.Client()

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        for result in client.results(search):
            pdf_path = self._download_pdf(result)
            paper = ArxivPaper(
                arxiv_id=result.entry_id.split("/")[-1],
                title=result.title,
                authors=[a.name for a in result.authors],
                abstract=result.summary,
                pdf_path=pdf_path,
                published=result.published,
                categories=result.categories,
            )
            papers.append(paper)
            logger.info("Fetched: {} ({})", paper.title[:60], paper.arxiv_id)

        return papers

    def _download_pdf(self, result: arxiv.Result) -> Path:
        """Download a single paper's PDF.

        Args:
            result: An arxiv.Result object.

        Returns:
            Path to the downloaded PDF.
        """
        arxiv_id = result.entry_id.split("/")[-1]
        filename = f"{arxiv_id.replace('/', '_')}.pdf"
        pdf_path = self.download_dir / filename

        if pdf_path.exists():
            logger.debug("PDF already exists: {}", pdf_path)
            return pdf_path

        result.download_pdf(dirpath=str(self.download_dir), filename=filename)
        logger.debug("Downloaded PDF: {}", pdf_path)
        return pdf_path
