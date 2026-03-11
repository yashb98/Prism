"""PDF and text extraction using Unstructured.io.

Parses research papers into structured document elements (narrative text,
titles, tables, etc.) for downstream chunking and indexing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from langfuse.decorators import observe
from loguru import logger


@dataclass
class DocumentElement:
    """A single extracted element from a document."""

    text: str
    element_type: str  # e.g. "NarrativeText", "Title", "Table", "ListItem"
    metadata: dict = field(default_factory=dict)


class DocumentParser:
    """Parse PDFs and text files into structured elements.

    Uses Unstructured.io for PDF extraction with layout analysis.
    """

    @observe(name="parse_pdf")
    def parse_pdf(self, pdf_path: str | Path) -> list[DocumentElement]:
        """Extract elements from a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of DocumentElement with text and type information.
        """
        from unstructured.partition.pdf import partition_pdf

        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("Parsing PDF: {}", pdf_path.name)
        raw_elements = partition_pdf(
            filename=str(pdf_path),
            strategy="fast",
        )

        elements: list[DocumentElement] = []
        for elem in raw_elements:
            text = str(elem).strip()
            if not text:
                continue
            elements.append(
                DocumentElement(
                    text=text,
                    element_type=elem.category,
                    metadata={
                        "source_file": pdf_path.name,
                        "page_number": getattr(elem.metadata, "page_number", None),
                        "element_id": elem.id,
                    },
                )
            )

        logger.info(
            "Extracted {} elements from {}",
            len(elements),
            pdf_path.name,
        )
        return elements

    @observe(name="parse_text")
    def parse_text(
        self,
        text: str,
        source: str = "unknown",
    ) -> list[DocumentElement]:
        """Parse raw text into document elements.

        Args:
            text: Raw text content.
            source: Identifier for the text source.

        Returns:
            List of DocumentElement.
        """
        from unstructured.partition.text import partition_text

        raw_elements = partition_text(text=text)

        elements: list[DocumentElement] = []
        for elem in raw_elements:
            elem_text = str(elem).strip()
            if not elem_text:
                continue
            elements.append(
                DocumentElement(
                    text=elem_text,
                    element_type=elem.category,
                    metadata={"source": source},
                )
            )

        return elements
