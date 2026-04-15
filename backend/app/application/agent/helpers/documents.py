"""Document loader — loads internal policy documents for context injection.

Instead of RAG, the full corpus (~640 tokens) is injected directly into
the LLM system prompt. This eliminates retrieval misses, enables
cross-referencing of conflicting documents, and reduces latency.
"""

from pathlib import Path

from app.logging import logger

DOCS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent / 'data' / 'docs'


def load_documents() -> str:
    """Load all internal documents formatted for LLM context injection.

    Returns
    -------
    str
        All documents concatenated with metadata headers, ready for
        injection into a system prompt.

    """
    if not DOCS_DIR.exists():
        logger.warning(f'Documents directory not found: {DOCS_DIR}')
        return ''

    doc_files = sorted(DOCS_DIR.glob('*.md'))
    if not doc_files:
        logger.warning(f'No markdown files found in {DOCS_DIR}')
        return ''

    sections: list[str] = []
    for doc_path in doc_files:
        content = doc_path.read_text(encoding='utf-8').strip()
        sections.append(f'### {doc_path.name}\n\n{content}')

    formatted = '\n\n---\n\n'.join(sections)
    logger.info(f'Loaded {len(doc_files)} documents ({len(formatted)} chars)')
    return formatted
