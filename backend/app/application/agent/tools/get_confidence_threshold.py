"""Get confidence threshold — reads from active shipping policy.

Parses the internal documents directory to find the active shipping
policy and extract its confidence threshold.  This ensures the
threshold is always read from the source of truth rather than
hardcoded.
"""

import json
import re
from pathlib import Path

from langchain_core.tools import tool

DOCS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent / 'data' / 'docs'


@tool(
    description=(
        'Retrieve the confidence threshold from the active shipping policy '
        'document. Returns the threshold value and the source document. '
        'Call this to determine the minimum overall_confidence required '
        'for automatic responses.'
    ),
)
def get_confidence_threshold() -> str:
    """Extract threshold from the active shipping policy document."""
    if not DOCS_DIR.exists():
        return json.dumps(
            {
                'applied_threshold': None,
                'source': None,
                'error': 'Documents directory not found.',
            }
        )

    for doc_path in sorted(DOCS_DIR.glob('*.md')):
        content = doc_path.read_text(encoding='utf-8')
        if 'Status: Active' not in content:
            continue
        if 'Shipping Policy' not in content:
            continue
        match = re.search(r'confidence\s+is\s+above\s+([\d.]+)', content, re.IGNORECASE)
        if match:
            threshold = float(match.group(1))
            return json.dumps(
                {
                    'applied_threshold': threshold,
                    'source': doc_path.name,
                }
            )

    return json.dumps(
        {
            'applied_threshold': None,
            'source': None,
            'error': 'No active shipping policy with a confidence threshold found.',
        }
    )
