"""Domain result and error types for the pipeline process."""

from dataclasses import dataclass
from typing import Literal

ErrorType = Literal[
    'input_parsing_error',
    'guardrail_error',
    'processing_error',
    'graph_error',
    'internal_error',
]


@dataclass
class PipelineResult:
    """Successful result of the pipeline process."""

    output_data: dict


class PipelineError(Exception):
    """Domain exception for pipeline failures."""

    def __init__(
        self,
        message: str,
        error_type: ErrorType = 'processing_error',
    ):
        """Initialize the pipeline error."""
        self.message = message
        self.error_type = error_type
        super().__init__(message)
