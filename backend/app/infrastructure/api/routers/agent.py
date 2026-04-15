"""Agent router — endpoints for invoking the pipeline.

Provides the main endpoint for processing input through the agent
pipeline graph.
"""

import logging
import time

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.application.services.agent import AgentService
from app.domain.api.request import AgentRequest
from app.domain.api.response import AgentResponse
from app.domain.entities.result import PipelineError
from app.infrastructure.api.dependencies.agent import get_agent_service

logger = logging.getLogger(__name__)

router = APIRouter()

_ERROR_TYPE_TO_STATUS_CODE: dict[str, int] = {
    'input_parsing_error': 422,
    'guardrail_error': 422,
    'processing_error': 500,
    'graph_error': 500,
    'internal_error': 500,
}


@router.post(
    '/invoke',
    response_model=AgentResponse,
    response_model_exclude_none=True,
    summary='Invoke the pipeline agent',
    description='Receives input, runs it through the guardrail and processing pipeline.',
)
async def invoke_agent(
    request: AgentRequest,
    agent_service: AgentService = Depends(get_agent_service),
) -> AgentResponse:
    """Process input through the pipeline agent."""
    start_time = time.time()

    try:
        result = await agent_service.invoke(request)

        duration = time.time() - start_time
        logger.info(f'Request completed in {duration:.2f}s')

        return AgentResponse(
            data=result.output_data,
            message='Processing completed successfully',
            status='success',
        )

    except PipelineError as e:
        duration = time.time() - start_time
        logger.warning(f'Pipeline failed in {duration:.2f}s: {e.message}')
        status_code = _ERROR_TYPE_TO_STATUS_CODE.get(e.error_type, 500)
        body = AgentResponse(
            data=None,
            message=e.message,
            status='error',
            error_type=e.error_type,
        )
        return JSONResponse(
            status_code=status_code,
            content=body.model_dump(exclude_none=True),
        )

    except Exception as e:
        duration = time.time() - start_time
        logger.error(f'Unexpected error in {duration:.2f}s: {e}', exc_info=True)
        body = AgentResponse(
            data=None,
            message='Internal server error',
            status='error',
            error_type='internal_error',
        )
        return JSONResponse(
            status_code=500,
            content=body.model_dump(exclude_none=True),
        )
