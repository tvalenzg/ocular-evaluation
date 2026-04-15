"""Output guardrail node — confidence assessment with ReAct tool loop.

This node runs after the process node completes its ReAct loop.
It uses a tool-calling LLM to:

1. Evaluate the response and assign confidence_priority / confidence_escalation.
2. Call ``calculate_overall_confidence`` (deterministic aggregation).
3. Call ``get_confidence_threshold`` (reads active shipping policy).
4. Compare overall_confidence vs threshold:
   - >= threshold → pass through the process node's response unmodified.
   - < threshold → generate a brief policy-based rejection message.
"""

import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.application.agent.helpers.documents import load_documents
from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.logging import logger


class OutputGuardrailNode(BaseNode):
    """ReAct node that assesses confidence and gates the final response."""

    name = 'output_guardrail_node'

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool]):
        """Initialize with a raw LLM and guardrail tools."""
        super().__init__(llm=llm, tools=tools)
        self._documents = load_documents()
        self._llm_with_tools = llm.bind_tools(tools) if tools else llm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_process_response(messages: list) -> str | None:
        """Return the last AI message content from the process node.

        Walks the message list in reverse and returns the first
        ``AIMessage`` that has content and no ``tool_calls``.
        Only considers messages BEFORE any guardrail-injected
        HumanMessage (identified by the evaluation prompt marker).
        """
        for msg in reversed(messages):
            # Stop before the guardrail's own context message
            if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                if msg.content.startswith('[GUARDRAIL]'):
                    break
            if isinstance(msg, AIMessage) and msg.content and not getattr(msg, 'tool_calls', None):
                return msg.content if isinstance(msg.content, str) else str(msg.content)
        return None

    @staticmethod
    def _extract_tool_data(messages: list) -> dict:
        """Extract structured data from guardrail tool calls and results."""
        data: dict[str, Any] = {}

        for msg in messages:
            # Extract confidence scores from tool call arguments
            if isinstance(msg, AIMessage) and getattr(msg, 'tool_calls', None):
                for tc in msg.tool_calls:
                    if tc['name'] == 'calculate_overall_confidence':
                        args = tc['args']
                        data['confidence_priority'] = args.get('confidence_priority')
                        data['confidence_escalation'] = args.get('confidence_escalation')
                        if args.get('confidence_type') is not None:
                            data['confidence_type_from_tool'] = args['confidence_type']

            # Extract results from tool responses
            if isinstance(msg, ToolMessage):
                try:
                    payload = json.loads(msg.content)
                except (json.JSONDecodeError, TypeError):
                    continue
                if 'overall_confidence' in payload:
                    data['overall_confidence'] = payload['overall_confidence']
                if 'applied_threshold' in payload:
                    data['applied_threshold'] = payload['applied_threshold']

        return data

    # ------------------------------------------------------------------
    # Node call
    # ------------------------------------------------------------------

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Evaluate confidence and decide pass-through or rejection."""
        messages = state.get('messages', [])
        intent = state.get('intent', '')
        classification = state.get('classification')

        # Detect re-entry after guardrail tool execution
        is_reentry = bool(messages) and isinstance(messages[-1], ToolMessage)

        new_state_messages: list = []
        state_update: dict[str, Any] = {}

        if not is_reentry:
            logger.info('Running output guardrail validation...')

            # Capture original process response before guardrail adds messages
            original_response = self._extract_process_response(messages)
            state_update['processed_data'] = {'_original_response': original_response}

            # Build evaluation context (marked so we can identify it later)
            context_parts = [
                '[GUARDRAIL] Evaluate the response above and assess confidence.',
                f'Intent: {intent}',
            ]
            if classification:
                context_parts.append(f'ML confidence_type: {classification.confidence}')
            else:
                context_parts.append('No ML confidence_type available (knowledge query).')

            context_msg = HumanMessage(content='\n'.join(context_parts))
            new_state_messages.append(context_msg)

        # Build full invocation list (system prompt is ephemeral — not stored)
        base_prompt = self._get_prompt(self.name)
        system_content = f'{base_prompt}\n\n## Internal Documentation\n\n{self._documents}'

        invocation_messages = [
            SystemMessage(content=system_content),
            *messages,
            *new_state_messages,
        ]

        try:
            response = await self._llm_with_tools.ainvoke(invocation_messages)

            has_tool_calls = bool(getattr(response, 'tool_calls', None))
            new_state_messages.append(response)
            state_update['messages'] = new_state_messages

            # If no tool calls, this is the final iteration — build output
            if not has_tool_calls:
                all_messages = [*messages, *new_state_messages]
                state_update['processed_data'] = self._build_output(
                    state,
                    all_messages,
                    response,
                )

            return state_update

        except Exception as e:
            logger.error(f'Output guardrail error: {e}', exc_info=True)
            return {'error_message': f'Output guardrail error: {e}'}

    # ------------------------------------------------------------------
    # Output builder
    # ------------------------------------------------------------------

    def _build_output(
        self,
        state: AgentState,
        all_messages: list,
        final_response: AIMessage,
    ) -> dict[str, Any]:
        """Build the processed_data dict from tool calls and state."""
        intent = state.get('intent', '')
        classification = state.get('classification')

        # Recover original process response stored on first call
        partial = state.get('processed_data') or {}
        original_response = partial.get('_original_response')

        # Extract structured data from tool interactions
        tool_data = self._extract_tool_data(all_messages)
        overall_confidence = tool_data.get('overall_confidence')
        applied_threshold = tool_data.get('applied_threshold')
        confidence_priority = tool_data.get('confidence_priority')
        confidence_escalation = tool_data.get('confidence_escalation')

        # Determine action deterministically
        if overall_confidence is not None and applied_threshold is not None:
            action = 'auto_respond' if overall_confidence >= applied_threshold else 'escalate'
        else:
            action = 'escalate'

        # Select response text
        if action == 'auto_respond':
            response_text = original_response
            logger.info('Output guardrail: PASS — using process node response')
        else:
            # Use the guardrail's final message as the rejection response
            response_text = (
                final_response.content
                if isinstance(final_response.content, str)
                else str(final_response.content)
            )
            logger.info('Output guardrail: BELOW THRESHOLD — using guardrail rejection')

        # Build output dict (matches fields expected by API / test scripts)
        output: dict[str, Any] = {
            'intent': intent,
            'action': action,
            'response_text': response_text,
            'confidence_priority': confidence_priority,
            'confidence_escalation': confidence_escalation,
            'overall_confidence': overall_confidence,
            'applied_threshold': applied_threshold,
        }

        if classification:
            output['confidence_type'] = classification.confidence

        # Merge structured ticket labels (type, priority, escalation, text)
        ticket_labels = state.get('ticket_labels')
        if ticket_labels:
            output['label_type'] = ticket_labels.get('label_type')
            output['label_priority'] = ticket_labels.get('label_priority')
            output['label_human_escalation'] = ticket_labels.get('label_human_escalation')
            output['text'] = ticket_labels.get('text')

        # Log confidence scores
        conf_type = classification.confidence if classification else '-'
        logger.info(
            f'Confidence scores — type: {conf_type}'
            f', priority: {confidence_priority}'
            f', escalation: {confidence_escalation}'
            f', overall: {overall_confidence}'
            f', threshold: {applied_threshold}'
            f' | action: {action}'
        )

        return output
