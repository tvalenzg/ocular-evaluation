"""Graph builder — constructs and compiles the LangGraph workflow.

Graph flow::

    [router] ──ticket──▶ [classify] ──▶ [ticket_process] ──▶ [output_guardrail] ◄──┐
              │                                                     │               │
              ├──knowledge──▶ [knowledge_process] ──────────────────┘           [tools?]
              │                                                                 │ yes
              ├──clarification─▶ [clarification] ──▶ END                [guardrail_tools] ──┘
              │                                                                 │ no
              └──out_of_scope/unsafe───▶ END                                   END

The ticket process node uses structured output to produce deterministic
classification labels. The knowledge process node produces free-text
answers with citations. Both flow into the output guardrail which runs
a ReAct loop with confidence assessment tools.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import ToolNode

from app.application.agent.helpers.tool_wrapper import (
    atool_response_wrapper,
    tool_response_wrapper,
)
from app.application.agent.nodes import (
    ClarificationNode,
    ClassifyNode,
    KnowledgeProcessNode,
    OutputGuardrailNode,
    RouterNode,
    TicketProcessNode,
)
from app.application.agent.nodes.routing import (
    route_after_router,
    should_guardrail_continue,
)
from app.application.agent.state import AgentState
from app.application.services.classifier import TicketClassifier


def build_graph(
    llm_router: BaseChatModel,
    llm_ticket_process: BaseChatModel,
    llm_knowledge_process: BaseChatModel,
    llm_output_guardrail: BaseChatModel,
    llm_clarification: BaseChatModel,
    classifier: TicketClassifier,
    guardrail_tools: list[BaseTool],
) -> CompiledStateGraph:
    """Build and compile the agent graph.

    Parameters
    ----------
    llm_router : BaseChatModel
        LLM for the router node (with RouterDecision structured output).
    llm_ticket_process : BaseChatModel
        LLM for the ticket process node (with TicketProcessResult
        structured output).
    llm_knowledge_process : BaseChatModel
        LLM for the knowledge process node (raw).
    llm_output_guardrail : BaseChatModel
        LLM for the output guardrail (raw, tools bound at node level).
    llm_clarification : BaseChatModel
        LLM for the clarification node (cheap model).
    classifier : TicketClassifier
        Pre-loaded ML ticket classifier.
    guardrail_tools : list[BaseTool]
        Tools for the guardrail node (confidence + threshold).

    Returns
    -------
    CompiledStateGraph
        Compiled graph ready for invocation.

    """
    workflow = StateGraph(AgentState)

    # -- Node instances --
    router = RouterNode(llm=llm_router)
    classify = ClassifyNode(classifier=classifier)
    ticket_process = TicketProcessNode(llm=llm_ticket_process)
    knowledge_process = KnowledgeProcessNode(llm=llm_knowledge_process)
    output_guardrail = OutputGuardrailNode(llm=llm_output_guardrail, tools=guardrail_tools)
    guardrail_tool_executor = ToolNode(
        tools=guardrail_tools,
        wrap_tool_call=tool_response_wrapper,
        awrap_tool_call=atool_response_wrapper,
    )
    clarification = ClarificationNode(llm=llm_clarification)

    # -- Register nodes --
    workflow.add_node('router', router)
    workflow.add_node('classify', classify)
    workflow.add_node('ticket_process', ticket_process)
    workflow.add_node('knowledge_process', knowledge_process)
    workflow.add_node('output_guardrail', output_guardrail)
    workflow.add_node('guardrail_tools', guardrail_tool_executor)
    workflow.add_node('clarification', clarification)

    # -- Entry --
    workflow.set_entry_point('router')

    # -- Edges --
    # Router dispatches based on intent
    workflow.add_conditional_edges('router', route_after_router)

    # Classify always flows to ticket process
    workflow.add_edge('classify', 'ticket_process')

    # Both process nodes flow to the output guardrail
    workflow.add_edge('ticket_process', 'output_guardrail')
    workflow.add_edge('knowledge_process', 'output_guardrail')

    # Output guardrail may call tools (confidence loop) or finish
    workflow.add_conditional_edges('output_guardrail', should_guardrail_continue)

    # Guardrail tools loop back to output guardrail
    workflow.add_edge('guardrail_tools', 'output_guardrail')

    # Clarification is a single-shot node → END
    workflow.add_edge('clarification', END)

    return workflow.compile()
