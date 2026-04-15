"""Abstract base class for LangGraph nodes.

Each node subclass defines its own prompt template and call logic.
Prompts are defined in ``prompts/prompts.py`` as a Python dict keyed
by the node's ``name`` attribute.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.application.agent.prompts.prompts import PROMPTS


class BaseNode(ABC):
    """Base class for all graph nodes.

    Attributes
    ----------
    name : str
        Identifier used to look up the prompt in ``PROMPTS``.

    """

    name: str = 'base_node'

    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        tools: Optional[list[BaseTool]] = None,
    ):
        """Initialize the BaseNode.

        Parameters
        ----------
        llm : Optional[BaseChatModel]
            The language model instance to use for this node.
            Can be ``None`` for nodes that don't call an LLM
            (e.g. pure data transformation nodes).
        tools : Optional[list[BaseTool]]
            Tools available for this node. When provided, the node
            can bind them to the LLM via ``llm.bind_tools()``.

        """
        self.llm = llm
        self.tools: list[BaseTool] = tools or []

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_prompt(name: str) -> str:
        """Retrieve a single prompt string by key.

        Parameters
        ----------
        name : str
            Key in the ``PROMPTS`` dictionary.

        Returns
        -------
        str
            The prompt text.

        """
        return PROMPTS[name]

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def __call__(self, state: dict, **kwargs: Any) -> dict[str, Any]:
        """Execute the node logic.

        Parameters
        ----------
        state : dict
            The current ``AgentState``.
        **kwargs
            Additional keyword arguments from LangGraph.

        Returns
        -------
        dict[str, Any]
            State updates to merge into ``AgentState``.

        """
