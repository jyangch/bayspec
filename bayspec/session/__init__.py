"""Session layer shared by the bayspec MCP server and BaySpec App.

A :class:`Session` owns one working directory and a declarative JSON
snapshot (``SessionSpec``) from which every bayspec object can be rebuilt.
This subpackage never imports ``mcp``; ``bayspec/__init__.py`` does not
import it either, so ``import bayspec`` stays unaffected.
"""

from .guide import list_skill_topics, read_skill
from .session import Session

__all__ = ['Session', 'list_skill_topics', 'read_skill']
