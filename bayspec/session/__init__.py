"""Session layer shared by the bayspec MCP server and BaySpec App.

A :class:`Session` owns one working directory and a declarative JSON
snapshot from which every bayspec object can be rebuilt. This subpackage
never imports ``mcp``; ``bayspec/__init__.py`` does not import it either,
so ``import bayspec`` stays unaffected.
"""

from .build import resolve_path, resolve_workdir
from .check import make_check
from .data import inspect_files
from .model import describe_local_model, is_local_model, list_local_models, list_prior_names
from .session import Session
from .skill import list_skill_topics, read_skill

__all__ = [
    'Session',
    'describe_local_model',
    'inspect_files',
    'is_local_model',
    'list_local_models',
    'list_prior_names',
    'list_skill_topics',
    'make_check',
    'read_skill',
    'resolve_path',
    'resolve_workdir',
]
