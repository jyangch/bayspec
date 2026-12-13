"""Read the bayspec skill files shipped inside the package.

The skill lives in ``bayspec/session/skill/`` as a standard skill
directory (``SKILL.md`` plus ``references/*.md``). The MCP server sends
``references/protocol.md`` as its instructions and serves the other
references on request.
"""

from importlib.resources import files

_REFERENCES = ('skill', 'references')


def list_skill_topics():
    """Return the sorted names of the reference topics (file stems)."""

    folder = files('bayspec.session').joinpath(*_REFERENCES)

    return sorted(item.name[:-3] for item in folder.iterdir() if item.name.endswith('.md'))


def read_skill(topic='protocol'):
    """Return the text of one skill reference.

    Args:
        topic: Reference name, e.g. ``'protocol'``.

    Raises:
        ValueError: If no reference has that name.
    """

    topics = list_skill_topics()
    if topic not in topics:
        raise ValueError(f'unknown guide topic {topic!r}; choose one of: {", ".join(topics)}')

    return (
        files('bayspec.session').joinpath(*_REFERENCES, f'{topic}.md').read_text(encoding='utf-8')
    )
