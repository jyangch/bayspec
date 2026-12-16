"""Read the bayspec skill files shipped inside the package.

The skill lives in ``bayspec/session/skill/`` as a standard skill
directory (``SKILL.md`` plus ``references/*.md``). The MCP server sends
``references/protocol.md`` as its instructions and serves the other
references on request.
"""

import errno
from importlib.resources import as_file, files
import os
import shutil

_REFERENCES = 'references'


def list_skill_topics():
    """Return the sorted names of the reference topics (file stems)."""

    folder = files('bayspec.session.skill').joinpath(_REFERENCES)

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
        files('bayspec.session.skill')
        .joinpath(_REFERENCES, f'{topic}.md')
        .read_text(encoding='utf-8')
    )


def export_skill(dest_dir, force=False):
    """Copy the packaged skill folder to ``<dest_dir>/bayspec``.

    The folder name matches ``name: bayspec`` in ``SKILL.md``, which is
    what clients that read local skills (Claude Code, Antigravity) expect.

    Args:
        dest_dir: Folder that receives the skill; created if missing, ``~``
            is expanded.
        force: Replace an existing ``<dest_dir>/bayspec``. A symlink there
            is removed and replaced by a real folder; the folder it pointed
            to is left untouched.

    Returns:
        Absolute path of the copied skill folder.

    Raises:
        FileExistsError: If the target folder exists and ``force`` is false;
            local edits there are never overwritten silently.
    """

    target = os.path.join(os.path.abspath(os.path.expanduser(dest_dir)), 'bayspec')
    if os.path.lexists(target):
        if not force:
            raise FileExistsError(
                errno.EEXIST, 'skill folder already exists; pass force=True to replace it', target
            )
        # a symlink (also a dangling one) is replaced, never followed into its target
        if os.path.islink(target) or not os.path.isdir(target):
            os.unlink(target)
        else:
            shutil.rmtree(target)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with as_file(files('bayspec.session.skill')) as source:
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '.*', '*.py'))

    return target
