"""Tests for the packaged skill files."""

from importlib.resources import files

import pytest

from bayspec.session import list_skill_topics, read_skill


def test_protocol_has_guardrails():
    text = read_skill('protocol')
    assert 'notc' in text and 'bayspec_export_script' in text
    assert len(text.splitlines()) < 60


def test_unknown_topic_lists_choices():
    with pytest.raises(ValueError, match='protocol'):
        read_skill('nosuch')


def test_topics_listed():
    assert 'protocol' in list_skill_topics()


def test_skill_front_matter():
    text = files('bayspec.session.skill').joinpath('SKILL.md').read_text(encoding='utf-8')
    assert text.startswith('---\nname: bayspec\ndescription: ')


def test_export_skill_excludes_python_files(tmp_path):
    from bayspec.session.skill import export_skill

    dest = export_skill(str(tmp_path))
    exported = sorted(
        str(p.relative_to(dest)) for p in (tmp_path / 'bayspec').rglob('*') if p.is_file()
    )
    assert 'SKILL.md' in exported
    assert not any(path.endswith('.py') or '__pycache__' in path for path in exported)
