# configuration file for the Sphinx documentation builder.

# -- Project information --

_info_ = {}
with open('../../bayspec/__info__.py') as f:
    exec(f.read(), _info_)

project = 'bayspec'
copyright = '2024-2026, Jun Yang'
author = 'Jun Yang'
release = _info_['__version__']

# -- General configuration --

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.autosummary',
    'sphinxcontrib.rawfiles',
    'sphinx_copybutton',
    'sphinx_reredirects',
    'myst_nb',
]

# page redirects for URLs that used to exist but were removed.
redirects = {
    'tutorials.videodemo': 'tutorials.html',
}

autodoc_mock_imports = ['xspec_models_cxc']
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
autodoc_typehints_format = 'short'

napoleon_use_ivar = True

source_suffix = {
    '.rst': 'restructuredtext',
    '.ipynb': 'myst-nb',
}

templates_path = ['_templates']
exclude_patterns = []

# -- Options for HTML output --

html_theme = 'furo'
html_title = f'BaySpec {release}'
html_static_path = ['_static']
html_extra_path = ['_static']
html_css_files = ['custom.css']

pygments_style = 'friendly'
pygments_dark_style = 'monokai'

html_theme_options = {
    'light_logo': 'logo.svg',
    'dark_logo': 'logo-dark.svg',
    'navigation_with_keys': True,
    'top_of_page_buttons': ['view', 'edit'],
    'sidebar_hide_name': True,
    'announcement': (
        '<a href="https://huggingface.co/spaces/jyangch/bayspec">'
        'BaySpec App is live on Hugging Face Spaces &mdash; try it in your browser'
        '</a>'
    ),
    'light_css_variables': {
        'color-brand-primary': '#4F46E5',
        'color-brand-content': '#06B6D4',
        'color-code-background': '#f5f5f5',
    },
    'dark_css_variables': {
        'color-brand-primary': '#818CF8',
        'color-brand-content': '#22D3EE',
        'color-code-background': '#1e1e1e',
    },
}
