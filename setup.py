from pathlib import Path

from setuptools import find_packages, setup

_info_ = {}
with open('bayspec/__info__.py') as f:
    exec(f.read(), _info_)


# pure-pip samplers and MCP extras (all pure-pip optional dependencies)
PURE_PIP_SAMPLERS = [
    'nautilus-sampler>=1.0',
    'ultranest>=4.0',
    'dynesty>=2.0',
    'h5py>=3.0',
    'dill>=0.3',
]
MCP_EXTRA = ['mcp>=1.27,<2', *PURE_PIP_SAMPLERS]


readme_path = Path(__file__).parent / 'README.md'
long_description = readme_path.read_text(encoding='utf-8')


setup(
    name='bayspec',
    version=_info_['__version__'],
    description='Astronomical spectrum fitting tool',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Jun Yang',
    author_email='jyang@smail.nju.edu.cn',
    url='https://github.com/jyangch/bayspec',
    license='GPLv3',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS',
        'Topic :: Scientific/Engineering :: Astronomy',
    ],
    python_requires='>=3.10',
    install_requires=[
        'numpy>=1.20.4',
        'numba>=0.56',
        'pandas>=1.4.2',
        'scipy>=1.8.0',
        'toml>=0.10.2',
        'tabulate>=0.9.0',
        'plotly>=5.22.0',
        'matplotlib>=3.2.1',
        'corner>=2.2.1',
        'getdist>=1.7.2',
        'astropy>=5.2.2',
        'arviz>=0.18,<1',
        'emcee>=3.1.1',
        'pymultinest>=2.12',
        'lmfit>=1.0.3',
        'iminuit>=2.0.0',
        'threadpoolctl>=3.0',
    ],
    extras_require={
        'nautilus': ['nautilus-sampler>=1.0', 'h5py>=3.0', 'dill>=0.3'],
        'ultranest': ['ultranest>=4.0', 'dill>=0.3'],
        'dynesty': ['dynesty>=2.0', 'dill>=0.3'],
        'samplers': PURE_PIP_SAMPLERS,
        'mcp': MCP_EXTRA,
        'all': MCP_EXTRA,
    },
    entry_points={'console_scripts': ['bayspec-mcp = bayspec.mcp.cli:main']},
    packages=find_packages(include=['bayspec*']),
    package_data={
        'bayspec': [
            'docs/xsect/*.npz',
            'docs/xsect/*.fits',
        ],
        'bayspec.session.skill': [
            '*.md',
            'references/*.md',
        ],
    },
    include_package_data=True,
    project_urls={
        'Source Code': 'https://github.com/jyangch/bayspec',
        'Documentation': 'https://bayspec.readthedocs.io',
    },
)
