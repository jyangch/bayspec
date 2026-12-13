"""Path to the packaged data archives (cross sections, external kernels)."""

from os.path import abspath, dirname

docs_path = dirname(dirname(dirname(abspath(__file__)))) + '/docs'
