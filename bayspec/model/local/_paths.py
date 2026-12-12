"""Location of the data archives (cross sections, external kernels) shipped with bayspec."""

from os.path import abspath, dirname

docs_path = dirname(dirname(dirname(abspath(__file__)))) + '/docs'
