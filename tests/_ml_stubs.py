"""Lightweight stand-ins for the heavy ML dependencies (sentence-transformers,
faiss, langchain-core, numpy) so the pure-logic parts of src/matcher.py and
src/xai.py can be unit tested without installing or downloading multi-hundred
megabyte models.

install() only installs a stub for a dependency that genuinely can't be
imported — if the real package is available (e.g. in CI, where
requirements.txt is installed), the real package is used instead.
"""

import math
import sys
import types


def _faiss_stub():
    module = types.ModuleType("faiss")

    class IndexFlatIP:
        def __init__(self, dim):
            self.dim = dim
            self.ntotal = 0

        def add(self, vectors):
            self.ntotal += len(vectors)

        def search(self, query, k):
            raise NotImplementedError("stub: tests inject a fake index directly")

    def read_index(path):
        raise NotImplementedError("stub: tests inject a fake index directly")

    def write_index(index, path):
        raise NotImplementedError("stub: tests inject a fake index directly")

    module.IndexFlatIP = IndexFlatIP
    module.read_index = read_index
    module.write_index = write_index
    return module


def _sentence_transformers_stub():
    module = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError("stub: tests inject a fake model directly")

    module.SentenceTransformer = SentenceTransformer
    return module


def _langchain_stub():
    prompts = types.ModuleType("langchain_core.prompts")

    class PromptTemplate:
        def __init__(self, input_variables=None, template=None, **kwargs):
            self.input_variables = input_variables
            self.template = template

    prompts.PromptTemplate = PromptTemplate

    core = types.ModuleType("langchain_core")
    core.prompts = prompts
    return core, prompts


def _numpy_stub():
    module = types.ModuleType("numpy")

    class ndarray(list):
        pass

    class _linalg:
        @staticmethod
        def norm(vector):
            return math.sqrt(sum(x * x for x in vector))

    def array(data, dtype=None):
        return list(data)

    module.ndarray = ndarray
    module.linalg = _linalg()
    module.array = array
    module.dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    return module


def install():
    for name, factory in (
        ("faiss", _faiss_stub),
        ("sentence_transformers", _sentence_transformers_stub),
        ("numpy", _numpy_stub),
    ):
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = factory()

    if "langchain_core.prompts" not in sys.modules:
        try:
            __import__("langchain_core.prompts")
        except ImportError:
            core, prompts = _langchain_stub()
            sys.modules["langchain_core"] = core
            sys.modules["langchain_core.prompts"] = prompts
