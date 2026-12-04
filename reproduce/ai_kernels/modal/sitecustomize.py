# Adds -lineinfo to every torch.utils.cpp_extension.load_inline / load nvcc command (no change to the generated code),
# so syncsan's race reports carry source lines. Hooks the module's first import; torch is not imported otherwise.
import importlib.abc
import importlib.util
import sys

_NAME = "torch.utils.cpp_extension"


def _add(args, kwargs, pos):
    if "extra_cuda_cflags" in kwargs:
        kwargs["extra_cuda_cflags"] = list(kwargs["extra_cuda_cflags"] or []) + ["-lineinfo"]
    elif len(args) > pos:
        args = list(args); args[pos] = list(args[pos] or []) + ["-lineinfo"]
    else:
        kwargs["extra_cuda_cflags"] = ["-lineinfo"]
    return args, kwargs


def _patch(m):
    import inspect
    li, ld = m.load_inline, m.load
    pi = list(inspect.signature(li).parameters).index("extra_cuda_cflags")
    pl = list(inspect.signature(ld).parameters).index("extra_cuda_cflags")
    def load_inline(*a, **k):
        a, k = _add(a, k, pi); return li(*a, **k)
    def load(*a, **k):
        a, k = _add(a, k, pl); return ld(*a, **k)
    m.load_inline, m.load = load_inline, load


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        orig = spec.loader.exec_module
        def exec_module(mod):
            orig(mod); _patch(mod)
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
