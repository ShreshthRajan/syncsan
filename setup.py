# Ships the tool's C++/CUDA sources inside the package (syncsan/csrc), where `syncsan build` compiles them.
import pathlib
import re
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = ["CMakeLists.txt", "syncsan.cu", "inject_funcs.cu", "common.h", "ptx_reader.h"]


class with_sources(build_py):
    def run(self):
        super().run()
        out = pathlib.Path(self.build_lib) / "syncsan" / "csrc"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "examples" / "handoff.cu", out.parent / "handoff.cu")
        for f in SOURCES:
            shutil.copy(HERE / "src" / f, out / f)


# PyPI renders relative links against pypi.org, not the source repository.
def package_link(match):
    path = match.group(1)
    if path.endswith(".svg"):
        return f"](https://raw.githubusercontent.com/ShreshthRajan/syncsan/main/{path})"
    kind = "tree" if path.endswith("/") else "blob"
    return f"](https://github.com/ShreshthRajan/syncsan/{kind}/main/{path})"


readme = (HERE / "README.md").read_text(encoding="utf-8")
setup(cmdclass={"build_py": with_sources},
      long_description=re.sub(r"\]\((?!https?://)([^)]+)\)", package_link, readme),
      long_description_content_type="text/markdown")
