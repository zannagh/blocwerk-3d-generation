"""Every text file the pipeline reads or writes names its encoding: Windows would otherwise use its code page."""
import ast
import json
from pathlib import Path

import scanpipe
from scanpipe.facets import load_facets


def text_calls(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name in ("read_text", "write_text") or (name == "open" and isinstance(f, ast.Name)):
            binary = any(isinstance(a, ast.Constant) and isinstance(a.value, str) and "b" in a.value[:3]
                         for a in node.args[1:])
            if not binary:
                yield node


def test_no_text_file_depends_on_the_platform_encoding():
    missing = [f"{path.name}:{node.lineno}"
               for path in Path(scanpipe.__file__).parent.rglob("*.py")
               for node in text_calls(ast.parse(path.read_text(encoding="utf-8")))
               if not any(k.arg == "encoding" for k in node.keywords)]
    assert not missing


def test_a_wall_model_with_umlauts_is_read(tmp_path):
    facet = {"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1],
             "extentMm": {"aMin": 0, "aMax": 1, "bMin": 0, "bMax": 1}}
    doc = {"Json": json.dumps({"segments": [{"name": "Dachschräge", "facets": [facet]}]}, ensure_ascii=False)}
    path = tmp_path / "model.json"
    path.write_bytes(json.dumps(doc, ensure_ascii=False).encode("utf-8"))
    assert load_facets(path)[0].name == "Dachschräge"
