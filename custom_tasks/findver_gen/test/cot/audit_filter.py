"""Audited task variants: drop the items a benchmark audit removed.

IDENTICAL COPIES of this file live next to every *_audited.yaml (lm-eval loads `!function`
modules only from the yaml's own folder). If you fix something here, copy the fixed file to
every folder that has one (`find benchmarks -name audit_filter.py`).

A variant yaml uses it like this:

    include: <base task yaml>
    task: <base task>_audited
    tag: [..._audited]                      # never inherit the base task's tags
    process_docs: !function audit_filter.<base task name>

`audit_filter.<base task>` returns a process_docs function that
  1. runs the base task's own process_docs (if it has one), so every doc is built as usual;
  2. adds `orig_doc_id` = the doc's position at that point, which is the lm-eval doc_id the
     base task gives it (and the doc_id recorded by the audit);
  3. removes the docs whose doc_id is listed in `<base task>.audit_drops.txt` (same folder).
The drop list is frozen: it never changes unless it is regenerated on purpose (new version).
"""
import importlib.util
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
DROPS_SUFFIX = ".audit_drops.txt"

# Nothing below uses lm-eval internals: their names differ between harness versions
# (lm_eval.utils.load_yaml_config in older ones, lm_eval.tasks._yaml_loader in newer ones).


class _Func:
    """A `!function module.name` reference, remembered with the folder of the yaml that wrote it."""
    def __init__(self, spec, base_dir):
        self.spec, self.base_dir = spec, base_dir


def _read_yaml(path):
    """Load one task yaml like lm-eval does: `!function` kept as a reference, `include` followed
    (paths relative to the including yaml; later includes are overridden by earlier ones, and the
    yaml's own keys override everything it includes)."""
    path = pathlib.Path(path)

    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("!function", lambda ld, node: _Func(ld.construct_scalar(node), path.parent))
    cfg = yaml.load(path.read_text(), Loader=Loader) or {}
    inc = cfg.pop("include", None)
    if not inc:
        return cfg
    merged = {}
    for p in reversed(inc if isinstance(inc, list) else [inc]):
        p = pathlib.Path(p)
        merged.update(_read_yaml(p if p.is_absolute() else path.parent / p))
    merged.update(cfg)
    return merged


def _import(ref):
    """The function a `!function module.name` reference points to (module file next to its yaml)."""
    *mod, fn = ref.spec.split(".")
    f = ref.base_dir / (".".join(mod) + ".py")
    spec = importlib.util.spec_from_file_location(f"_audit_base_{abs(hash(str(f)))}", f)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, fn)


def _base_yaml(task):
    """The yaml in this folder that defines `task: <task>` (not an audited variant)."""
    for p in sorted(HERE.glob("*.yaml")):
        if p.stem.endswith("_audited"):
            continue
        try:
            cfg = yaml.load(p.read_text(), Loader=yaml.BaseLoader) or {}   # BaseLoader: ignores !function tags
        except yaml.YAMLError:
            continue
        if isinstance(cfg, dict) and cfg.get("task") == task:
            return p
    raise FileNotFoundError(f"audit_filter: no yaml with `task: {task}` in {HERE}")


def _drops(task):
    f = HERE / f"{task}{DROPS_SUFFIX}"
    if not f.exists():
        raise FileNotFoundError(f"audit_filter: missing drop list {f}")
    ids = set()
    for line in f.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(int(line))
    return ids


def __getattr__(task):
    if task.startswith("__"):
        raise AttributeError(task)
    drop = _drops(task)
    ref = _read_yaml(_base_yaml(task)).get("process_docs")
    base = _import(ref) if isinstance(ref, _Func) else None

    def process_docs(dataset):
        if base is not None:
            dataset = base(dataset)
        dataset = dataset.map(lambda doc, i: {"orig_doc_id": i}, with_indices=True)
        return dataset.filter(lambda doc: doc["orig_doc_id"] not in drop)

    process_docs.__name__ = f"audit_filter_{task}"
    return process_docs
