"""Write text-only versions of the documentation for AI agents and LLMs.

Active only with the Sphinx `text` builder (`sphinx-build -b text docs docs/_build/text`). After the
build, two files are written to the output directory, following the llms.txt convention
(https://llmstxt.org):

- `llms.txt`: a short index with a summary of SegTraQ and a link to every page, grouped like the
  sections of the documentation.
- `llms-full.txt`: the plain text of all pages in the order of the documentation, including the
  API reference generated from the docstrings.

The text builder renders the docstrings, so the API reference contains the signatures and the
parameter descriptions. Notebook outputs (figures, tables, progress bars) are left out; the
tutorials contain their prose and code only.

`make docs` builds these files and copies them next to the HTML pages.
"""

import re
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.util import logging

logger = logging.getLogger(__name__)


def _drop_notebook_outputs(app, doctree, docname):
    if app.builder.name != "text":
        return
    for node in list(doctree.findall(nodes.container)):
        if "nboutput" in node.get("classes", []):
            node.parent.remove(node)


def _ordered_docnames(env, root):
    """Return all documents reachable from `root`, depth first, in toctree order."""
    seen, order = set(), []

    def visit(docname):
        if docname in seen:
            return
        seen.add(docname)
        order.append(docname)
        for child in env.toctree_includes.get(docname, []):
            visit(child)

    visit(root)
    return order


def _first_sentence(doctree):
    for paragraph in doctree.findall(nodes.paragraph):
        text = " ".join(paragraph.astext().split())
        if text and not text.startswith(("⚠", "Note:")) and not text.endswith(":"):
            return re.split(r"(?<=\.)\s", text, maxsplit=1)[0]
    return ""


def _write_llms_txt(app, exception):
    if exception is not None or app.builder.name != "text":
        return
    env, config = app.env, app.config
    base_url = config.llms_txt_base_url.rstrip("/")
    outdir = Path(app.outdir)
    root = config.root_doc

    def url(docname):
        return f"{base_url}/{docname}.html"

    def title(docname):
        return env.titles[docname].astext() if docname in env.titles else docname

    # llms.txt: one section per toctree of the root document, one line per page
    lines = [f"# {config.project}", "", f"> {config.llms_txt_summary}", ""]
    lines += [config.llms_txt_intro.strip(), ""] if config.llms_txt_intro else []
    for toctree in env.get_doctree(root).findall(addnodes.toctree):
        lines += [f"## {toctree.get('caption') or 'Contents'}", ""]
        for _, docname in toctree["entries"]:
            description = config.llms_txt_descriptions.get(docname) or _first_sentence(env.get_doctree(docname))
            lines.append(f"- [{title(docname)}]({url(docname)})" + (f": {description}" if description else ""))
        lines.append("")
    if config.llms_txt_extra_links:
        lines += ["## Optional", ""]
        lines += [f"- [{name}]({link}): {description}" for name, link, description in config.llms_txt_extra_links]
        lines.append("")
    (outdir / "llms.txt").write_text("\n".join(lines), encoding="utf-8")

    # llms-full.txt: the text of every page
    parts = [f"# {config.project}", "", f"> {config.llms_txt_summary}", ""]
    for docname in _ordered_docnames(env, root):
        page = outdir / f"{docname}.txt"
        if not page.exists():
            continue
        parts += ["", "=" * 100, f"Page: {title(docname)}", f"Source: {url(docname)}", "=" * 100, ""]
        parts.append(page.read_text(encoding="utf-8").strip())
    (outdir / "llms-full.txt").write_text("\n".join(parts) + "\n", encoding="utf-8")
    logger.info(f"llms_txt: wrote llms.txt and llms-full.txt to {outdir}")


def setup(app):
    app.add_config_value("llms_txt_base_url", "", "env")
    app.add_config_value("llms_txt_summary", "", "env")
    app.add_config_value("llms_txt_intro", "", "env")
    app.add_config_value("llms_txt_extra_links", [], "env")  # list of (name, url, description)
    app.add_config_value("llms_txt_descriptions", {}, "env")  # docname -> description in llms.txt
    app.connect("doctree-resolved", _drop_notebook_outputs)
    app.connect("build-finished", _write_llms_txt)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
