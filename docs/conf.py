# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import inspect
import os
import subprocess
import sys

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.realpath(os.path.join(DOCS_DIR, "..", "src"))
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, os.path.join(DOCS_DIR, "_ext"))  # local extensions

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "SegTraQ"
copyright = "2025, Daria Lazic, Matthias Meyer-Bender, Martin Emons"
author = "Daria Lazic, Matthias Meyer-Bender, Martin Emons"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosummary",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "nbsphinx",
    "myst_parser",
    "IPython.sphinxext.ipython_console_highlighting",
    "llms_txt",  # docs/_ext/llms_txt.py: llms.txt and llms-full.txt for AI agents (text builder)
]

# -- Text-only documentation for AI agents (llms.txt) ------------------------
# Written by `sphinx-build -b text` (see `make docs`) and published next to the HTML pages.
llms_txt_base_url = "https://lazdaria.github.io/SegTraQ"
llms_txt_summary = (
    "SegTraQ (Segmentation and Transcript Assignment Quality) is a Python toolkit for quantitative and "
    "visual quality assessment of cell segmentation and transcript assignment in spatial omics data "
    "(Xenium, CosMx, Proseg, Visium HD), working on SpatialData objects."
)
llms_txt_intro = """
Typical use: `st = segtraq.SegTraQ(sdata, ...)` (keys default to Xenium names), then
`st.run_all(adata_ref=..., ref_cell_type=...)`; per-cell metrics are stored in
`st.sdata.tables["table"].obs`, sample-level metrics in `.uns`. The main applications are comparing
segmentation methods on the same sample and identifying low-quality samples in a study.
llms-full.txt contains all pages below as plain text, including the full API reference.
"""
llms_txt_descriptions = {  # by default, the first sentence of each page
    "notebooks/quickstart": "Install SegTraQ and compute all metrics for a small Xenium example.",
    "notebooks/io": "Load Xenium, CosMx, Proseg and Visium HD data into SpatialData and set the SegTraQ keys.",
}
llms_txt_extra_links = [
    (
        "Full text documentation",
        "https://lazdaria.github.io/SegTraQ/llms-full.txt",
        "all pages and the API reference as one plain-text file",
    ),
    (
        "AGENTS.md",
        "https://github.com/LazDaria/SegTraQ/blob/main/AGENTS.md",
        "condensed guide for AI agents using or developing SegTraQ",
    ),
]

default_role = "literal"  # `text` in docstrings renders as inline code, not italic

nbsphinx_execute = "never"  # notebooks arrive pre-executed
nbsphinx_execute_arguments = [
    "--InlineBackend.print_figure_kwargs={'bbox_inches': 'tight', 'transparent': True}",
]

exclude_patterns = ["_build", "_ext", "Thumbs.db", ".DS_Store", "conf.py", "notebooks/*.py", "tutorial_data"]

nbsphinx_custom_formats = {
    ".py": ["jupytext.reads", {"fmt": "py:percent"}],
}

# One page per function: `autosummary` tables in docs/modules/*.rst generate the pages in
# docs/modules/generated (not tracked by git)
autosummary_generate = True
autosummary_imported_members = True

# Copy button: do not copy the prompts of console examples
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Show both the class docstring and __init__ docstring
autoclass_content = "both"

# Hide type hints in the signatures; the types are documented in the docstrings instead
autodoc_typehints = "none"

# Turn the types in the numpydoc "Parameters"/"Returns" sections into cross-references,
# so they get rendered as highlighted (and, where possible, linked) code
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = True
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "sd.SpatialData": "~spatialdata.SpatialData",
    "SpatialData": "~spatialdata.SpatialData",
    "AnnData": "~anndata.AnnData",
    "ad.AnnData": "~anndata.AnnData",
    "np.ndarray": "~numpy.ndarray",
    "pd.DataFrame": "~pandas.DataFrame",
    "pd.Series": "~pandas.Series",
    "gpd.GeoDataFrame": "~geopandas.GeoDataFrame",
    "GeoDataFrame": "~geopandas.GeoDataFrame",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "anndata": ("https://anndata.readthedocs.io/en/stable/", None),
    "spatialdata": ("https://spatialdata.scverse.org/en/stable/", None),
    "geopandas": ("https://geopandas.org/en/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "scanpy": ("https://scanpy.readthedocs.io/en/stable/", None),
}


# -- Source links ("[source]" next to each function) -------------------------
# Links point to the commit the docs are built from, so that the line numbers match. Push the
# commit before deploying, otherwise the links lead to a 404 page.
GITHUB_URL = "https://github.com/LazDaria/SegTraQ"
try:
    _commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=DOCS_DIR, check=True
    ).stdout.strip()
except (OSError, subprocess.CalledProcessError):
    _commit = "main"


def linkcode_resolve(domain, info):
    """Return the GitHub URL of the source of a documented object."""
    if domain != "py" or not info.get("module"):
        return None
    obj = sys.modules.get(info["module"])
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    if isinstance(obj, property):
        obj = obj.fget
    obj = inspect.unwrap(obj)
    try:
        path = os.path.realpath(inspect.getsourcefile(obj))
        lines, start = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    if not path.startswith(SRC_DIR):
        return None
    rel = os.path.relpath(path, SRC_DIR)
    return f"{GITHUB_URL}/blob/{_commit}/src/{rel}#L{start}-L{start + len(lines) - 1}"


templates_path = ["_templates"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]  # SegTraQ colors and the framed function signatures
html_title = project
html_favicon = "_static/img/icon.png"
html_theme_options = {
    "home_page_in_toc": False,
    "navigation_with_keys": True,
    "logo": {
        "image_light": "_static/img/logo_light.png",
        "image_dark": "_static/img/logo_dark.png",
    },
}
# Enable Pygments syntax highlighting
highlight_language = "python"  # or 'none', 'bash', etc.
pygments_style = "default"  # or 'default', 'friendly', 'monokai', etc.


# -- Links for inline code ---------------------------------------------------
# Notebook text cannot use Sphinx roles such as :func:. This turns inline code that names a
# documented SegTraQ function or method into a link to its API page, e.g. `segtraq.pl.boxplot`,
# `st.run_all(...)`, `st.sp.contamination_strength` or `run_label_transfer`. Short names refer
# to a method of the SegTraQ class if there is one, otherwise to a unique function.
import re  # noqa: E402

from docutils import nodes  # noqa: E402

MODULE_PAGES = {
    "segtraq.bl": "modules/baseline",
    "segtraq.rs": "modules/region_similarity",
    "segtraq.sp": "modules/supervised",
    "segtraq.cs": "modules/cluster_separability",
    "segtraq.ps": "modules/point_statistics",
    "segtraq.vl": "modules/volume",
    "segtraq.pl": "modules/plotting",
    "segtraq.datasets": "modules/datasets",
}
_CALL_RE = re.compile(r"^[A-Za-z_][\w.]*(\(.*\))?$")


def _link_inline_code(app, doctree, fromdocname):
    objects = app.env.get_domain("py").objects  # full name -> (docname, node_id, objtype, ...)
    targets = {name: obj for name, obj in objects.items() if obj[2] in ("function", "method", "class")}
    short = {}
    for name in targets:
        if not name.startswith("segtraq."):
            continue
        rest = name.removeprefix("segtraq.")
        for key in {rest, rest.split(".")[-1]} | (
            {rest.removeprefix("SegTraQ.")} if rest.startswith("SegTraQ.") else set()
        ):
            short.setdefault(key, []).append(name)

    def resolve(text):
        if not _CALL_RE.match(text):
            return None
        name = text.split("(")[0].rstrip(".")
        name = re.sub(r"^st\.", "", name)  # st = segtraq.SegTraQ(...) in the tutorials
        if "." not in name and "segtraq.SegTraQ." + name in targets:  # bare names: the method
            return "segtraq.SegTraQ." + name
        if name in targets:
            return name
        if "segtraq." + name in targets:
            return "segtraq." + name
        candidates = short.get(name, [])
        methods = [c for c in candidates if c.startswith("segtraq.SegTraQ.")]
        if methods:
            return methods[0]
        return candidates[0] if len(candidates) == 1 else None

    for node in list(doctree.findall(nodes.literal)):
        if (
            isinstance(node.parent, nodes.reference | nodes.literal_block)
            or node.get("classes")
            and "xref" in node["classes"]
        ):
            continue
        if any(isinstance(p, nodes.reference) for p in _ancestors(node)):
            continue
        text = node.astext().strip()
        if text in MODULE_PAGES:  # modules link to their API page
            target, uri = text, app.builder.get_relative_uri(fromdocname, MODULE_PAGES[text])
        else:
            target = resolve(text)
            if target is None:
                continue
            docname, node_id = targets[target][0], targets[target][1]
            uri = app.builder.get_relative_uri(fromdocname, docname) + "#" + node_id
        ref = nodes.reference("", "", internal=True, refuri=uri, reftitle=target)
        node.replace_self(ref)
        ref.append(node)


# First mention of a package in running text on each page -> link (headings and code are skipped)
PACKAGE_LINKS = {
    r"spatialdata-io|spatialdata_io": "https://spatialdata.scverse.org/projects/io/en/latest/",
    r"spatialdata-plot|spatialdata_plot": "https://spatialdata.scverse.org/projects/plot/en/latest/",
    r"SpatialData": "https://spatialdata.scverse.org/",
    r"AnnData": "https://anndata.readthedocs.io/",
    r"[Ss]canpy": "https://scanpy.readthedocs.io/",
    r"squidpy": "https://squidpy.readthedocs.io/",
    r"ovrlpy": "https://ovrlpy.readthedocs.io/",
    r"Proseg": "https://github.com/dcjones/proseg",
    r"Cellpose": "https://www.cellpose.org/",
    r"rctd-py": "https://github.com/p-gueguen/rctd-py",
    r"RCTD": "https://doi.org/10.1038/s41587-021-00830-w",
    r"pooch": "https://www.fatiando.org/pooch/",
    r"GeoPandas|geopandas": "https://geopandas.org/",
    r"Space Ranger": "https://www.10xgenomics.com/support/software/space-ranger",
    r"scikit-learn": "https://scikit-learn.org/",
}
_PACKAGE_RE = re.compile(r"(?<![\w./-])(" + "|".join(f"(?:{k})" for k in PACKAGE_LINKS) + r")(?![\w/-])")
_SKIP_PARENTS = (nodes.reference, nodes.literal, nodes.literal_block, nodes.title, nodes.raw, nodes.rubric)


def _package_url(name):
    for pattern, url in PACKAGE_LINKS.items():
        if re.fullmatch(pattern, name):
            return url
    return None


def _link_packages(app, doctree, fromdocname):
    from sphinx import addnodes

    linked = set()
    for ref in doctree.findall(nodes.reference):  # existing links count as the first mention
        url = _package_url(ref.astext().strip())
        if url:
            linked.add(url)
    for text in list(doctree.findall(nodes.Text)):
        parent = text.parent
        if parent is None or any(
            isinstance(a, (*_SKIP_PARENTS, addnodes.desc_signature)) for a in [parent, *_ancestors(parent)]
        ):
            continue
        value = str(text)
        new, pos = [], 0
        for m in _PACKAGE_RE.finditer(value):
            url = _package_url(m.group(1))
            if url is None or url in linked:
                continue
            linked.add(url)
            new.append(nodes.Text(value[pos : m.start()]))
            new.append(nodes.reference(m.group(1), m.group(1), refuri=url, internal=False))
            pos = m.end()
        if new:
            new.append(nodes.Text(value[pos:]))
            parent.replace(text, new)


def _ancestors(node):
    while node.parent is not None:
        node = node.parent
        yield node


def setup(app):
    app.connect("doctree-resolved", _link_inline_code)
    app.connect("doctree-resolved", _link_packages)
