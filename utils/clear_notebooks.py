from pathlib import Path

import nbformat
from nbconvert.preprocessors import (
    ClearMetadataPreprocessor,
    ClearOutputPreprocessor,
)

nbroots = [Path("docs/steady"), Path("docs/transient")]

skip = [
    "benchmarking_besselaes.ipynb",
    "vertical_anisotropy.ipynb",
    "besselnumba_timing.ipynb",
]

skipdirs = ["04pumpingtests"]


def get_notebooks():
    nblist = []
    for root in nbroots:
        for nb in root.rglob("*.ipynb"):
            if any(skipdir in nb.parts for skipdir in skipdirs):
                continue
            if nb.name in skip:
                continue
            if "_build" in nb.parts:
                continue
            nblist.append(nb)
    return sorted(nblist)


clear_output = ClearOutputPreprocessor()

# By default nbconvert keeps `metadata.language_info.name`. Use an empty preserve
# mask so kernel/language metadata is stripped from notebook files. Cell-level
# `tags` are preserved so papermill `parameters` tags survive for CI.
clear_metadata = ClearMetadataPreprocessor(
    preserve_nb_metadata_mask=set(),
    preserve_cell_metadata_mask={"tags"},
)

for notebook in get_notebooks():
    print("Clearing notebook:", notebook)
    nb = nbformat.read(notebook, as_version=4)

    # run nbconvert preprocessors to clear outputs and metadata
    clear_output.preprocess(nb, {})
    clear_metadata.preprocess(nb, {})

    # Ensure a portable kernel is defined for CI/ReadTheDocs notebook execution.
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }

    nbformat.write(nb, notebook)
