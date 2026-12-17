"""One page that opens from disk: the results go inside it, so no number is typed by hand."""

import json
from importlib.resources import files


def build_page(results: dict) -> str:
    page = files("forensic_shap").joinpath("page.html").read_text("utf-8")
    # "</" would end the script element early if it ever appeared in the data.
    data = json.dumps(results, allow_nan=False).replace("</", "<\\/")
    return page.replace("__RESULTS__", data)
