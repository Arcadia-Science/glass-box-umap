from pathlib import Path

from bokeh.embed import file_html
from bokeh.models.layouts import LayoutDOM
from bokeh.resources import INLINE


def save_embedding(
    plot: LayoutDOM,
    path: str | Path,
    *,
    title: str = "Glass Box UMAP",
) -> Path:
    """Export an interactive embedding plot to a self-contained HTML file.

    The file embeds both the data and the BokehJS library, so it opens in any
    browser without Python or an internet connection, and keeps the hover,
    selection, and "Color by" interactions.

    The plot is saved as it was built in Python: selections and toggles made in
    an already displayed copy are not carried over. To capture the scatter as it
    currently looks, use the save button in its toolbar, which downloads a PNG.

    Args:
        plot: Layout returned by :func:`plot_embedding`.
        path: Destination file. Overwritten if it already exists.
        title: Title shown in the browser tab.

    Returns:
        The absolute path of the written file.
    """
    path = Path(path).resolve()
    path.write_text(file_html(plot, INLINE, title=title), encoding="utf-8")
    return path
