from .check import check_package, get_plotting_requirements

for req in get_plotting_requirements():
    check_package(req)

from bokeh.io import output_notebook, show

from .bokeh import LiveEmbeddingCallback, plot_embedding, save_embedding
from .mpl import plot_embedding_static

__all__ = [
    "LiveEmbeddingCallback",
    "output_notebook",
    "plot_embedding",
    "plot_embedding_static",
    "save_embedding",
    "show",
]
