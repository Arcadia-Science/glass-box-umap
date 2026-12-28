# Changelog

## Unreleased

[Changes since v0.2.0](https://github.com/Arcadia-Science/glass-box-umap/compare/v0.2.0...main)

## v0.2.0 — 2026-12-28

- [#54](https://github.com/Arcadia-Science/glass-box-umap/pull/54) Extended the Python version range to 3.15 and moved pandas from the package requirements to the documentation dependencies. On macOS versions earlier than 15, Glass Box UMAP now defaults to CPU with PyTorch 2.15 or later.
- [#53](https://github.com/Arcadia-Science/glass-box-umap/pull/53) Added a changelog to the repository and documentation.
- [#52](https://github.com/Arcadia-Science/glass-box-umap/pull/52) Added support for Python 3.14 and dropped Python 3.10, bringing the supported range to 3.11–3.14. Switched the Linux uv environment to PyTorch’s CUDA 12.6 builds.
- [#50](https://github.com/Arcadia-Science/glass-box-umap/pull/50) Split test dependencies into their own group so CI can test the package independently of the Python version used for development and documentation.
- [#49](https://github.com/Arcadia-Science/glass-box-umap/pull/49) Separated Sphinx updates from other Renovate updates, reserved PyTorch upgrades for manual review, and required CI tests to use the lockfile.
- [#48](https://github.com/Arcadia-Science/glass-box-umap/pull/48) Updated pytest, JupyterLab, and other locked dependencies to address security alerts.
- [#45](https://github.com/Arcadia-Science/glass-box-umap/pull/45) Configured Renovate to group routine dependency updates monthly and handle security fixes separately.
- [#34](https://github.com/Arcadia-Science/glass-box-umap/pull/34) Fixed a dtype mismatch that caused `transform()` and `compute_contributions()` to fail on `float64` PyTorch tensors. Glass Box UMAP now converts them to `float32`, as it does for NumPy arrays.
- [#35](https://github.com/Arcadia-Science/glass-box-umap/pull/35) Added the `py.typed` marker so type checkers can use the package’s inline annotations.
- [#44](https://github.com/Arcadia-Science/glass-box-umap/pull/44) Added `save_embedding()` to export interactive Bokeh plots as self-contained HTML files and a toolbar button to save the scatter plot as a PNG. Updated the [Wine tutorial](https://glass-box-umap.readthedocs.io/en/latest/user_guide/basic_usage.html) to show how to interpret and share the plot.
- [#22](https://github.com/Arcadia-Science/glass-box-umap/pull/22) Added a [Bronze Age axes example](https://glass-box-umap.readthedocs.io/en/latest/examples/bronze_axes.html) that uses feature contributions to explore how tin content distinguishes early copper axes from later bronze axes.
- [#21](https://github.com/Arcadia-Science/glass-box-umap/pull/21) Added `glass_box_umap.__version__` to report the installed package version.
- [#20](https://github.com/Arcadia-Science/glass-box-umap/pull/20) Fixed the README links to the installation and basic usage guides.
- [#14](https://github.com/Arcadia-Science/glass-box-umap/pull/14) Added citation metadata so GitHub can show how to cite Glass Box UMAP.

[All changes since v0.1.0](https://github.com/Arcadia-Science/glass-box-umap/compare/v0.1.0...v0.2.0)

## v0.1.0 — 2026-05-16

- [Initial stable release](https://github.com/Arcadia-Science/glass-box-umap/releases/tag/v0.1.0) of Glass Box UMAP.
