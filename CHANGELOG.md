# Changelog

All notable changes to SpotCleanHD are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## 0.1.0 - 2026-11-28

Initial public alpha release.

- Added the `spotcleanhd` Python package and `spotcleanhd` command-line tool.
- Consolidated the reviewed sparse implementation into one supported API.
- Added explicit AnnData validation, count-layer selection, and fitted-slide checks.
- Added chunked EM processing and configurable memory use for Visium HD data.
- Added synthetic regression tests and R/Python benchmark documentation.
- Added a matched, repeatable R/Python runtime benchmark with environment and
  README-ready reports.
- Recorded three-run benchmark results: SpotCleanHD was 1.57×–2.53× faster
  than the original R model call on the three upstream Visium examples.
- Standardized benchmark figures and output names on the SpotCleanHD project
  name while retaining compatibility with legacy cached filenames.
- Added source and wheel packaging plus a trusted PyPI publishing workflow.
