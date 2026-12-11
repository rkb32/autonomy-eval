# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0]

First versioned release. Matches `version = "0.1.0"` in `pyproject.toml`.

### Fixed

- Repeated log lines within 0.5 s count once, at the worse severity (#18)
- Downloaded summary matches the page when the sim checkbox is ticked (#11)
- Random-baseline seed recorded in bench results and summary (#12)
- Bench upper bound no longer overflows on large batches (#13)
