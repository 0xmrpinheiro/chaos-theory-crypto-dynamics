# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.1.0 - 2026-12-05

The first release. Compared with the first version of the script.

### Changed

- One script, `crypto_prediction.py`, handles crypto and stocks:
  `--asset crypto` or `--asset equity`. The old
  `chaos-theory-equity-dynamics` repository is replaced by this one.
- The holdout is scored one day ahead and compared with two simple guesses: the
  previous close and the average drift.
- The logistic map stays a separate illustration. It does not enter the price
  forecast, and the trading instructions are gone.
- True ranges are computed from recent bars, with both gaps to the previous
  close.
- Price files are read with every digit. Missing daily bars are found, also on
  weekends.
- The license is now MIT. Before, it was GPL-3.0.
- `requirements.txt` allows pandas 3.

### Added

- A synthetic example that runs with no internet, and a chart. Prices can also
  come from a CSV file or from Yahoo Finance.
- An empty `--ticker` and bad price files are refused with a clear message.
  Before, an empty `--ticker` quietly ran the sample data.
- The README says what this is and is not, gives a quick start for macOS, Linux
  and Windows, real sample output, and how the winner changes with the length
  of the holdout.
- 39 tests that need no internet.
- CI on Python 3.11 to 3.14 on Linux, macOS and Windows. It also runs the
  README quick start, checks the dependencies with pip-audit, and runs every
  week with a live Yahoo check that does not block.
- Weekly Dependabot updates for Python packages and GitHub Actions.

### Fixed

- The clone URL in the README.
