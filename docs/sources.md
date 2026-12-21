# Sources

The bibliography of record. Config files and `assumptions.md` refer to entries by id.

Status values:

- `VERIFIED`: the source has been opened and the locator below (URL, page, table) points at the
  material actually used.
- `TODO-verify`: believed to exist and to say what we use it for, but not yet opened. Do not rely
  on numbers attributed to it.
- `N/A`: not a citation.

`tests/test_provenance.py` parses the first two columns of this table. Keep the id in backticks.

| ID | Status | Citation | Locator | Notes |
|---|---|---|---|---|
| `own-judgment` | N/A | No source. Author's judgment. | — | Always paired with confidence `guess`. |
| `usga-randa-r22-01` | TODO-verify | R&A and USGA, *R22-01 Launch conditions of male and female golfers of different skill levels*, May 2019. | https://usga.org/content/dam/usga/pdf/Equipment/R22-01%20Launch%20conditions%20of%20male%20and%20female%20golfers%20of%20different%20skill%20levels.pdf | Existence and URL confirmed by search on 2026-12-21. PDF not yet opened; no numbers extracted. |
| `trackman-tour-averages` | TODO-verify | TrackMan, Tour Averages (PGA Tour and LPGA Tour). | https://www.trackman.com/blog/golf/introducing-updated-tour-averages | Page confirmed to exist on 2026-12-21. Secondary reports disagree by edition (driver spin 2,545 vs 2,686 rpm), so the edition must be pinned when numbers are taken. |
| `iso-2533-standard-atmosphere` | TODO-verify | ISO 2533:1975, *Standard Atmosphere*. | — | Sea-level density and temperature. Not opened. |
| `cgpm-standard-gravity` | TODO-verify | Standard acceleration of gravity, 3rd CGPM (1901). | — | Conventional value. Not opened. |
| `rules-of-golf-equipment` | TODO-verify | R&A and USGA, *Equipment Rules*, conformance of balls (weight and size limits). | — | Not opened. |
