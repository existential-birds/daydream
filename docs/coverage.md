# Coverage ratchet

Run `make test` (also part of `make check`) for full branch coverage and
`coverage.xml`. Focused pytest runs deliberately have no coverage floor.
The authoritative floor and exclusions are in [pyproject.toml](../pyproject.toml).

To raise the floor, measure the complete suite on current main with `make test`,
round the observed percentage down to a whole percent, and raise `fail_under`
only when that value increases. Record SHA, date, environment, and raw percentage
in the commit. Never lower the floor to make a change pass.
