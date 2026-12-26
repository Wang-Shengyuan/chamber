"""Offline procedural families and metrics of the build benchmarks (former build packs).

Converters render task inputs and hidden ground truth with these modules and vendor them
verbatim into task `solution/` (oracles) and, where a verifier needs them, `verify/`.
Nothing at run time imports this package.

* `bob_rattle`, `cadquery_flange`, `sculta_gear`: the lathe, flange and gear part families
  (stdlib + `chamber.sdk.mesh`).
"""
