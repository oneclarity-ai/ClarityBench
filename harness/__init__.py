"""Harness support code for adapter contract v2 (see adapters/adapter_architecture.md).

Modules (import them directly; this package imports nothing at load time):

* ``harness.runner``    - ``run_trial_v2``: one trial, with timeout, partial transcripts and a recorded status
* ``harness.citations`` - ``resolve_citations``: raw refs from an agent -> corpus doc ids, never inventing one
* ``harness.formats``   - ``format_hint``: the neutral answer-format instruction derived from ``answer_type``
* ``harness.manifest``  - ``build_manifest``: what was run, with what, on which data (no secret values)
* ``harness.envfile``   - ``read_allowlisted``: read only named variables from an env file
"""
