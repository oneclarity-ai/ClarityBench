"""Adapter conformance: a reusable test suite every adapter must pass, scripted fakes to build one quickly, and a
runtime canary that proves a real agent reads the corpus the benchmark serves. See adapters/writing_an_adapter.md."""

from conformance.canary import CanaryResult, check_canary, make_canary_engine
from conformance.fakes import ScriptedModelClient, ScriptedV1Adapter
from conformance.suite import ConformanceMixin

__all__ = [
    "ConformanceMixin", "ScriptedModelClient", "ScriptedV1Adapter", "CanaryResult", "check_canary", "make_canary_engine",
]
