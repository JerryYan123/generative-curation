# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The curator's own as-run unit tests (vendored ``test_pipelines.py``), run against the vendored copy.

They exercise the filter gate, chunk join, loop guard and every v1.1 guard with a fake chat function, so they
need no inference engine. Their test functions and fixtures are collected from this module's namespace.
"""

from generative_curation.curator import asrun

_SUITE = vars(asrun.module("test_pipelines"))
globals().update({name: value for name, value in _SUITE.items() if name.startswith("test_")})
globals().update({name: _SUITE[name] for name in ("pipeline", "onecall")})
