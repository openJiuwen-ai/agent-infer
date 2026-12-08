# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Invoke the pinned SWE-bench harness with a non-default instance-image architecture.

SWE-bench 4.1.0 hard-codes ``arch='x86_64'`` as the ``make_test_spec`` default and
does not expose an ``--arch`` flag in ``run_evaluation``. On arm64 hosts the
generation images are arm64, so override the default and then run the official
module unchanged.
"""

import runpy
import sys

from swebench.harness.test_spec.test_spec import make_test_spec


def main() -> None:
    arch = sys.argv[1]
    defaults = list(make_test_spec.__defaults__)
    defaults[-1] = arch
    make_test_spec.__defaults__ = tuple(defaults)
    sys.argv = ["run_evaluation", *sys.argv[2:]]
    runpy.run_module("swebench.harness.run_evaluation", run_name="__main__")


if __name__ == "__main__":
    main()
