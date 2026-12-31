#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${script_dir}/../..${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON:-python3}" "${script_dir}/smoke.py" "$@"
