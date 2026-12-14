#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Source in the test container so Buildkite receives workspace-relative paths.

artifact_token=${BUILDKITE_AGENT_ACCESS_TOKEN:-}
unset BUILDKITE_AGENT_ACCESS_TOKEN

upload_test_artifacts() {
  status=$?
  trap - EXIT
  paths=$(printf '%s\n' "${AGENTINFER_CI_ARTIFACT_PATHS:?}" | paste -sd ';' -)
  if ! BUILDKITE_AGENT_ACCESS_TOKEN="$artifact_token" \
    buildkite-agent artifact upload --upload-skip-symlinks "$paths"; then
    if [ "$status" -eq 0 ]; then
      status=1
    fi
  fi
  exit "$status"
}

trap upload_test_artifacts EXIT
