#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Source in the test container so Buildkite receives workspace-relative paths.

artifact_token=${BUILDKITE_AGENT_ACCESS_TOKEN:-}
unset BUILDKITE_AGENT_ACCESS_TOKEN

BUILDKITE_AGENT_ACCESS_TOKEN="$artifact_token" python3 ./.buildkite/upload-live-test-artifacts.py &
artifact_uploader_pid=$!

upload_test_artifacts() {
  status=$?
  trap - EXIT
  kill "$artifact_uploader_pid" 2>/dev/null || true
  wait "$artifact_uploader_pid" 2>/dev/null || true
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
