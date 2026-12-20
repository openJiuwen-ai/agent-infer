#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Source in the test container so Buildkite receives workspace-relative paths.

artifact_token=${BUILDKITE_AGENT_ACCESS_TOKEN:-}
unset BUILDKITE_AGENT_ACCESS_TOKEN

AGENTINFER_CI_ARTIFACT_QUEUE=$(mktemp -d)
export AGENTINFER_CI_ARTIFACT_QUEUE
BUILDKITE_AGENT_ACCESS_TOKEN="$artifact_token" python3 -m tests.e2e.helpers.ci_artifacts &
artifact_uploader_pid=$!
unset artifact_token

upload_test_artifacts() {
  status=$?
  trap - EXIT
  if [ "$status" -ne 0 ]; then
    python3 -m tests.e2e.helpers.ci_output || true
  fi
  touch "$AGENTINFER_CI_ARTIFACT_QUEUE/finish"
  if ! wait "$artifact_uploader_pid"; then
    if [ "$status" -eq 0 ]; then
      status=1
    fi
  fi
  exit "$status"
}

trap upload_test_artifacts EXIT
