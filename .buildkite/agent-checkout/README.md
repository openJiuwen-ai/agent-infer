# Buildkite agent checkout

The agent-infer gate uses self-hosted agents. The repository must already be
checked out before `.buildkite/pipeline.yml` and repository hooks can run.
Install this checkout policy on the agent host to cover bootstrap, ready,
nightly, and cleanup jobs.

By default, each job starts with two chances to reach GitHub directly. A transient Git
transport failure or checkout timeout uses one chance. After both direct
attempts fail, the next two use `gh-proxy.com` over HTTPS with HTTP/1.1.
This is a third-party proxy. The fallback applies only to the public AgentInfer
repository. Keep Buildkite's commit verification enabled and verify that the
checked-out SHA matches the job's requested commit.
Buildkite limits each checkout attempt to 60 seconds and retains its default
retry backoff, checkout directory cleanup, and PR ref and commit verification.
The Git wrapper logs the route, attempt number, and Git error for each
network operation. A job fails when both routes exhaust their attempts.

Git clone and fetch keep the canonical GitHub URL in the checkout config.
The route override applies during checkout. If Git reports a non-network error, such as a missing ref,
the wrapper passes it back to the agent without switching routes.

## Install on a self-hosted agent

Copy this directory to a host-managed location, for example
`/opt/agentinfer/agent-checkout`. Make `bootstrap`, `bin/git`, and the
hook scripts executable. Set the agent's
[`bootstrap-script`](https://buildkite.com/docs/agent/cli/reference/start#bootstrap-script)
to the installed `bootstrap` executable.

In the agent's [hook directory](https://buildkite.com/docs/agent/hooks),
source the following installed scripts from the named hooks. Add the lines
to existing hooks when those hooks already exist.

| Agent hook | Script to source |
| --- | --- |
| `pre-checkout` | `/opt/agentinfer/agent-checkout/pre-checkout` |
| `post-checkout` | `/opt/agentinfer/agent-checkout/finish-checkout` |
| `pre-exit` | `/opt/agentinfer/agent-checkout/finish-checkout` |

For example, the `pre-checkout` hook contains
`. /opt/agentinfer/agent-checkout/pre-checkout`. The launcher enables the
policy for `openjiuwenai/agent-infer-gate` and the canonical HTTPS
repository. Other jobs use the standard bootstrap. Apply the configuration
to the agent instances that serve the pipeline's CPU and GPU queues.

To disable proxy fallback, set `AGENTINFER_CHECKOUT_PROXY_FALLBACK=0` in the
host's bootstrap environment. The job then makes two direct attempts. For
example, set the agent's `bootstrap-script` to
`env AGENTINFER_CHECKOUT_PROXY_FALLBACK=0 /opt/agentinfer/agent-checkout/bootstrap`.
This setting controls the agent checkout. Task-source downloads inside the CI
image independently use `GITHUB_GIT_BASE_URL`: two direct HTTP/1.1 attempts,
then two mirror attempts after network failures, with a 60-second limit per fetch.
HTTP 429 uses increasing retry waits within the same attempt budget.

After deployment, the first clone or fetch should log
`[checkout] GitHub (direct)`. If direct Git networking fails twice, the
next checkout attempt should log `[checkout] gh-proxy.com (HTTP/1.1)` when
proxy fallback is enabled.
