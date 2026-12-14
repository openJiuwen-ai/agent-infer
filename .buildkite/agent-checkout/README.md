# Buildkite agent checkout

The agent-infer gate uses self-hosted agents. The repository must already be
checked out before `.buildkite/pipeline.yml` and repository hooks can run.
Install this checkout policy on the agent host to cover bootstrap, ready,
nightly, and cleanup jobs.

Each job starts with two chances to reach GitHub directly. A transient Git
transport failure or checkout timeout uses one chance. After both direct
attempts fail, the next two use `ghfast.top` over HTTPS with HTTP/1.1.
Buildkite limits each checkout attempt to 60 seconds and retains its default
retry backoff, checkout directory cleanup, and PR ref and commit verification.
The Git wrapper logs the route, attempt number, and Git error for each
network operation. A job fails when both routes exhaust their attempts.

Git clone and fetch keep the canonical GitHub URL in the checkout config.
The route override is scoped to the public AgentInfer repository and to the
checkout phase. If Git reports a non-network error, such as a missing ref,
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

After deployment, the first clone or fetch should log
`[checkout] GitHub (direct)`. If direct Git networking fails twice, the
next checkout attempt should log `[checkout] ghfast.top (HTTP/1.1)`.
