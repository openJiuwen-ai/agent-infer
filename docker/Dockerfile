ARG CI_BASE_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.31.0

# Build the exact ZCode CLI supported by the adapter, with its pinned toolchain.
FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/library/node:24.14.0-bookworm AS zcode-build
ARG ZCODE_COMMIT=a9fe401eede6e6e5e01be9048679c206fe6f02d9
ARG ZCODE_REPOSITORY=https://github.com/zai-org/ZCode.git
RUN npm install -g pnpm@10.33.2
WORKDIR /opt/zcode
RUN git init . \
 && git remote add origin "${ZCODE_REPOSITORY}" \
 && for fetch_attempt in 1 2 3; do \
      echo "Fetching ZCode source (attempt ${fetch_attempt}/3)"; \
      if git -c http.version=HTTP/1.1 fetch --depth 1 origin "${ZCODE_COMMIT}"; then break; fi; \
      if [ "${fetch_attempt}" -eq 3 ]; then exit 1; fi; \
      sleep 5; \
    done \
 && git checkout --detach FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${ZCODE_COMMIT}" \
 && pnpm install --frozen-lockfile \
 && pnpm --filter @zcode/cli... build \
 && test "$(node apps/zcode-cli/packages/cli/dist/zcode.cjs --version)" = "0.17.1"

FROM ${CI_BASE_IMAGE} AS ci-deps
ARG CI_ACCELERATOR=cuda

# Unit tests create throwaway repos with `git init` / `git commit`.
# curl/xz unpack the Node tarball used by the DSH functional E2E.
# sudo is required when the DSH step stays root and wraps plan-subagent
# with `sudo -u test-user`.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git sudo xz-utils tmux bubblewrap socat \
 && rm -rf /var/lib/apt/lists/*

# DSH 0.2.1-rc.2 for the unified AgentBench functional suite. Install under /usr/local
# so the non-root user from ci-entrypoint.sh can execute node and dsh.
# Node 24 is inside the supported range (^22.19.0 || >=24).
ARG NODE_VERSION=24.22.1
# Keep the pinned Node distribution intact and verify it against upstream hashes.
# npm stays upstream so newly published transitive dependencies remain available.
RUN case "$(uname -m)" in aarch64) node_arch=arm64 ;; x86_64) node_arch=x64 ;; *) exit 1 ;; esac \
 && curl -fsSL "https://mirrors.huaweicloud.com/nodejs/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${node_arch}.tar.xz" \
      -o /tmp/node.tar.xz \
 && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" -o /tmp/node-shasums.txt \
 && expected_node_sha="$(awk -v name="node-v${NODE_VERSION}-linux-${node_arch}.tar.xz" '$2 == name {print $1}' /tmp/node-shasums.txt)" \
 && test -n "$expected_node_sha" \
 && printf '%s  /tmp/node.tar.xz\n' "$expected_node_sha" | sha256sum -c - \
 && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 \
 && rm /tmp/node.tar.xz /tmp/node-shasums.txt \
 && npm install --global --prefix /usr/local \
      --registry https://registry.npmjs.org \
      --allow-scripts=@deepseek-ai/dsh-subprocess-local,koffi,node-pty,@google/genai,protobufjs \
      @deepseek-ai/dsh@0.2.1-rc.2 \
 && node --version \
 && dsh --version

# Accept the CI agent's Python index without invalidating the Node layers.
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/

# Keep AgentInfer settings in VllmConfig for the scheduler. The Ascend
# plugin must exclude this extension from its strict backend-only schema.
# Serve drops privileges, so its UID must be able to load the bundled custom ops.
RUN if [ "$CI_ACCELERATOR" = ascend ]; then \
      python3 -c 'import sys; assert sys.version_info >= (3, 11)' \
      && config="$(python3 -c 'import importlib.util as u; print(next(iter(u.find_spec("vllm_ascend").submodule_search_locations)))')/ascend_config.py" \
      && test "$(grep -c '^    _NON_USER_INPUT_KEYS = {' "$config")" = 1 \
      && sed -i '/^    _NON_USER_INPUT_KEYS = {/a\        "agentcache",' "$config" \
      && python3 -m py_compile "$config" \
      && chmod -R a+rX "$(dirname "$config")/_cann_ops_custom"; \
    else \
      nvjitlink_version="$(python3 -c 'from importlib.metadata import version; print(version("nvidia-nvjitlink"))')" \
      && pip install --no-cache-dir --no-deps --force-reinstall "nvidia-nvjitlink==${nvjitlink_version}" \
      && python3 -c "import torch; import vllm"; \
    fi

# Install deps before COPY so unchanged deps hit layer cache across PRs (vllm-omni deps-cache pattern).
RUN pip install --no-cache-dir \
      'huggingface-hub>=1.5.0,<2.0' \
      datasets 'pyarrow>=14.0.1' matplotlib 'psutil>=6' zstandard \
      pytest 'pytest-cov>=4.0' pytest-timeout pytest-html pytest-xdist \
      'setuptools>=68,<85' wheel \
 && pip install --no-cache-dir \
      'huggingface-hub>=1.5.0,<2.0' --force-reinstall

ENV HF_ENDPOINT=https://hf-mirror.com \
    HF_HOME=/home/models \
    HF_HUB_CACHE=/home/models/hub \
    HOME=/tmp/ci-home

# Jiuwen's sandbox mounts /usr but not /etc/alternatives. Keep the base image's
# Python interpreter reachable inside the sandbox before creating the venv.
RUN python3_target="$(readlink -f /usr/bin/python3)" \
 && test -x "$python3_target" \
 && if [ "$python3_target" != /usr/bin/python3 ]; then \
      ln -sfn "$python3_target" /usr/bin/python3; \
    fi

# Copy the entrypoint before the repo so dependency layers stay cached.
# It preserves the Buildkite user's UID for unprivileged tests.
COPY docker/ci-entrypoint.sh /usr/local/bin/ci-entrypoint.sh
RUN chmod 755 /usr/local/bin/ci-entrypoint.sh \
 && mkdir -p /tmp/ci-home

ENTRYPOINT ["/usr/local/bin/ci-entrypoint.sh"]
CMD ["/bin/bash"]

# Functional and accuracy jobs share the same agent runtimes.
FROM ci-deps AS agent-deps

ARG CLAUDE_CODE_VERSION=2.1.323
RUN npm install --global --prefix /usr/local \
      --registry https://registry.npmjs.org \
      --allow-scripts=@anthropic-ai/claude-code \
      "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
 && claude --version

# WorkSwarm provides the JiuwenSwarm commands in an isolated Python environment.
ARG JIUWENSWARM_VERSION=0.2.8
RUN python3 -m venv --system-site-packages /opt/jiuwenswarm \
 && /opt/jiuwenswarm/bin/pip install --no-cache-dir "workswarm==${JIUWENSWARM_VERSION}" \
 && for command in jiuwenswarm jiuwenswarm-init jiuwenswarm-start jiuwenbox-server; do \
      test -x "/opt/jiuwenswarm/bin/$command" \
      && ln -s "/opt/jiuwenswarm/bin/$command" "/usr/local/bin/$command" || exit 1; \
    done

# The scorer uses a separate Python environment to preserve vLLM dependencies.
RUN apt-get update \
 && apt-get install -y --no-install-recommends docker.io docker-compose-v2 \
 && docker compose version \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/agentbench/swebench-venv \
 && /opt/agentbench/swebench-venv/bin/python -m pip install \
      'swebench==4.1.0' 'numpy>=2' \
 && /opt/agentbench/swebench-venv/bin/python -m pip check \
 && printf '%s\n' \
      'harness_python: /opt/agentbench/swebench-venv/bin/python' \
      >/opt/agentbench/evaluation.yaml

# Copy ZCode after Python dependencies so its source changes preserve their cache.
# Keep the complete workspace and adjacent resources used by the CLI.
# Independent copy layers also survive changes to the earlier dependency layers.
COPY --link --from=zcode-build /opt/zcode /opt/zcode
COPY --link --from=zcode-build /usr/local/bin/node /opt/zcode-node/bin/node
RUN sed -i '1{/^#!/d;}' /opt/zcode/apps/zcode-cli/packages/cli/dist/zcode.cjs \
 && sed -i '1i#!/opt/zcode-node/bin/node' /opt/zcode/apps/zcode-cli/packages/cli/dist/zcode.cjs \
 && chmod 755 /opt/zcode/apps/zcode-cli/packages/cli/dist/zcode.cjs \
 && ln -s /opt/zcode/apps/zcode-cli/packages/cli/dist/zcode.cjs /usr/local/bin/zcode \
 && ln -s /usr/local/bin/zcode /usr/local/bin/zcode-launcher \
 && test "$(zcode --version)" = "0.17.1"

# One target serves ready, nightly and CPU jobs; dependency layers precede the checkout.
FROM agent-deps AS ci

# Keep Harbor separate from the Python environment used by vLLM and pytest.
ARG CI_INSTALL_HARBOR=0
RUN if [ "${CI_INSTALL_HARBOR}" = "1" ]; then \
      python3 -m venv --system-site-packages /opt/agentbench/harbor-venv \
      && /opt/agentbench/harbor-venv/bin/python -m pip install --no-cache-dir 'harbor==0.25.0'; \
    fi

# Keep the optional task-source fallback available to root and sudo benchmarks.
ARG GITHUB_GIT_BASE_URL
ENV GITHUB_GIT_BASE_URL=${GITHUB_GIT_BASE_URL}
RUN git config --system http.version HTTP/1.1

WORKDIR /app

# Cache the runtime layer against its source and keep downloads across source changes.
ARG CI_PREPARE_TERMINALBENCH_RUNTIME=0
RUN --mount=type=bind,source=agentinfer,target=/app/agentinfer \
    --mount=type=cache,id=agentinfer-terminalbench-uv,target=/var/cache/agentinfer-terminalbench,sharing=locked \
    if [ "${CI_PREPARE_TERMINALBENCH_RUNTIME}" = "1" ]; then \
      UV_DEFAULT_INDEX=https://mirrors.huaweicloud.com/repository/pypi/simple/ \
      UV_HTTP_TIMEOUT=60 UV_NO_PROGRESS=1 \
      UV_CACHE_DIR=/var/cache/agentinfer-terminalbench/wheels \
      UV_PYTHON_INSTALL_DIR=/var/cache/agentinfer-terminalbench/python \
      PYTHONDONTWRITEBYTECODE=1 \
      /opt/jiuwenswarm/bin/python -m agentinfer.agentbench.benchkit.jiuwenswarm_runtime \
        --output-dir /opt/agentbench/terminalbench-runtime; \
    fi

COPY . .
RUN pip install --no-cache-dir \
      -e . --no-deps
