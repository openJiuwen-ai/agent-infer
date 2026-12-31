# Build the pinned upstream office image as workspace-bench:local first.
FROM workspace-bench:local AS official
ARG UPSTREAM_URL=https://github.com/OpenDataBox/Workspace-Bench.git
RUN git init /src && git -C /src fetch --depth 1 "$UPSTREAM_URL" 3fbd0f1a136720fece86786545983e26642c3db2 && git -C /src checkout --detach FETCH_HEAD

FROM workspace-bench:local
WORKDIR /opt/workspacebench/evaluation
COPY --from=official /src/evaluation/package*.json ./
RUN npm ci --omit=dev
COPY --from=official /src/evaluation/baselines ./baselines
COPY --from=official /src/evaluation/vendor ./vendor
COPY --from=official /src/evaluation/src ./src
RUN python3 -c 'import pdfplumber, pypdf, pptx, reportlab, yaml'
WORKDIR /tmp
