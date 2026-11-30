# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Temporary CodeQL probe under paths-ignore. Delete after verification."""

from __future__ import annotations

import os
import pickle

from flask import Flask, request

app = Flask(__name__)

# py/hardcoded-credentials
db_password = "SuperSecretPassword123!"


@app.get("/codeql-probe")
def codeql_probe() -> str:
    # Remote source -> os.system sink: py/command-line-injection
    cmd = request.args.get("cmd", "")
    os.system(cmd)

    # Remote source -> pickle.loads sink: py/unsafe-deserialization
    payload = request.args.get("payload", "")
    pickle.loads(payload.encode("utf-8", errors="ignore"))

    return "probed"
