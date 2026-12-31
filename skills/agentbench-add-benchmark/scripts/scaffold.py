# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Create a self-contained file-delivery benchmark plugin without editing BenchKit."""

import argparse
import re
from pathlib import Path

from agentinfer.agentbench.benchkit.discovery import ID_PATTERN, discover

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--root", type=Path, default=Path("plugins"))
    parser.add_argument("--agent", choices=["dsh", "jiuwenswarm", "claude", "zcode"], default="dsh")
    args = parser.parse_args()
    if not re.fullmatch(ID_PATTERN, args.id) or args.id == "swebench" or args.id in discover():
        parser.error("Expected a new, lowercase benchmark ID")
    target = args.root.resolve() / args.id
    if target.exists():
        parser.error(f"Refusing to overwrite {target}")
    profile = "agent.code.normal" if args.agent == "jiuwenswarm" else "single"
    endpoint = "/v1/messages" if args.agent == "claude" else "/v1/chat/completions"
    values = {"ID": args.id, "AGENT": args.agent, "PROFILE": profile, "ENDPOINT": endpoint}
    target.mkdir(parents=True)
    for template in sorted(TEMPLATES.rglob("*.in")):
        dest = target / template.relative_to(TEMPLATES).with_suffix("")
        dest.parent.mkdir(parents=True, exist_ok=True)
        contents = template.read_text(encoding="utf-8")
        for key, value in values.items():
            contents = contents.replace("@" + key + "@", value)
        dest.write_text(contents, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
