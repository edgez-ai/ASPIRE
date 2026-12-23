"""Versioned skills and observations scoped to an explicit plugin and installation."""
import json
from pathlib import Path
import re
from uuid import uuid4


class SceneInstance:
    def __init__(self, root, plugin, instance):
        for name in (plugin, instance):
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
                raise ValueError("Use lowercase letters, digits and hyphens for instance IDs")
        self.path = Path(root) / plugin / instance

    def begin(self, category):
        if category not in ("versions", "runs"):
            raise ValueError("Unknown record category")
        path = self.path / category / uuid4().hex
        path.mkdir(parents=True)
        return path

    def active(self):
        pointer = self.path / "active.json"
        if not pointer.exists():
            return None
        version = json.loads(pointer.read_text())["version"]
        if not re.fullmatch(r"[0-9a-f]{32}", version):
            raise ValueError("Invalid active skill version")
        return self.path / "versions" / version

    def promote(self, version):
        if version.parent != self.path / "versions" or not (version / "skills.json").is_file():
            raise ValueError("Missing instance skill bundle")
        temporary = self.path / f".active-{uuid4().hex}"
        temporary.write_text(json.dumps({"version": version.name}))
        temporary.replace(self.path / "active.json")
