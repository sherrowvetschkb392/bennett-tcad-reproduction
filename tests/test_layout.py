"""Catch broken repository links, demo assets and module commands after moves."""

import re
import unittest
from urllib.parse import unquote, urlsplit

from ws2 import ROOT


class ProjectLayout(unittest.TestCase):
    def check_links(self, source, targets):
        for target in targets:
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            with self.subTest(source=source.name, link=target):
                path = (source.parent / unquote(url.path)).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), path)

    def test_documentation(self):
        for source in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]:
            text = source.read_text(encoding="utf-8")
            self.check_links(source, re.findall(r"\]\(([^)]+)\)", text))
            for module in re.findall(r"-m (ws2(?:\.\w+)+)", text):
                with self.subTest(source=source.name, module=module):
                    self.assertTrue(
                        ROOT.joinpath(*module.split(".")).with_suffix(".py").is_file()
                    )

    def test_replay_assets(self):
        page = ROOT / "docs" / "index.html"
        html = page.read_text(encoding="utf-8")
        self.check_links(page, re.findall(r'(?:href|src)="([^"]+)"', html))
