import os, re, shutil, subprocess, sys, unittest
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.check_call([sys.executable, "make_demo.py"], cwd=ROOT, stdout=subprocess.DEVNULL)
        cls.html = open(os.path.join(ROOT, "demo.html"), encoding="utf-8").read()

    def test_no_external_requests(self):
        self.assertEqual(re.findall(r'(?:src|href)\s*=\s*["\']https?://', self.html), [])
        self.assertNotIn("fetch(", self.html)
        self.assertNotIn("XMLHttpRequest", self.html)

    def test_data_embedded_and_script_safe(self):
        self.assertEqual(self.html.count("<script>"), 1)
        self.assertEqual(self.html.count("</script>"), 1)
        self.assertNotIn("/*DATA*/null", self.html)

    def test_scope_text_present_and_no_overclaiming(self):
        low = self.html.lower()
        self.assertIn("partial reanalysis", low)
        self.assertIn("no statistical test", low)
        for bad in ("indistinguishable", "as good as humans", "proves", "replicat" + "ed the paper"):
            self.assertNotIn(bad, low)

    def test_no_personal_strings(self):
        for s in ("/downloads", "/home/", "api_key", "token"):
            self.assertNotIn(s, open(os.path.join(ROOT, "demo_template.html"), encoding="utf-8").read())

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_js_counts_match_python_results(self):
        out = subprocess.run(["node", os.path.join(ROOT, "tests", "demo_check.js")], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[:500])
        self.assertIn("mismatch 0", out.stdout)
        self.assertIn("cat sum 2668 whole 2668", out.stdout)
        self.assertIn("pair sum 953 whole 953", out.stdout)

    @unittest.skipUnless(shutil.which("google-chrome"), "chrome not installed")
    def test_interactions_in_browser(self):
        import tempfile
        t = open(os.path.join(ROOT, "tests", "interact_test.js")).read()
        html = self.html.replace("</script></body>", "</script><script>" + t + "</script></body>")
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
            f.write(html)
        out = subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                              "--virtual-time-budget=3000", "--dump-dom", "file://" + f.name],
                             capture_output=True, text=True).stdout
        lines = re.findall(r"^(PASS|FAIL) .*$", out, re.M)
        self.assertGreaterEqual(len(lines), 15)
        self.assertNotIn("FAIL", lines)
        os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
