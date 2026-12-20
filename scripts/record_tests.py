"""Run the test suite and write data/test_results.json, which the demo page shows.

    python scripts/record_tests.py
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = os.path.join(tmp, "junit.xml")
        code = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests", f"--junitxml={xml_path}"],
                               cwd=ROOT)
        root = ET.parse(xml_path).getroot()
    tests = []
    for case in root.iter("testcase"):
        failed = case.find("failure") is not None or case.find("error") is not None
        skipped = case.find("skipped") is not None
        tests.append({
            "file": case.get("classname", "").split(".")[-1] + ".py",
            "name": case.get("name"),
            "status": "failed" if failed else "skipped" if skipped else "passed",
            "seconds": round(float(case.get("time", 0)), 3),
        })
    out = {
        "run_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "python": ".".join(platform.python_version_tuple()[:2]),
        "passed": sum(t["status"] == "passed" for t in tests),
        "total": len(tests),
        "tests": tests,
    }
    with open(os.path.join(ROOT, "data", "test_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{out['passed']}/{out['total']} passed, written to data/test_results.json")
    return code


if __name__ == "__main__":
    sys.exit(main())
