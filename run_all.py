"""Reproduce every reported number from the raw corpus with one command:

    .venv/bin/python run_all.py

Steps: unit tests -> Task 1 preprocess -> Task 2 tune on validation + train + export ->
Task 3 worked examples / underflow -> Task 5 test evaluation -> extensions (validation
grid + one test run of the selected extension) -> Task 6 GPAC -> Task 7 error-analysis
evidence. All seeds are fixed (42). Takes about 4 minutes once the GPAC chunks are cached.
"""
import os
import runpy
import sys
import time
import unittest

STEPS = [("amhpos.preprocess", []), ("amhpos.train", []), ("amhpos.viterbi_demo", []),
         ("amhpos.evaluate", []), ("amhpos.extensions", ["--test"]), ("amhpos.gpac", []),
         ("amhpos.errors", [])]

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.getcwd())
    for mod, args in STEPS:
        t = time.time()
        print(f"\n=== {mod} {' '.join(args)} ===", flush=True)
        sys.argv = [mod] + args
        runpy.run_module(mod, run_name="__main__")
        print(f"--- {mod} done in {time.time() - t:.1f}s", flush=True)
        # score the manually tagged GPAC sample before the error analysis, which reads its predictions
        if mod == "amhpos.gpac" and os.path.exists("outputs/task6/manual_eval/annotation_sheet.tsv"):
            print("\n=== amhpos.gpac --evaluate ===", flush=True)
            sys.argv = ["amhpos.gpac", "--evaluate"]
            try:
                runpy.run_module("amhpos.gpac", run_name="__main__")
            except SystemExit as e:
                print(f"(GPAC manual evaluation skipped: {e})")
    print("\n=== unit tests ===")
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.discover("tests"))
    sys.exit(0 if result.wasSuccessful() else 1)
