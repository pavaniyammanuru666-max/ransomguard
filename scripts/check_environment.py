"""Checks that Python and every required library can be imported."""
import importlib
import sys

PACKAGES = ["numpy", "pandas", "sklearn", "lightgbm", "matplotlib",
            "joblib", "pefile", "huggingface_hub", "thrember"]

print("Python:", sys.version.split()[0])
failed = []
for name in PACKAGES:
    try:
        module = importlib.import_module(name)
        print(f"OK    {name} {getattr(module, '__version__', '')}")
    except Exception as error:
        print(f"FAIL  {name}: {error}")
        failed.append(name)

print("\nEnvironment ready." if not failed else f"\nFix these first: {failed}")
