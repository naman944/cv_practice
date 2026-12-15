

import importlib

packages = [
    "torch",
    "torchvision",
    "albumentations",
    "matplotlib",
    "pandas",
    "sklearn"
]

for package in packages:
    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "Version unavailable")
        print(f"{package}: INSTALLED ({version})")

    except Exception as e:
        print(f"{package}: ERROR ({e})")

