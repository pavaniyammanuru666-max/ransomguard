"""Shows how the 2,568 numbers are grouped (header, imports, sections...)."""
from thrember.features import PEFeatureExtractor

extractor = PEFeatureExtractor()
parts = getattr(extractor, "features", None)
if parts is None:
    print("No 'features' list found. Attributes:",
          [a for a in dir(extractor) if not a.startswith("_")])
else:
    start = 0
    for part in parts:
        print(f"{getattr(part, 'name', type(part).__name__):20s} "
              f"size {part.dim:5d}   positions {start}-{start + part.dim - 1}")
        start += part.dim
    print("Total:", start)
