"""Print matched tensor-type rules and optionally verify the control GGUF."""
import sys
from gguf_types import load


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: python3 match_types.py CALIBRATED_GGUF [CONTROL_GGUF]")
    ref = load(sys.argv[1])
    if len(sys.argv) == 3:
        expected = load(sys.argv[1], decoder_only=False)
        actual = load(sys.argv[2], decoder_only=False)
        if expected != actual:
            differing = sorted(k for k in expected.keys() | actual.keys()
                               if expected.get(k) != actual.get(k))
            raise ValueError("Tensor types differ: " + ", ".join(differing))
        print(f"Matched {len(expected)} tensor types and row widths.")
    else:
        for name, (_, dtype) in ref.items():
            print("^" + name.replace(".", "[.]") + "$=" + dtype)
        print("^token_embd[.]weight$=q8_0")

