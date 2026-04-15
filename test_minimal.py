import sys
print("TEST START", file=sys.stderr)
sys.stderr.flush()

try:
    import pandas
    print("pandas OK", file=sys.stderr)
    sys.stderr.flush()
except Exception as e:
    print(f"pandas ERROR: {e}", file=sys.stderr)
    sys.stderr.flush()

try:
    from backend.app.datasets import load_imdb
    print("import OK", file=sys.stderr)
    sys.stderr.flush()
    
    df = load_imdb(max_per_label=100)
    print(f"IMDB loaded: {len(df)} rows", file=sys.stderr)
    sys.stderr.flush()
except Exception as e:
    print(f"ERROR: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()

print("TEST END", file=sys.stderr)
sys.stderr.flush()
