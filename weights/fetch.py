"""Downloads the trained weights in runs.json and adds them to the explainer server's runs, so the page can chart
and play them without training. Standard library only.

    python3 weights/fetch.py                 # download from the GitHub release
    python3 weights/fetch.py --from DIR      # install files already downloaded into DIR

Then start the server (uv run armstrong_camera/grid/grid_server.py) and open http://127.0.0.1:8790.
"""
import argparse, gzip, hashlib, json, os, pathlib, sqlite3, sys, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
# The server's folder, as armstrong_camera/grid/runs.py sets it.
RUNS_DIR = pathlib.Path(os.environ.get("RUNS_DIR", ROOT / "armstrong_camera" / "grid" / "outputs" / "runs"))
# Must match SCHEMA in armstrong_camera/grid/runs.py.
SCHEMA = """CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, batch INTEGER NOT NULL, demo TEXT NOT NULL, learner TEXT NOT NULL, settings TEXT NOT NULL,
    target_steps INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'queued', steps INTEGER NOT NULL DEFAULT 0,
    history TEXT NOT NULL DEFAULT '[]', best TEXT, error TEXT, created REAL NOT NULL, finished REAL)"""
INSTALLED = RUNS_DIR / "pretrained.json"  # which release files are already in the database, and as which run


def download(url, attempts=3):
    """A stalled connection would otherwise hang forever, so each try has a timeout."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError as error:
            if attempt == attempts:
                sys.exit(f"{url}: {error}")
            print(f"  retrying after: {error}", flush=True)
            time.sleep(2 * attempt)


def fetch(item, source):
    """One release file, given as a runs.json entry with file, url, bytes and sha256."""
    if source:
        data = (pathlib.Path(source) / item["file"]).read_bytes()
    else:
        print(f"downloading {item['file']} ({item['bytes'] / 1e6:.1f} MB)", flush=True)
        data = download(item["url"])
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        sys.exit(f"{item['file']}: checksum does not match runs.json")
    return gzip.decompress(data) if item["file"].endswith(".gz") else data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", help="a folder holding the release files")
    args = parser.parse_args()
    manifest = json.loads((HERE / "runs.json").read_text())
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    installed = json.loads(INSTALLED.read_text()) if INSTALLED.exists() else {}
    database = sqlite3.connect(RUNS_DIR / "runs.sqlite")
    database.execute(SCHEMA)
    batch = database.execute("SELECT COALESCE(MAX(batch), 0) + 1 FROM runs").fetchone()[0]
    for run in manifest["runs"]:
        key = f"{manifest['release']}/{run['file']}"
        if key in installed and database.execute("SELECT 1 FROM runs WHERE id = ?", (installed[key],)).fetchone():
            print(f"{run['file']}: already installed as run {installed[key]}")
            continue
        weights = fetch(run, args.source)
        now = time.time()
        with database:
            run_id = database.execute(
                "INSERT INTO runs (batch, demo, learner, settings, target_steps, status, steps, history, best, created, finished)"
                " VALUES (?, ?, ?, ?, ?, 'done', ?, ?, ?, ?, ?)",
                (batch, run["demo"], run["learner"], json.dumps(run["settings"]), run["target_steps"], run["steps"],
                 json.dumps(run["history"]), json.dumps(run["best"]), now, now)).lastrowid
        suffix = ".npy" if run["file"].endswith(".npy.gz") else ".pt"
        (RUNS_DIR / f"{run_id}{suffix}").write_bytes(weights)
        if "game" in run:  # Trazzi's page replays a recorded greedy game, as runs.py writes it after training
            (RUNS_DIR / f"{run_id}.game.json").write_bytes(fetch(run["game"], args.source))
        installed[key] = run_id
        INSTALLED.write_text(json.dumps(installed, indent=1))
        print(f"{run['file']}: installed as run {run_id}")
    database.close()


if __name__ == "__main__":
    main()
