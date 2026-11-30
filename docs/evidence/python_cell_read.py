"""Bytes, HTTP requests and time for Python readers to fetch one cell's monthly series from a by_cell/ file.

    CPC-Monthly/by_cell/band=16.parquet, cell 625U_30L (grid_row_u 625, grid_col_r -30; the intro animation's cell)
      -> A. local HTTP server over the release copy: answers Range requests, logs each one (bytes sent)
      -> B. each reader in its own process (no shared caches), same query: year, month, cpc_precip
             where grid_row_u = 625 and grid_col_r = -30
      -> C. check: every reader returns the 564 values read locally with pyarrow
      -> D. each reader again against data.source.coop, 5 runs, median seconds (bytes and requests come from A);
             the library is imported before the clock starts
      -> E. DataFusion: its own counters (EXPLAIN ANALYZE), since its Http store refuses the http:// server of A
      -> docs/evidence/python_cell_read.json and a table on stdout

    A counts bytes the server sent, including probe GETs a client hangs up on (fsspec does this; at source.coop
    aiohttp counts only what it read, so pandas shows less there). Seconds vary run to run with the network.

    The file has 134 row groups of 1,024 cells x 564 months, sorted by cell, with a page index. A reader that only
    filters by row group fetches the cell's whole row group; one that uses the page index fetches only its pages.

    python docs/evidence/python_cell_read.py /data/Major-TOM/climate-release      (Slurm CPU job)
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FILE = "CPC-Monthly/by_cell/band=16.parquet"
ROW, COL = 625, -30
REMOTE = "https://data.source.coop/major-tom/climate"
READERS = ["pandas", "pandas-nocache", "duckdb", "polars", "datafusion"]
OUT = Path(__file__).with_suffix(".json")
LOG: list[dict] = []


# ---------- A. local server ----------

class RangeHandler(BaseHTTPRequestHandler):
    """Serves files under `root` with single Range requests (bytes=a-b, a-, -n) and logs every response."""
    root: Path

    def _span(self, size: int) -> tuple[int, int] | None:
        spec = self.headers.get("Range")
        if not spec:
            return None
        a, b = spec.removeprefix("bytes=").split(",")[0].split("-")
        if a == "":
            return size - int(b), size - 1
        return int(a), min(int(b) if b else size - 1, size - 1)

    def _respond(self, body: bool) -> None:
        path = self.root / self.path.lstrip("/").split("?")[0]
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        span = self._span(size)
        start, end = span or (0, size - 1)
        self.send_response(206 if span else 200)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Last-Modified", self.date_time_string(int(path.stat().st_mtime)))
        self.send_header("ETag", f'"{size}"')
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        sent, aborted = 0, False
        if body:                                            # in 64 KiB chunks, so a client that hangs up mid-response
            with path.open("rb") as f:                      # is counted for what it actually received
                f.seek(start)
                while sent < end - start + 1:
                    chunk = f.read(min(65536, end - start + 1 - sent))
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        aborted = True
                        break
                    sent += len(chunk)
        LOG.append({"method": self.command, "range": self.headers.get("Range"), "bytes": sent, "aborted": aborted})

    def do_GET(self) -> None:
        self._respond(body=True)

    def do_HEAD(self) -> None:
        self._respond(body=False)

    def log_message(self, *args) -> None:                   # quiet; LOG holds the record
        pass


# ---------- B. readers (each run in a child process) ----------

def read(reader: str, url: str) -> list[float]:
    """One cell's cpc_precip in (year, month) order, read from `url` by `reader`."""
    cols, where = "year, month, cpc_precip", f"grid_row_u = {ROW} AND grid_col_r = {COL}"
    if reader in ("pandas", "pandas-nocache"):              # as the intro animation: pyarrow + fsspec, row-group filters
        import fsspec                                       # -nocache: no 5 MiB read-ahead past each requested range
        import pandas as pd
        options = {"cache_type": "none"} if reader == "pandas-nocache" else {}
        https = fsspec.filesystem("https" if url.startswith("https") else "http", **options)
        df = pd.read_parquet(url, filesystem=https,
                             columns=["year", "month", "cpc_precip"],
                             filters=[("grid_row_u", "=", ROW), ("grid_col_r", "=", COL)])
    elif reader == "duckdb":
        import duckdb
        con = duckdb.connect()
        con.execute("LOAD httpfs")
        df = con.execute(f"SELECT {cols} FROM read_parquet('{url}') WHERE {where}").df()
    elif reader == "polars":
        import polars as pl
        df = (pl.scan_parquet(url).filter((pl.col("grid_row_u") == ROW) & (pl.col("grid_col_r") == COL))
              .select("year", "month", "cpc_precip").collect().to_pandas())
    elif reader == "datafusion":
        import datafusion
        from datafusion.object_store import Http
        host = url.split("/", 3)
        ctx = datafusion.SessionContext()
        ctx.register_object_store(f"{host[0]}//", Http(f"{host[0]}//{host[2]}"), host[2])
        ctx.register_parquet("t", url)
        df = ctx.sql(f"SELECT {cols} FROM t WHERE {where}").to_pandas()
    else:
        raise ValueError(reader)
    return [float(v) for v in df.sort_values(["year", "month"])["cpc_precip"]]


def child(reader: str, url: str) -> None:
    """Import the reader's library first (not timed), then time the read."""
    import importlib
    for module in ["pandas", "fsspec", "pyarrow.parquet"] if reader.startswith("pandas") else [reader]:
        importlib.import_module(module)
    start = time.perf_counter()
    values = read(reader, url)
    print(json.dumps({"seconds": time.perf_counter() - start, "values": values}))


def run_child(reader: str, url: str) -> dict:
    p = subprocess.run([sys.executable, __file__, "--child", reader, url], capture_output=True, text=True)
    if p.returncode:
        return {"error": p.stderr.strip().splitlines()[-1]}
    return json.loads(p.stdout.strip().splitlines()[-1])


# ---------- main ----------

def reference(release: Path) -> list[float]:
    """C. the cell's values read locally with pyarrow, the yardstick for every reader."""
    import pyarrow.parquet as pq
    t = pq.read_table(release / FILE, columns=["year", "month", "cpc_precip"],
                      filters=[("grid_row_u", "=", ROW), ("grid_col_r", "=", COL)]).to_pandas()
    return [float(v) for v in t.sort_values(["year", "month"])["cpc_precip"]]


def datafusion_metrics(url: str) -> dict:
    """E. DataFusion's own counters for the query (its Http store refuses plain http://, so A cannot log it)."""
    import re

    import datafusion
    from datafusion.object_store import Http
    host = url.split("/", 3)
    ctx = datafusion.SessionContext()
    ctx.register_object_store(f"{host[0]}//", Http(f"{host[0]}//{host[2]}"), host[2])
    ctx.register_parquet("t", url)
    plan = " ".join(str(r[2]) for r in ctx.sql(
        f"EXPLAIN ANALYZE SELECT year, month, cpc_precip FROM t "
        f"WHERE grid_row_u = {ROW} AND grid_col_r = {COL}").to_pandas().itertuples())
    keys = ("bytes_scanned", "row_groups_pruned_statistics", "page_index_rows_pruned")
    return {k: m.group(1).strip() for k in keys if (m := re.search(rf"{k}=([^,\]]+)", plan))}


def main(release: Path) -> None:
    RangeHandler.root = release
    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    local = f"http://127.0.0.1:{server.server_port}/{FILE}"
    ref = reference(release)
    rows = []
    for reader in READERS:
        LOG.clear()
        r = run_child(reader, local)                                                    # A + B
        row = {"reader": reader, "requests": len(LOG), "bytes": sum(x["bytes"] for x in LOG),
               "log": list(LOG), "rows": len(r.get("values", [])),
               "same_values": r.get("values") == ref, "error": r.get("error")}           # C
        runs = [run_child(reader, f"{REMOTE}/{FILE}") for _ in range(5)]                # D
        ok = [x for x in runs if "error" not in x]
        row["remote_error"] = next((x["error"] for x in runs if "error" in x), None)
        row["remote_seconds"] = [x["seconds"] for x in ok]
        row["remote_same_values"] = bool(ok) and all(x["values"] == ref for x in ok)
        row["remote_median_seconds"] = statistics.median(row["remote_seconds"]) if ok else None
        rows.append(row)
        print(reader, {k: v for k, v in row.items() if k != "log"}, flush=True)
    server.shutdown()
    metrics = datafusion_metrics(f"{REMOTE}/{FILE}")                                    # E
    OUT.write_text(json.dumps({"file": FILE, "cell": "625U_30L", "reference_rows": len(ref),
                               "measured": time.strftime("%Y-%m-%d"), "readers": rows,
                               "datafusion_metrics": metrics}, indent=1) + "\n")
    print("\n| Reader | Requests (local) | Bytes (local) | Same values | Median s, source.coop (5 runs) | "
          "Same values, source.coop |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        s = r["remote_median_seconds"]
        local = (f"{r['requests']} | {r['bytes'] / 1e6:.2f} MB | {r['same_values']}" if not r["error"]
                 else "- | - | -")
        print(f"| {r['reader']} | {local} | {f'{s:.2f}' if s else r['remote_error']} | {r['remote_same_values']} |")
    print("\nDataFusion, own metrics (EXPLAIN ANALYZE, source.coop):", json.dumps(metrics))


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main(Path(sys.argv[1]))
