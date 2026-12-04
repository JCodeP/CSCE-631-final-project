"""Download every Syzygy table file (.rtbw / .rtbz) listed on a web directory page.

Usage (one folder URL per run; copy the URL of the 3-4-5 folder from your browser):

    python download_syzygy.py <folder-url> [<folder-url> ...] [--out C:\\chess\\syzygy]

Example:
    python download_syzygy.py https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/ ^
                              https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/ --out C:\\chess\\syzygy

Files that already exist with the right size are skipped, so you can stop (Ctrl+C) and run it again to resume.
Needs only the Python standard library.
"""
import argparse
import os
import re
import sys
import time
import urllib.parse
import urllib.request

EXT = (".rtbw", ".rtbz")


def list_files(url):
    req = urllib.request.Request(url, headers={"User-Agent": "syzygy-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8", "replace")
    names = []
    for href in re.findall(r'href="([^"]+)"', html, flags=re.I):
        name = urllib.parse.unquote(href.split("?")[0].split("#")[0]).rsplit("/", 1)[-1]
        if name.lower().endswith(EXT) and name not in names:
            names.append(name)
    return names


def remote_size(url):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "syzygy-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length", -1))
    except Exception:
        return -1


def download(url, path):
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "syzygy-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="+", help="folder URL(s) that list .rtbw / .rtbz files")
    ap.add_argument("--out", default="syzygy", help="folder to save the files in (default: ./syzygy)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    total = fetched = skipped = failed = 0
    t0 = time.time()
    for base in args.urls:
        if not base.endswith("/"):
            base += "/"
        try:
            names = list_files(base)
        except Exception as e:
            print(f"[error] could not read {base}: {e}")
            failed += 1
            continue
        if not names:
            print(f"[warning] no .rtbw/.rtbz links found at {base}. Is this the folder page itself?")
            continue
        print(f"{base}: {len(names)} files")
        for i, name in enumerate(names, 1):
            total += 1
            url, path = base + urllib.parse.quote(name), os.path.join(args.out, name)
            size = remote_size(url)
            if os.path.exists(path) and (size < 0 or os.path.getsize(path) == size):
                skipped += 1
                continue
            try:
                download(url, path)
                fetched += 1
                print(f"  [{i}/{len(names)}] {name}  ({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)
            except KeyboardInterrupt:
                print("\nStopped. Run the same command again to resume.")
                sys.exit(1)
            except Exception as e:
                failed += 1
                print(f"  [{i}/{len(names)}] FAILED {name}: {e}")
    print(f"\nDone in {time.time() - t0:.0f}s: {fetched} downloaded, {skipped} already present, {failed} failed "
          f"({total} files). Folder: {os.path.abspath(args.out)}")
    print("Next: put  SYZYGY_PATH=" + os.path.abspath(args.out) + "  in your .env, then run "
          "python experiments.py ground-truth --rebuild")
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()