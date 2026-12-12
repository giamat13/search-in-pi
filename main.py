"""Search digits of pi stored compressed on disk.

    python main.py 100   # download until parts/ holds 100 GB, then search
    python main.py       # search what is already downloaded
    python main.py compute 1000000  # no download: compute that many digits, then search
    python main.py compute 1000000 100  # both at once; the longer of the two is searched
    python main.py stream 100  # search 100 GB without saving it (parts already on disk are reused)
    python main.py --search shalom  # letters become numbers: A=01..Z=26, א=01..ת=22
    python main.py --rule rules/date.py --show 10  # your own rule: any date (see rules/date.py)
    python main.py real  # every search answers ∞ (true if pi is normal, which is unproven)

Source: Google's 100 trillion digits, in y-cruncher .ycd files. Every 8 bytes
hold 19 digits (42% of plain text), so the parts are saved as downloaded.

Options (see --help): --search, --rule, --show, --context, --dir, --workers, --downloads, --keep-free
"""
import time

START = time.time()  # the clock of --seconds starts here, before the slow imports
import argparse
import ctypes
import importlib.util
import itertools
import json
import multiprocessing
import math
import re
import string
import os
import shutil
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait

import gmpy2
import numpy as np
import requests

URL = "https://storage.googleapis.com/pi100t/Pi%20-%20Dec%20-%20Chudnovsky/Pi%20-%20Dec%20-%20Chudnovsky%20-%20{}.ycd"
MAX_COMPUTE = 1_000_000_000
USE_DISK = True  # may the parts already on disk be used?
SAVE = False  # save what is fetched or computed while searching (--save)
DEADLINE = None  # auto --seconds: the time the whole run must end
OVERHEAD = 0.4  # seconds for starting up and stopping, inside the budget
RESUME = None  # --resume: (digits already searched, matches in them, their first positions)
PARTIAL = {}  # the search in progress: label, count, found, digits (printed if time runs out)
PREFIX = b""  # digits after the point already in RAM; the parts are searched after them
GRID = 0  # --grid: digits per picture row; hits are then printed as 🖼 lines for the page to draw
GRID_CONTEXT = 3  # --grid-context: picture rows to show above and below a hit
FIRST = float("inf")  # --first: search only this many digits
COMPUTE = 0  # auto: digits to compute while the disk and the net are searched; whichever reaches further wins
UNTIL = 0  # --until: stop searching once this many matches were found (0 = search it all)
PARTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts")
FILE_DIGITS = 100_000_000_000  # digits in each source file
DATA_START = 200               # header bytes before the first word
PART_WORDS = 12_500_000        # 100 MB per part; don't change while parts/ has files
MIN_FREE = 100 * 1024**3       # never fill the drive below this (--keep-free)
BUDGET = float("inf")          # most bytes the saved parts may take (--budget); infinite = until MIN_FREE is left
STREAM_PARTS = 0               # stream mode: how many parts to search; 0 = those on disk
HEBREW = "אבגדהוזחטיכלמנסעפצקרשת"
FINALS = str.maketrans("ךםןףץ", "כמנפצ")
MAX_RETRIES = 10
DOWNLOADS = 6
SEARCHERS = max((os.cpu_count() or 2) - 2, 1)  # each needs about 150 MB of RAM; two cores left for the rest
DOWNLOADED = None  # [bytes downloaded, bytes read from disk] by all search processes, shared (see init_worker)
PEEK_WORDS = 500_000  # 4 MB: the first look at pi when nothing is saved
CHUNK = 1 << 20  # words decompressed and searched at a time by scan_part
class Counted:
    """A file whose reads are added to the shared counter."""

    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def __getattr__(self, name):  # write, seek, close, closed...
        return getattr(self.f, name)

    def read(self, n: int = -1):
        data = self.f.read(n)
        if DOWNLOADED is not None:
            with DOWNLOADED.get_lock():
                DOWNLOADED[1] += len(data)
        return data


def counted_open(path: str, mode: str):
    return Counted(open(path, mode))


def part_path(i: int, folder: str = None, ext: str = "bin") -> str:
    return os.path.join(folder or PARTS_DIR, f"part_{i:06d}.{ext}")


def part_file(i: int, folder: str = None):
    """The saved file of part i as (path, plain digits?), else None. .txt holds plain digits, .bin the compressed words."""
    for ext in ("txt", "bin"):
        path = part_path(i, folder, ext)
        if os.path.exists(path):
            return path, ext == "txt"
    return None


def parts_on_disk(folder: str = None) -> int:
    """How many parts in a row from part 0 are saved (one folder listing, not a check per file)."""
    try:
        names = set(os.listdir(folder or PARTS_DIR))
    except OSError:
        return 0
    count = 0
    while os.path.basename(part_path(count)) in names or os.path.basename(part_path(count, ext="txt")) in names:
        count += 1
    return count


def pick_format(i: int, folder: str, budget: float, min_free: float):
    """How to save part i: plain digits while they fit in the budget, then compressed (2.4x smaller), else not at all."""
    _, _, words, digits = part_info(i)
    used = sum(e.stat().st_size for e in os.scandir(folder) if e.is_file())
    free = shutil.disk_usage(folder).free
    for ext, size in (("txt", digits), ("bin", words * 8)):
        if used + size <= budget and free - size > min_free:
            return ext
    return None  # shortcut: parts already saved are never squeezed to make room; raise the budget or free space instead


def part_info(i: int):
    """Return (source file, first word, number of words, number of digits) of part i."""
    file_words = -(-FILE_DIGITS // 19)
    file, k = divmod(i, -(-file_words // PART_WORDS))
    first = k * PART_WORDS
    words = min(PART_WORDS, file_words - first)
    # the last word of a file is only partly used
    return file, first, words, min(words * 19, FILE_DIGITS - first * 19)


def fetch_words(i: int, skip: int = 0, count: int = None) -> bytes:
    """Download words of part i: all of them, or `count` words after the first `skip`."""
    file, first, words, _ = part_info(i)
    count = words - skip if count is None else min(count, words - skip)
    start = DATA_START + (first + skip) * 8
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{start + count * 8 - 1}"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(URL.format(file), headers=headers, timeout=60, stream=True)
            r.raise_for_status()
            chunks = []
            for chunk in r.iter_content(1 << 20):
                chunks.append(chunk)
                if DOWNLOADED is not None:
                    with DOWNLOADED.get_lock():
                        DOWNLOADED[0] += len(chunk)
            content = b"".join(chunks)
            if r.status_code != 206 or len(content) != count * 8 or np.any(np.frombuffer(content, dtype="<u8") >= 10**19):
                raise requests.ConnectionError("Bad, truncated or corrupt response")  # a damaged copy is downloaded again, not decoded
            return content
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"⚠️  Part {i}: {e}. Retrying ({attempt})...", flush=True)
            time.sleep(attempt * 5)


def fetch_part(i: int):
    if part_file(i):
        return
    if shutil.disk_usage(PARTS_DIR).free < MIN_FREE:
        raise RuntimeError("Drive almost full, stopping.")
    raw = fetch_words(i)
    tmp = f"{part_path(i)}.{os.getpid()}.tmp"  # two downloads must not share a file
    with counted_open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, part_path(i))  # a part exists only if it is complete


def parts_for(gigabytes: float) -> int:
    count, size = 0, 0
    while size < gigabytes * 1e9:
        size += part_info(count)[2] * 8
        count += 1
    return count


POWERS = 10 ** np.arange(18, -1, -1, dtype=np.uint64)


def compress_part(i: int, folder: str):
    """Turn the plain digits file of part i into the compressed one (8 bytes per 19 digits)."""
    plain, packed = part_path(i, folder, "txt"), part_path(i, folder, "bin")
    tmp = f"{packed}.{os.getpid()}.tmp"
    with counted_open(plain, "rb") as src, counted_open(tmp, "wb") as dst:
        while block := src.read(19 << 20):
            block = block.ljust(-(-len(block) // 19) * 19, b"0")  # the last word of a part is padded
            digits = np.frombuffer(block, np.uint8).reshape(-1, 19) - ord("0")
            dst.write((digits.astype(np.uint64) * POWERS).sum(axis=1, dtype=np.uint64).astype("<u8").tobytes())
    os.replace(tmp, packed)
    os.remove(plain)


def rebalance(folder: str, budget: float):
    """Bring the saved parts under `budget` bytes: compress the most advanced plain parts first (the early ones stay
    plain unless there is no other way), and when all are compressed, drop the most advanced ones."""
    busy = set()  # parts another process holds open (Windows: PermissionError); retried on the next call
    while True:
        files = [(e.name, e.stat().st_size) for e in os.scandir(folder) if e.name.startswith("part_") and not e.name.endswith(".tmp")]
        if sum(size for _, size in files) <= budget:
            return
        plain = [name for name, _ in files if name.endswith(".txt") and name not in busy]
        try:
            if plain:
                compress_part(int(max(plain)[5:11]), folder)
            elif files and not busy:
                os.remove(os.path.join(folder, max(files)[0]))
            else:
                return
        except PermissionError:
            busy.add(max(plain) if plain else max(files)[0])


def parts_total() -> int:
    """How many parts a search covers."""
    return STREAM_PARTS or parts_on_disk()


def download(gigabytes: float):
    """Make sure the first `gigabytes` GB of parts exist (existing ones are skipped)."""
    os.makedirs(PARTS_DIR, exist_ok=True)
    count, shown = parts_for(gigabytes), 0
    start = time.time()
    pool = ThreadPoolExecutor(DOWNLOADS)
    try:
        for done, _ in enumerate(pool.map(fetch_part, range(count)), 1):
            if time.time() - shown >= 2 or done == count:
                shown = time.time()
                print(f"⬇️  {done}/{count} parts ({done / count:.1%}), {(shown - start) / 60:.0f} min", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)


def decompress(raw: bytes, digits: int) -> bytes:
    """Turn 8-byte words into ASCII digits."""
    words = np.frombuffer(raw, dtype="<u8")
    if words.max() >= 10**19:
        raise RuntimeError("Corrupt part")
    out = np.empty((len(words), 19), dtype=np.uint8)
    for s in range(0, len(words), 1 << 16):  # small blocks stay in the CPU cache
        block = out[s:s + (1 << 16)]
        # split into 1 + 9 + 9 digits, so most divisions run on fast 32-bit numbers
        high, low = np.divmod(words[s:s + (1 << 16)], np.uint64(10**9))
        top, mid = np.divmod(high, np.uint64(10**9))
        block[:, 0] = top
        for half, first_col in ((mid.astype(np.uint32), 1), (low.astype(np.uint32), 10)):
            for col in range(first_col + 8, first_col - 1, -1):
                half, block[:, col] = np.divmod(half, np.uint32(10))
    out += ord("0")
    return out.reshape(-1)[:digits].tobytes()


class Rule:
    """A search rule written as a Python file (see rules/date.py): PATTERN (regex over the digits),
    WIDTH (longest possible match) and optionally check(text) -> bool.
    shortcut: a match cut by a part boundary may count twice if a shorter alternative also matches there."""

    def __init__(self, path: str = None, pattern: str = None, width: int = None, name: str = None, bits: str = None):
        self.args = {"path": path and os.path.abspath(path), "pattern": pattern, "width": width, "name": name, "bits": bits}
        self.check, self.bits = None, bits
        if bits:  # black and white: 0 matches digits 0-4, 1 matches 5-9; counted with numpy (a regex loop is far too slow when nearly every digit matches)
            pattern, width = "".join("[0-4]" if bit == "0" else "[5-9]" for bit in bits), len(bits)
        if path:
            spec = importlib.util.spec_from_file_location("rule_file", self.args["path"])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            pattern, width = module.PATTERN, module.WIDTH
            name = getattr(module, "NAME", os.path.basename(path))
            self.check = getattr(module, "check", None)
        self.name, self.width = name, int(width)
        self.regex = re.compile(f"(?=({pattern}))".encode())  # lookahead: overlapping matches too

    def __getstate__(self):  # sent to the search processes as just how to build it again
        return self.args

    def __setstate__(self, state):
        self.__init__(**state)

    def find(self, data: bytes, limit: int, min_end: int = 0):
        """Like find_all. Matches ending before min_end were already counted with the previous part."""
        count, found = 0, []
        if self.bits:
            w, want, chunk = len(self.bits), np.array([b == "1" for b in self.bits]), 16_000_000
            for s in range(0, len(data), chunk):
                high = np.frombuffer(data, np.uint8, min(chunk + w - 1, len(data) - s), s) >= 53  # '5'
                m = len(high) - w + 1
                if m <= 0:
                    break
                ok = np.ones(m, bool)
                for k in range(w):
                    ok &= high[k:k + m] == want[k]
                ok[:max(min_end - s - w + 1, 0)] = False  # ended before min_end: counted with the previous part
                count += int(ok.sum())
                if len(found) < limit:
                    found += (np.flatnonzero(ok)[:limit - len(found)] + s).tolist()
            return count, found
        for m in self.regex.finditer(data):
            text = m.group(1)
            if not text or m.start() + len(text) <= min_end or (self.check and not self.check(text.decode())):
                continue
            if count < limit:
                found.append(m.start())
            count += 1
        return count, found

    def match_at(self, window: str) -> str:
        """The text this rule matches at the start of window."""
        m = self.regex.match(window.encode())
        return m.group(1).decode() if m else ""


def edge_of(needle) -> int:
    """How many digits a match can reach into the next part."""
    return (needle.width if isinstance(needle, Rule) else len(needle)) - 1


def find_all(data: bytes, needle, limit: int = 1, min_end: int = 0):
    """Return (number of matches, including overlapping ones, and the first `limit` indexes)."""
    if isinstance(needle, Rule):
        return needle.find(data, limit, min_end)
    if not any(needle[:k] == needle[-k:] for k in range(1, len(needle))):
        # matches can't overlap: count() in C, then find only the first `limit`
        count, found, pos = data.count(needle), [], -1
        while len(found) < min(limit, count):
            pos = data.find(needle, pos + 1)
            found.append(pos)
        return count, found
    count, found = 0, []
    pos = data.find(needle)
    while pos != -1:
        if count < limit:
            found.append(pos)
        count += 1
        pos = data.find(needle, pos + 1)
    return count, found


def pieces(raw, plain, skip: int, digits: int):
    """Yield (index of its first digit, digits) of one part in pieces: from the plain file `plain`, else decoded from `raw`."""
    if plain:
        with counted_open(plain, "rb") as f:
            f.seek(skip)
            first = skip
            while first < digits and (piece := f.read(min(CHUNK * 19, digits - first))):
                yield first, piece
                first += len(piece)
        return
    for w in range(skip // 19 // CHUNK * CHUNK, len(raw) // 8, CHUNK):
        if w * 19 < digits:
            yield w * 19, decompress(raw[w * 8:(w + CHUNK) * 8], min(CHUNK * 19, digits - w * 19))


def scan_part(job):
    """Worker: get one part (saved file, else download it and maybe save it), search it in pieces, let it go."""
    use_disk, folder, i, digits, skip, needle, limit, save, budget, min_free = job
    saved = part_file(i, folder) if use_disk else None
    raw, out, tmp, final = None, None, None, None
    if saved is None:
        raw = fetch_words(i)
        ext = None
        if save:
            os.makedirs(folder, exist_ok=True)
            ext = pick_format(i, folder, budget, min_free)
        if ext == "txt" and (skip or digits != part_info(i)[3]):
            ext = "bin"  # plain digits are written while searching, which needs the whole part
        if ext:
            final = part_path(i, folder, ext)
            tmp = f"{final}.{os.getpid()}.tmp"  # a part exists only if it is complete
            if ext == "bin":
                with counted_open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, final)
                tmp = None
            else:
                out = counted_open(tmp, "wb")
    elif not saved[1]:
        with counted_open(saved[0], "rb") as f:
            raw = f.read()
    # in pieces of CHUNK words: ~50 MB of RAM per worker instead of ~700 MB, and the pieces stay in the CPU cache longer
    edge, count, found, head, tail, done = edge_of(needle), 0, [], b"", b"", 0
    try:
        for first, piece in pieces(raw, saved and saved[1] and saved[0], skip, digits):
            if out:
                out.write(piece)
            piece = piece[max(skip - first, 0):]
            if len(head) < edge:
                head += piece[:edge - len(head)]
            n, at = find_all(tail + piece, needle, limit, len(tail))  # tail: matches crossing from the previous piece
            found += [done - len(tail) + p for p in at][:limit - len(found)]
            count, done = count + n, done + len(piece)
            tail = (tail + piece)[-edge:] if edge else b""
        if out:
            out.close()
            os.replace(tmp, final)
    finally:
        if out and not out.closed:
            out.close()
            os.remove(tmp)
    return count, found, head, tail, done


def init_worker(counter):
    global DOWNLOADED
    DOWNLOADED = counter


def impact() -> int:
    """The page's slider, 1-100 %: how much of the PC this run may use. web.py keeps it in a file, so it can change mid-run."""
    try:
        with open(os.environ["PI_IMPACT"]) as f:
            return int(f.read())
    except (KeyError, OSError, ValueError):
        return 100


def follow_impact():
    """Every second, give this process and its search and compute processes the priority the slider asks for."""
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    while True:
        share = impact()
        priority = 0x40 if share <= 33 else 0x4000 if share < 100 else 0x20  # idle, below normal, normal
        for pid in [os.getpid(), *(child.pid for child in multiprocessing.active_children())]:
            if handle := kernel.OpenProcess(0x200, False, pid):  # 0x200: may set information
                kernel.SetPriorityClass(handle, priority)
                kernel.CloseHandle(handle)
        time.sleep(1)


def in_order(pool, jobs, split: int = 0):
    """Like pool.map, but only a few jobs are queued at a time (map queues all of them first: 422,000 parts stall it).
    jobs[:split] are on disk, the rest are downloaded: both run at once, results still come in the order of jobs."""
    queued, nxt, disk, net = {}, 0, 0, split
    retries = 0
    def full_low():  # the slider below 100%: only that share of the workers get jobs
        return impact() < 100 and sum(not f.done() for f in queued.values()) >= max(round(SEARCHERS * impact() / 100), 1)

    while nxt < len(jobs):
        if nxt < split and disk == nxt:  # the next result in line is always on its way
            queued[disk] = pool.submit(scan_part, jobs[disk])
            disk += 1
        elif nxt >= split and net == nxt:
            queued[net] = pool.submit(scan_part, jobs[net])
            net += 1
        while net < len(jobs):
            if nxt < split:  # the disk is still being read: downloads get half of the workers
                full = sum(not f.done() for k, f in queued.items() if k >= split) >= max(SEARCHERS // 2, 1)
            else:
                full = len(queued) >= SEARCHERS * 3
            if full or full_low():
                break
            queued[net] = pool.submit(scan_part, jobs[net])
            net += 1
        while disk < split and disk - nxt < SEARCHERS * 2 and not full_low():
            queued[disk] = pool.submit(scan_part, jobs[disk])
            disk += 1
        if not queued[nxt].done():
            wait([queued[nxt]], timeout=2)
            if not queued[nxt].done():
                yield None  # still waiting for the next part: the caller shows that it is alive
                continue
        if isinstance(queued[nxt].exception(), MemoryError) and retries < 3:
            retries += 1
            print(f"⚠️  Out of memory, searching that part again on its own ({retries}). Fewer --workers use less.", flush=True)
            wait(queued.values())  # the others end and free their memory
            queued[nxt] = pool.submit(scan_part, jobs[nxt])
            wait([queued[nxt]])
            continue
        yield queued.pop(nxt).result()
        nxt, retries = nxt + 1, 0


def search(query, limit: int = 1):
    """Search all parts. Returns (count, positions of the first `limit` matches).

    Position N is the Nth digit after the decimal point. PREFIX (computed digits saved earlier)
    is searched first in RAM and the parts only from where it ends.
    """
    global PREFIX, COMPUTE, DOWNLOADED
    needle = query if isinstance(query, Rule) else query.encode()
    edge, start, shown = edge_of(needle), time.time(), 0
    prefix = PREFIX
    computer = job = None
    if COMPUTE > len(prefix):  # computed in its own process while the parts are read and downloaded
        print(f"🧮 Computing {COMPUTE:,} digits meanwhile...", flush=True)
        computer = multiprocessing.Pool(1)
        job = computer.apply_async(compute_cached, (COMPUTE, PARTS_DIR))
    if UNTIL and not prefix and not RESUME and parts_total() and not part_file(0):
        # nothing saved: a short word is usually in the first digits, so look at a small piece of part 0 before the big downloads
        try:
            prefix = decompress(fetch_words(0, 0, PEEK_WORDS), PEEK_WORDS * 19)
        except requests.RequestException:
            pass  # no network: the computed digits can still answer
    count, found = find_all(prefix, needle, limit)
    found = [p + 1 for p in found]
    PARTIAL.update(count=count, found=list(found), digits=len(prefix))
    offset, tail = len(prefix), prefix[max(len(prefix) - edge, 0):]
    if RESUME and RESUME[0] > offset:  # go on from where a stopped run got to
        offset, count, found = RESUME[0], RESUME[1], RESUME[2][:limit]
        tail = digits_at(offset - edge + 1, edge).encode() if 0 < edge <= offset else b""
        PARTIAL.update(count=count, found=list(found), digits=offset)
    jobs, part_start = [], 0
    for i in range(parts_total()):
        size = part_info(i)[3]
        end = min(part_start + size, FIRST)
        if end > offset:
            jobs.append((USE_DISK, PARTS_DIR, i, end - part_start, max(offset - part_start, 0), needle, limit, SAVE, float("inf"), MIN_FREE))
        part_start += size
        if part_start >= FIRST:
            break
    if UNTIL and count >= UNTIL:
        jobs = []  # the saved digits already hold as many as asked for
    print(f"🔍 0/{len(jobs)} parts | {offset:,} digits | Found: {count:,} | 0.0 min", flush=True)  # the bar shows at once, the first part takes a while
    DOWNLOADED = multiprocessing.Array("q", 2)
    pool = ProcessPoolExecutor(SEARCHERS, initializer=init_worker, initargs=(DOWNLOADED,))
    status = lambda i: print(f"🔍 {i}/{len(jobs)} parts | {offset:,} digits | Found: {count:,} | {(time.time() - start) / 60:.1f} min"
                             f" | {DOWNLOADED[0] // 10**6:,} MB downloaded | {DOWNLOADED[1] // 10**6:,} MB read"
                             f" | {min(i, split)}/{split} disk | at {' '.join(map(str, found[:100]))}", flush=True)  # shortcut: a resumed run keeps 100 positions
    i, saved, further = 0, parts_on_disk() if USE_DISK else 0, None
    split = sum(j[2] < saved for j in jobs)

    def computed_further():  # the computed digits, once they reach past what was searched
        if job and job.ready():
            digits = job.get()[1:]
            if FIRST < len(digits):
                digits = digits[:FIRST]
            if len(digits) > offset:
                return digits

    try:
        for result in in_order(pool, jobs, split):
            if further := computed_further():
                break
            if result is None:
                status(i)
                continue
            i += 1
            n, inside, head, end, length = result
            # matches that cross from the previous parts into this one come first
            cross, crossing = find_all(tail + head, needle, limit, len(tail))
            found += [offset - len(tail) + p + 1 for p in crossing] + [offset + p + 1 for p in inside]
            del found[limit:]
            count += cross + n
            offset += length
            PARTIAL.update(count=count, found=list(found), digits=offset)
            if SAVE and BUDGET != float("inf"):
                rebalance(PARTS_DIR, BUDGET)  # workers save in whatever order they finish; the budget is kept here, in order
            joined = tail + end
            tail = joined[max(len(joined) - edge, 0):]
            enough = UNTIL and count >= UNTIL
            if time.time() - shown >= 2 or i == len(jobs) or enough:
                shown = time.time()
                status(i)
            if enough:  # --until: that is as many as asked for, leave the rest of the parts alone
                for child in multiprocessing.active_children():
                    child.kill()
                break
    except requests.RequestException as e:
        print(f"⚠️  The network failed: {e}", flush=True)
        if job and not (UNTIL and count >= UNTIL):
            job.wait()
            further = computed_further()
    finally:
        if computer:
            computer.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        if SAVE:
            time.sleep(0.2)  # killed workers leave half-written files behind
            for name in os.listdir(PARTS_DIR):
                if name.endswith(".tmp"):
                    try:
                        os.remove(os.path.join(PARTS_DIR, name))
                    except OSError:
                        pass
    if further:  # start over: these digits from RAM, the parts only after them
        print(f"🧮 Computing got further: {len(further):,} digits", flush=True)
        for child in multiprocessing.active_children():
            child.kill()
        PREFIX, COMPUTE = further, 0
        return search(query, limit)
    return count, found


def digits_at(position: int, length: int) -> str:
    """Read `length` digits starting at `position` (1 = first after the point)."""
    out, offset = b"", 0
    for i in range(parts_total()):
        size = part_info(i)[3]
        skip = position - 1 + len(out) - offset
        if skip < size:
            word, inner = divmod(skip, 19)
            wanted = min(length - len(out), size - skip)
            count = -(-(inner + wanted) // 19)
            saved = part_file(i)
            if saved and saved[1]:
                with counted_open(saved[0], "rb") as f:
                    f.seek(skip)
                    out += f.read(wanted)
            else:
                if saved:
                    with counted_open(saved[0], "rb") as f:
                        f.seek(word * 8)
                        raw = f.read(count * 8)
                else:
                    raw = fetch_words(i, word, count)
                out += decompress(raw, count * 19)[inner:inner + wanted]
        offset += size
        if len(out) >= length:
            break
    return out.decode()


def to_letters(digits: str, alphabet: str) -> str:
    """The reverse of to_digits for letters: every pair of digits is a letter, or · if it is none."""
    pairs = (int(digits[i:i + 2]) for i in range(0, len(digits) - 1, 2))
    return "".join(alphabet[n - 1] if 1 <= n <= len(alphabet) else "·" for n in pairs)


def to_digits(query: str):
    """Digits stay as they are; letters become two digits each (A=01, א=01). None if it is neither."""
    if query.isascii() and query.isdigit():
        return query
    out = ""
    for c in query.upper().translate(FINALS):
        if "A" <= c <= "Z":
            out += f"{ord(c) - ord('A') + 1:02}"
        elif c in HEBREW:
            out += f"{HEBREW.index(c) + 1:02}"
        elif c.isascii() and c.isdigit():  # letters and digits mixed, e.g. a whole file without spaces
            out += c
        else:
            return None
    return out or None


def compute(n: int) -> bytes:
    """Compute pi: b"3" followed by n digits after the decimal point.
    Chudnovsky with binary splitting; prints "🧮 12.3%" from the work actually done
    (cost model: merging s terms ~ s*log2(s), so the percentage is an estimate of time)."""
    terms = n // 14 + 2
    cost = lambda s: max(s * math.log2(s), 1)
    totals = {}

    def total(s):  # cost of the whole subtree; only ~2 distinct sizes per level, so this is cheap
        if s not in totals:
            totals[s] = 1 if s == 1 else cost(s) + total(s // 2) + total(s - s // 2)
        return totals[s]

    final = 3 * cost(terms)  # sqrt, multiply and divide at full size
    grand, done, shown = total(terms) + final, 0, time.time()

    def tick(work):
        nonlocal done, shown
        done += work
        if time.time() - shown >= 1:
            shown = time.time()
            print(f"🧮 {min(done / grand, 0.999):.1%}", flush=True)

    def split(a, b):  # (P, Q, T) of terms a..b-1
        if b - a == 1:
            p = q = gmpy2.mpz(1) if a == 0 else None
            if a:
                p = gmpy2.mpz((6 * a - 5) * (2 * a - 1) * (6 * a - 1))
                q = gmpy2.mpz(a) ** 3 * 10939058860032000
            t = p * (13591409 + 545140134 * a)
            tick(1)
            return p, q, -t if a & 1 else t
        m = (a + b) // 2
        p1, q1, t1 = split(a, m)
        p2, q2, t2 = split(m, b)
        tick(cost(b - a))
        return p1 * p2, q1 * q2, t1 * q2 + p1 * t2

    _, q, t = split(0, terms)
    scale = gmpy2.mpz(10) ** (n + 20)  # 20 guard digits, so rounding never reaches digit n
    root = gmpy2.isqrt(10005 * scale * scale)
    return str(q * 426880 * root // t)[:n + 1].encode()


def compute_cached(n: int, folder: str) -> bytes:
    """compute(), always saved in the parts folder: a request for the same or fewer digits is just read back."""
    path = os.path.join(folder, "computed_pi.txt")
    if os.path.exists(path):
        with counted_open(path, "rb") as f:
            cached = f.read(n + 1)
        if len(cached) == n + 1:
            print("💾 Using saved digits, nothing to compute", flush=True)
            return cached
    digits = compute(n)
    os.makedirs(folder, exist_ok=True)
    with counted_open(path + ".tmp", "wb") as f:  # temp name, so a stopped run never leaves a half file
        f.write(digits)
    os.replace(path + ".tmp", path)
    return digits


def disk_digits() -> int:
    return sum(part_info(i)[3] for i in range(parts_on_disk()))


def cached_digits() -> int:
    path = os.path.join(PARTS_DIR, "computed_pi.txt")
    return max(os.path.getsize(path) - 1, 0) if os.path.exists(path) else 0


def parts_for_digits(n: int) -> int:
    count, total = 0, 0
    while total < n:
        total, count = total + part_info(count)[3], count + 1
    return count


def measure_compute():
    """Returns (seconds to compute N0 digits, N0)."""
    n0 = 300_000
    start = time.time()
    compute(n0)
    return time.time() - start, n0


def compute_seconds(n: int, cpu: float, n0: int) -> float:
    return cpu * (n / n0) ** 1.4  # measured: 300k digits 0.08 s, 3M 1.4 s, 6M 4.4 s here; this stays above those


def arm_deadline(seconds: float):
    """From now on the run ends at START + seconds, whatever it is doing (see time_up)."""
    global DEADLINE
    DEADLINE = START + seconds - OVERHEAD
    timer = threading.Timer(max(DEADLINE - time.time(), 0), time_up)
    timer.daemon = True
    timer.start()


def time_up():
    """Print what was found so far and stop everything, the search processes too."""
    spent = time.time() - START + OVERHEAD
    searched = PARTIAL.get("digits", 0)
    if "label" in PARTIAL:
        found = PARTIAL.get("found", [])
        where = f" First at position {found[0]:,} after the decimal point." if found else ""
        print(f"✅ Found {PARTIAL.get('count', 0):,} occurrence(s) of {PARTIAL['label']}.{where}", flush=True)
        for position in found:
            print(f"   📍 {position:,}", flush=True)
    print(f"⏱ {spent:.1f} {searched}", flush=True)
    for child in multiprocessing.active_children():
        child.kill()
    os._exit(0)


def cached_measure(name, measure, max_age=3600):
    """measure(), saved in the parts folder for an hour: auto mode then spends its time searching, not measuring."""
    path = os.path.join(PARTS_DIR, "speed.json")
    try:
        with open(path) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = {}
    if name in saved and time.time() - saved[name][0] < max_age:
        return saved[name][1]
    value = measure()
    if value is not None:  # a failed network test is tried again next time
        saved[name] = [time.time(), value]
        os.makedirs(PARTS_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(saved, f)
    return value


def auto(digits, seconds, allow, until=0, length=0):
    """Search with every source in `allow` (ready, compute) at once: the disk, the net and computing.
    `digits`: search that many digits. `seconds`: as many as are reached in that many seconds in total;
    the run is stopped at the end of them, whatever it is doing. `until`: until that many matches.
    None of them: what is already there (saved computed digits, parts on disk) with no further work.
    Returns the computed digits if they are all there is to search (else None, with the globals set)."""
    global FIRST, STREAM_PARTS, PREFIX, USE_DISK, COMPUTE
    USE_DISK = "ready" in allow
    cached = cached_digits() if USE_DISK else 0
    disk = disk_digits() if USE_DISK else 0
    have = max(cached, disk)  # digits that need no work at all
    path = os.path.join(PARTS_DIR, "computed_pi.txt")
    target = digits or 0  # how far computing should aim
    if seconds is not None:
        arm_deadline(seconds)
        if "compute" in allow:
            cpu, n0 = cached_measure("compute", measure_compute)
            left = max(DEADLINE - time.time(), 0)
            lo, hi = n0, MAX_COMPUTE
            while hi - lo > 1000:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if compute_seconds(mid, cpu, n0) <= left * 0.85 else (lo, mid)
            target = lo if compute_seconds(lo, cpu, n0) <= left * 0.85 else 0
    elif until:
        # matches of a k-digit query come about every 10^k digits; 3x that holds `until` of them 95% of the time
        target = min(3 * until * 10**length, MAX_COMPUTE) if length else MAX_COMPUTE
    elif digits is None:
        digits = have
        if not digits:
            sys.exit("❌ Nothing saved to search. Give a number of digits or seconds, or allow download, stream or compute.")

    if digits is not None and cached >= digits:
        print(f"🤖 Using the saved computed digits, searching {digits:,}", flush=True)
        with counted_open(path, "rb") as f:
            return f.read(digits + 1)
    if not USE_DISK:  # computing is the only source
        if not target:
            sys.exit("❌ Nothing can be computed in this time. Allow ready or give more seconds.")
        return prepare(["compute", str(target)])
    FIRST = digits or float("inf")
    STREAM_PARTS = parts_for_digits(digits or 10**14)
    COMPUTE = min(target, MAX_COMPUTE) if "compute" in allow else 0  # also when the disk reaches that far: all sources run at once
    print("🤖 Using the disk, the network and computing at once" if COMPUTE else "🤖 Using the saved digits, then the network", flush=True)
    if cached > disk:  # the saved digits are searched in RAM, the parts only after them
        with counted_open(path, "rb") as f:
            PREFIX = f.read(cached + 1)[1:]
    return None


def prepare(args):
    """Compute and/or download as asked. Returns the computed digits if they are what to search."""
    n = None
    if "compute" in args:
        i = args.index("compute")
        n = int(args[i + 1])
        if n > MAX_COMPUTE:  # digits and their intermediate numbers all live in RAM
            sys.exit(f"❌ Computing is limited to {MAX_COMPUTE:,} digits (this PC's RAM). For more, use download or stream.")
        args = args[:i] + args[i + 2:]
    if len(args) > 1:
        sys.exit("Usage: python main.py [GB] [compute DIGITS] | real  (--help for options)")
    gigabytes = float(args[0]) if args else None
    if n is None:
        if gigabytes is not None or not part_file(0):
            download(0.1 if gigabytes is None else gigabytes)
        return None

    print(f"🧮 Computing {n:,} digits...", flush=True)
    start = time.time()
    with ProcessPoolExecutor(1) as pool:  # its own process, so the download keeps running
        job = pool.submit(compute_cached, n, PARTS_DIR)
        if gigabytes is not None:
            download(gigabytes)
        computed = job.result()
    print(f"✅ Computed. {(time.time() - start) / 60:.1f} min", flush=True)
    if gigabytes is None:
        return computed

    head = digits_at(1, min(part_info(0)[3], 10_000_000)).encode()
    common = min(len(head), len(computed) - 1)
    if head[:common] != computed[1:common + 1]:  # parts start after the "3"
        sys.exit("❌ Computed and downloaded digits differ")
    print(f"✅ Computed and downloaded digits agree ({common:,} compared)")
    downloaded = disk_digits()
    if len(computed) - 1 >= downloaded:
        print("🔎 Searching the computed digits (they reach further)")
        return computed
    print("🔎 Searching the downloaded digits (they reach further)")
    return None


def run_query(query, computed, real: bool, show: int, context: int):
    rule = query if isinstance(query, Rule) else None
    alphabet = None
    if rule:
        label, needle, show = f"rule '{rule.name}'", rule, show or 5
    else:
        text, query = query, to_digits(query)
        if query is None:
            print("❌ Digits, or letters of one word (English or Hebrew). Try again.\n")
            return
        if query != text:
            print(f"🔤 {text} → {query}")
        if real:
            print("∞\n")
            return
        label, needle = query, query.encode()
        # a word: show pi around it as letters too (pairs of digits), not as digits
        alphabet = None if query == text or any(c.isdigit() for c in text) else             HEBREW if any(c in HEBREW + "ךםןףץ" for c in text) else string.ascii_uppercase
    limit = max(show, UNTIL, 1)
    PARTIAL.clear()
    PARTIAL["label"] = label
    if computed:
        decimals = computed[1:]
        count, found = find_all(decimals, needle, limit)
        found = [p + 1 for p in found]
    else:
        count, found = search(needle if rule else query, limit)
    where = f" First at position {found[0]:,} after the decimal point." if found else ""
    print(f"✅ Found {count:,} occurrence(s) of {label}.{where}")
    print(f"📏 {len(decimals) if computed else PARTIAL.get('digits', 0)}", flush=True)  # how many digits were searched: the page shows only those

    def read(start, length):  # digits from RAM when possible
        if computed:
            return decimals[start - 1:start - 1 + length].decode()
        if start - 1 + length <= len(PREFIX):
            return PREFIX[start - 1:start - 1 + length].decode()
        return digits_at(start, length)

    for position in found[:show]:
        if GRID:  # a picture: pi in rows of GRID digits, lined up with the hit's first row
            above = min(GRID_CONTEXT, (position - 1) // GRID)
            rows = (rule.width if rule else len(query)) // GRID + above + GRID_CONTEXT
            print(f"🖼 {position} {GRID} {above} {read(position - above * GRID, rows * GRID)}")
            continue
        line = f"   📍 {position:,}"
        hit = rule.match_at(read(position, rule.width)) if rule else query
        if alphabet:
            pairs = min(-(-context // 2), (position - 1) // 2)  # keep the pairs lined up with the word
            around = read(position - 2 * pairs, 4 * pairs + len(hit))
            left, right = 2 * pairs, 2 * pairs + len(hit)
            letters = lambda part: to_letters(part, alphabet)
            line += f": …{letters(around[:left])}[{letters(around[left:right])}]{letters(around[right:])}…"
        elif context or rule:
            start = max(position - context, 1)
            length = position - start + len(hit) + context
            around = read(start, length)
            left, right = position - start, position - start + len(hit)
            line += f": …{around[:left]}[{around[left:right]}]{around[right:]}…"
        print(line)
    print(flush=True)


def main():
    global GRID, GRID_CONTEXT, FIRST, PARTS_DIR, SEARCHERS, DOWNLOADS, MIN_FREE, STREAM_PARTS, UNTIL, SAVE, BUDGET
    parser = argparse.ArgumentParser(description="Search the digits of pi.")
    parser.add_argument("words", nargs="*", metavar="WORDS", help="GB to download, and/or: compute DIGITS; or: stream GB; or: real")
    parser.add_argument("--search", nargs="+", metavar="QUERY", help="search these and exit, without asking")
    parser.add_argument("--rule", nargs="+", metavar="FILE", help="search with your own rules, each a Python file (see rules/date.py)")
    parser.add_argument("--bw", metavar="BITS", help="black and white picture of 0s and 1s, row by row: 0 matches digits 0-4, 1 matches 5-9 (use with --grid)")
    parser.add_argument("--show", type=int, default=0, metavar="N", help="list the first N positions")
    parser.add_argument("--context", type=int, default=0, metavar="N", help="show N digits on each side (implies --show 1)")
    parser.add_argument("--digits", type=int, metavar="N", help="auto mode: search this many digits")
    parser.add_argument("--until", type=int, metavar="N", help="auto mode: search until N matches are found")
    parser.add_argument("--seconds", type=float, metavar="S", help="auto mode: as many digits as fit in S seconds")
    parser.add_argument("--grid", type=int, default=0, metavar="N", help="print hits as picture rows of N digits (for the web page)")
    parser.add_argument("--grid-context", type=int, default=3, metavar="ROWS", help="picture rows around a hit (default %(default)s)")
    parser.add_argument("--allow", default="ready,compute", help="auto mode: sources it may use, from ready,compute (ready = saved digits, then the rest fetched)")
    parser.add_argument("--first", type=int, metavar="N", help="search only the first N digits of the downloaded parts")
    parser.add_argument("--dir", default=PARTS_DIR, help="folder of the downloaded parts, e.g. on another drive")
    parser.add_argument("--workers", type=int, default=SEARCHERS, help="search processes, about 150 MB RAM each (default %(default)s)")
    parser.add_argument("--downloads", type=int, default=DOWNLOADS, help="parallel downloads (default %(default)s)")
    parser.add_argument("--save", action="store_true", help="keep what is fetched or computed while searching, and reuse it next time")
    parser.add_argument("--budget", type=float, metavar="GB", help="with --save: keep at most this many GB; when over it the most advanced parts are compressed, then dropped (default: use the drive until --keep-free is left)")
    parser.add_argument("--keep-free", type=float, default=MIN_FREE / 1024**3, metavar="GB", help="stop downloading below this free space (default %(default)s)")
    parser.add_argument("--resume", metavar="DIGITS:COUNT:POSITIONS", help="go on after a stopped search of one query (the web page's continue button)")
    args = parser.parse_intermixed_args()
    if os.name == "nt" and os.environ.get("PI_IMPACT"):  # shortcut: priority is changed on Windows only
        threading.Thread(target=follow_impact, daemon=True).start()
    if min(args.workers, args.downloads) < 1 or min(args.show, args.context, args.keep_free, args.budget or 0) < 0:
        parser.error("--workers and --downloads start at 1, the other numbers at 0")
    PARTS_DIR, SEARCHERS, DOWNLOADS = os.path.abspath(args.dir), args.workers, args.downloads
    MIN_FREE = args.keep_free * 1024**3
    SAVE = args.save
    BUDGET = args.budget * 1024**3 if args.budget is not None else float("inf")
    GRID, GRID_CONTEXT = max(args.grid, 0), max(args.grid_context, 0)
    if args.first is not None:
        if args.first < 1:
            parser.error("--first starts at 1")
        FIRST = args.first
    show = args.show or int(args.context > 0)
    if args.resume:
        global RESUME
        digits, count, positions = args.resume.split(":")
        RESUME = int(digits), int(count), [int(p) for p in positions.split(",") if p]
    if args.bw is not None and not re.fullmatch("[01]+", args.bw):
        parser.error("--bw is only 0s and 1s")
    try:
        rules = [Rule(path) for path in args.rule or []]
        if args.bw:
            rules.append(Rule(bits=args.bw, name="black and white picture"))
    except (OSError, AttributeError, SyntaxError, re.error, ValueError) as e:
        parser.error(f"bad rule file: {e!r}")

    real = args.words == ["real"]  # the whole of pi: nothing to download or scan
    computed = None
    if args.words[:1] == ["stream"]:
        if len(args.words) != 2 or not float(args.words[1]) > 0:
            parser.error("usage: stream GB")
        # shortcut: every search downloads again; search all queries in one pass if that hurts
        STREAM_PARTS = parts_for(float(args.words[1]))
        print(f"🌊 Stream mode: {STREAM_PARTS} parts per search, nothing is saved", flush=True)
    elif args.words == ["auto"]:
        if sum(v is not None for v in (args.digits, args.seconds, args.until)) > 1 or min(args.digits or 1, args.seconds or 1, args.until or 1) < 1:
            parser.error("auto takes one of --digits N, --seconds S or --until N (at least 1)")
        UNTIL = args.until or 0
        allow = set(args.allow.split(","))
        if not allow or allow - {"ready", "compute"}:
            parser.error("--allow takes ready, compute")
        queries = [to_digits(q) or "" for q in args.search or []]
        # rules have no fixed length: 0 means "unknown", search as far as there is
        length = 0 if rules or not queries else max(map(len, queries))
        computed = auto(args.digits, args.seconds, allow, UNTIL, length)
    elif not real:
        computed = prepare(args.words)
    if args.search or rules:
        if real and rules:
            parser.error("rules cannot be combined with real")
        for query in [*(args.search or []), *rules]:
            run_query(query, computed, real, show, args.context)
        return

    while True:
        query = input("🔢 Enter digits or a word to search for (or 'q' to quit): ").strip()
        if query.lower() == "q":
            print("👋 Goodbye!")
            break
        run_query(query, computed, real, show, args.context)


if __name__ == "__main__":
    main()
