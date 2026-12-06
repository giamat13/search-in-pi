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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import gmpy2
import numpy as np
import requests

URL = "https://storage.googleapis.com/pi100t/Pi%20-%20Dec%20-%20Chudnovsky/Pi%20-%20Dec%20-%20Chudnovsky%20-%20{}.ycd"
MAX_COMPUTE = 1_000_000_000
USE_DISK = True  # auto: may the parts already on disk be used?
SAVE = False  # auto: save parts fetched while searching
DEADLINE = None  # auto --seconds: the time the whole run must end
OVERHEAD = 0.4  # seconds for starting up and stopping, inside the budget
PARTIAL = {}  # the search in progress: label, count, found, digits (printed if time runs out)
PREFIX = b""  # digits after the point already in RAM; the parts are searched after them
GRID = 0  # --grid: digits per picture row; hits are then printed as 🖼 lines for the page to draw
GRID_CONTEXT = 3  # --grid-context: picture rows to show above and below a hit
FIRST = float("inf")  # --first: search only this many digits
UNTIL = 0  # --until: stop searching once this many matches were found (0 = search it all)
PARTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts")
FILE_DIGITS = 100_000_000_000  # digits in each source file
DATA_START = 200               # header bytes before the first word
PART_WORDS = 12_500_000        # 100 MB per part; don't change while parts/ has files
MIN_FREE = 10 * 1024**3        # never fill the drive below this
STREAM_PARTS = 0               # stream mode: how many parts to search; 0 = those on disk
HEBREW = "אבגדהוזחטיכלמנסעפצקרשת"
FINALS = str.maketrans("ךםןףץ", "כמנפצ")
MAX_RETRIES = 10
DOWNLOADS = 6
SEARCHERS = max((os.cpu_count() or 2) - 2, 1)  # each needs about 150 MB of RAM; two cores left for the rest
CHUNK = 1 << 20  # words decompressed and searched at a time by scan_part


def part_path(i: int) -> str:
    return os.path.join(PARTS_DIR, f"part_{i:06d}.bin")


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
            r = requests.get(URL.format(file), headers=headers, timeout=60)
            r.raise_for_status()
            if r.status_code != 206 or len(r.content) != count * 8:
                raise requests.ConnectionError("Bad or truncated response")
            return r.content
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"⚠️  Part {i}: {e}. Retrying ({attempt})...", flush=True)
            time.sleep(attempt * 5)


def fetch_part(i: int):
    if os.path.exists(part_path(i)):
        return
    if shutil.disk_usage(PARTS_DIR).free < MIN_FREE:
        raise RuntimeError("Drive almost full, stopping.")
    raw = fetch_words(i)
    tmp = f"{part_path(i)}.{os.getpid()}.tmp"  # two downloads must not share a file
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, part_path(i))  # a part exists only if it is complete


def parts_for(gigabytes: float) -> int:
    count, size = 0, 0
    while size < gigabytes * 1e9:
        size += part_info(count)[2] * 8
        count += 1
    return count


def parts_on_disk() -> int:
    """How many parts in a row from part 0 are saved (one folder listing, not a check per file)."""
    try:
        names = set(os.listdir(PARTS_DIR))
    except OSError:
        return 0
    count = 0
    while os.path.basename(part_path(count)) in names:
        count += 1
    return count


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


def scan_part(job):
    """Worker: get one part (disk, else download to RAM and maybe save it), decompress, search, and let it go."""
    path, i, digits, skip, needle, limit, save_path, min_free = job
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            raw = f.read()
    else:
        raw = fetch_words(i)
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if shutil.disk_usage(os.path.dirname(save_path)).free - len(raw) > min_free:
                tmp = f"{save_path}.{os.getpid()}.tmp"
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, save_path)  # a part exists only if it is complete
    # in pieces of CHUNK words: ~50 MB of RAM per worker instead of ~700 MB, and the pieces stay in the CPU cache longer
    edge, count, found, head, tail, done = edge_of(needle), 0, [], b"", b"", 0
    for w in range(0, len(raw) // 8, CHUNK):
        first = w * 19
        if first + CHUNK * 19 <= skip:
            continue
        piece = decompress(raw[w * 8:(w + CHUNK) * 8], min(CHUNK * 19, digits - first))[max(skip - first, 0):]
        if len(head) < edge:
            head += piece[:edge - len(head)]
        n, at = find_all(tail + piece, needle, limit, len(tail))  # tail: matches crossing from the previous piece
        found += [done - len(tail) + p for p in at][:limit - len(found)]
        count, done = count + n, done + len(piece)
        tail = (tail + piece)[-edge:] if edge else b""
    return count, found, head, tail, done


def in_order(pool, jobs):
    """Like pool.map, but only a few jobs are queued at a time (map queues all of them first: 422,000 parts stall it)."""
    jobs, queued = iter(jobs), []
    for job in itertools.islice(jobs, SEARCHERS * 3):
        queued.append(pool.submit(scan_part, job))
    while queued:
        result = queued.pop(0).result()
        for job in itertools.islice(jobs, 1):
            queued.append(pool.submit(scan_part, job))
        yield result


def search(query, limit: int = 1):
    """Search all parts. Returns (count, positions of the first `limit` matches).

    Position N is the Nth digit after the decimal point. PREFIX (computed digits saved earlier)
    is searched first in RAM and the parts only from where it ends.
    """
    needle = query if isinstance(query, Rule) else query.encode()
    edge, start, shown = edge_of(needle), time.time(), 0
    count, found = find_all(PREFIX, needle, limit)
    found = [p + 1 for p in found]
    PARTIAL.update(count=count, found=list(found), digits=len(PREFIX))
    offset, tail = len(PREFIX), PREFIX[max(len(PREFIX) - edge, 0):]
    jobs, part_start = [], 0
    for i in range(parts_total()):
        size = part_info(i)[3]
        end = min(part_start + size, FIRST)
        if end > offset:
            jobs.append((part_path(i) if USE_DISK else "", i, end - part_start, max(offset - part_start, 0), needle, limit,
                         part_path(i) if SAVE else "", MIN_FREE))
        part_start += size
        if part_start >= FIRST:
            break
    if UNTIL and count >= UNTIL:
        jobs = []  # the saved digits already hold as many as asked for
    print(f"🔍 0/{len(jobs)} parts | {offset:,} digits | Found: {count:,} | 0.0 min", flush=True)  # the bar shows at once, the first part takes a while
    pool = ProcessPoolExecutor(SEARCHERS)
    try:
        for i, (n, inside, head, end, length) in enumerate(in_order(pool, jobs), 1):
            # matches that cross from the previous parts into this one come first
            cross, crossing = find_all(tail + head, needle, limit, len(tail))
            found += [offset - len(tail) + p + 1 for p in crossing] + [offset + p + 1 for p in inside]
            del found[limit:]
            count += cross + n
            offset += length
            PARTIAL.update(count=count, found=list(found), digits=offset)
            joined = tail + end
            tail = joined[max(len(joined) - edge, 0):]
            enough = UNTIL and count >= UNTIL
            if time.time() - shown >= 2 or i == len(jobs) or enough:
                shown = time.time()
                print(f"🔍 {i}/{len(jobs)} parts | {offset:,} digits | Found: {count:,} | {(shown - start) / 60:.1f} min", flush=True)
            if enough:  # --until: that is as many as asked for, leave the rest of the parts alone
                for child in multiprocessing.active_children():
                    child.kill()
                break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return count, found


def digits_at(position: int, length: int) -> str:
    """Read `length` digits starting at `position` (1 = first after the point)."""
    out, offset = b"", 0
    for i in itertools.count():  # stops once `length` digits are read
        size = part_info(i)[3]
        skip = position - 1 + len(out) - offset
        if skip < size:
            word, inner = divmod(skip, 19)
            wanted = min(length - len(out), size - skip)
            count = -(-(inner + wanted) // 19)
            if os.path.exists(part_path(i)):
                with open(part_path(i), "rb") as f:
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
    """compute(), but saved in the parts folder: a request for the same or fewer digits is just read back."""
    path = os.path.join(folder, "computed_pi.txt")
    if os.path.exists(path):
        with open(path, "rb") as f:
            cached = f.read(n + 1)
        if len(cached) == n + 1:
            print("💾 Using saved digits, nothing to compute", flush=True)
            return cached
    digits = compute(n)
    os.makedirs(folder, exist_ok=True)
    with open(path + ".tmp", "wb") as f:  # temp name, so a stopped run never leaves a half file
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


def measure_scan(timeout: float = 60):
    """Returns (stream bytes/s, network plus decoding, with SEARCHERS parallel workers; local decode bytes/s)."""
    start, got = time.time(), {}

    def get(i):
        try:
            got[i] = fetch_words(i, 0, 100_000)
        except Exception:
            pass
    threads = [threading.Thread(target=get, args=(i,), daemon=True) for i in range(SEARCHERS)]  # stream mode downloads in parallel too
    for t in threads:
        t.start()
    for t in threads:  # a slow or dead network must not eat the time budget: give up after `timeout`
        t.join(max(start + timeout - time.time(), 0))
    samples = list(got.values())
    if not samples:
        return None
    net = sum(map(len, samples)) / (time.time() - start)
    start = time.time()
    find_all(decompress(samples[0], 100_000 * 19), b"0123456789")
    decode = len(samples[0]) / (time.time() - start) * SEARCHERS  # SEARCHERS processes decode at once
    return 1 / (1 / net + 1 / decode), decode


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


def auto(digits, seconds, allow, until=0):
    """Search with the sources in `allow` (cache, disk, download, stream, compute), the fastest way.
    `digits`: search that many digits. `seconds`: search as many as fit in that many seconds in total,
    measuring included; the run is stopped at the end of them, whatever it is doing. Neither: what
    is already there (saved computed digits, parts on disk) with no further work.
    Returns the computed digits if they are what to search (else None, with PREFIX/FIRST/STREAM_PARTS set)."""
    global FIRST, STREAM_PARTS, PREFIX, USE_DISK, SAVE
    USE_DISK, SAVE = "disk" in allow, "download" in allow
    cached = cached_digits() if "cache" in allow else 0
    disk = disk_digits() if USE_DISK else 0
    have = max(cached, disk)  # digits that need no work at all
    scan = bool(allow & {"stream", "download"})
    path = os.path.join(PARTS_DIR, "computed_pi.txt")
    speed = decode = cpu = n0 = None
    by_scan = 0
    if seconds is not None:
        arm_deadline(seconds)
        print("🤖 Measuring the network and this PC...", flush=True)
        if scan:
            measured = cached_measure(f"scan{SEARCHERS}", lambda: measure_scan(max(seconds * 0.2, 1)))  # at most a fifth of the budget
            if measured is None:
                print("🤖 The network is too slow to use here; searching what is saved", flush=True)
                scan = False
            else:
                speed, decode = measured
        if "compute" in allow:
            cpu, n0 = cached_measure("compute", measure_compute)
        left = max(DEADLINE - time.time(), 0)
        by_scan = by_compute = 0
        if scan:
            latency = SEARCHERS * PART_WORDS * 8 / decode  # nothing counts until the first parts, read side by side, are done
            def scan_seconds(n):  # what is saved is searched at the decode speed, the rest streamed
                return min(n, have) / 19 * 8 / decode + max(n - have, 0) / 19 * 8 / speed
            lo, hi = 0, 10**14
            while hi - lo > 1000:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if scan_seconds(mid) <= left - latency else (lo, mid)
            by_scan = lo
        if cpu:
            lo, hi = n0, MAX_COMPUTE
            while hi - lo > 1000:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if compute_seconds(mid, cpu, n0) <= left * 0.85 else (lo, mid)
            by_compute = lo if compute_seconds(lo, cpu, n0) <= left * 0.85 else 0
        if by_compute > (by_scan if scan else have):  # scan: what is saved counts only as far as time reaches
            print(f"🤖 Computing {by_compute:,} digits fits best in {left:.0f} s", flush=True)
            return prepare(["compute", str(by_compute)])
        digits = None  # scan as far as the time reaches
        print(f"🤖 Searching as far as {seconds:g} s reach", flush=True)
    elif until and scan:  # as far as it takes to find that many: all the parts, in order, stopping at the last needed
        by_scan = 10**14
    elif digits is None:
        digits = have
        if not digits:
            sys.exit("❌ Nothing saved to search. Give a number of digits or seconds, or allow download, stream or compute.")

    if digits is not None:
        if cached >= digits:
            print(f"🤖 Using the saved computed digits, searching {digits:,}", flush=True)
            with open(path, "rb") as f:
                return f.read(digits + 1)
        FIRST = digits
        if disk >= digits:
            print(f"🤖 Using the parts on disk, searching {digits:,} digits", flush=True)
            return None
        if scan and speed is None:
            print("🤖 Measuring the network and this PC...", flush=True)
            measured = cached_measure(f"scan{SEARCHERS}", measure_scan)
            if measured is None:
                scan = False
            else:
                speed, decode = measured
        if "compute" in allow and cpu is None and digits <= MAX_COMPUTE:
            cpu, n0 = cached_measure("compute", measure_compute)
        stream_s = (digits - have) / 19 * 8 / speed if scan else float("inf")
        compute_s = compute_seconds(digits, cpu, n0) if cpu else float("inf")
        if stream_s == compute_s == float("inf"):
            print(f"🤖 Nothing allowed can reach {digits:,} digits; searching the {have:,} that are saved", flush=True)
            if not have:
                sys.exit("❌ Nothing saved and no allowed source can produce the digits.")
            FIRST = have
            digits = have
        else:
            print(f"🤖 Estimate for {digits:,} digits: scan the rest {stream_s:.0f} s, compute all {compute_s:.0f} s", flush=True)
            if compute_s < stream_s:
                print("🤖 Computing (faster here)", flush=True)
                return prepare(["compute", str(digits)])
            STREAM_PARTS = parts_for_digits(digits)
    else:
        STREAM_PARTS = parts_for_digits(min(10**14, max(by_scan * 2, have))) if scan else 0
    if cached > disk and cached < (digits or float("inf")):  # the saved digits are searched in RAM, the parts only after them
        print(f"🤖 Saved digits ({cached:,}) first, then the parts", flush=True)
        with open(path, "rb") as f:
            PREFIX = f.read(cached + 1)[1:]
    elif disk:
        print(f"🤖 Parts on disk ({disk:,} digits) first, then the rest", flush=True)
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
        if gigabytes is not None or not os.path.exists(part_path(0)):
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

    with open(part_path(0), "rb") as f:
        head = decompress(f.read(), part_info(0)[3])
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
    global GRID, GRID_CONTEXT, FIRST, PARTS_DIR, SEARCHERS, DOWNLOADS, MIN_FREE, STREAM_PARTS, UNTIL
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
    parser.add_argument("--allow", default="cache,disk,download,stream,compute", help="auto mode: sources it may use, from cache,disk,download,stream,compute")
    parser.add_argument("--first", type=int, metavar="N", help="search only the first N digits of the downloaded parts")
    parser.add_argument("--dir", default=PARTS_DIR, help="folder of the downloaded parts, e.g. on another drive")
    parser.add_argument("--workers", type=int, default=SEARCHERS, help="search processes, about 150 MB RAM each (default %(default)s)")
    parser.add_argument("--downloads", type=int, default=DOWNLOADS, help="parallel downloads (default %(default)s)")
    parser.add_argument("--keep-free", type=float, default=MIN_FREE / 1024**3, metavar="GB", help="stop downloading below this free space (default %(default)s)")
    args = parser.parse_intermixed_args()
    if min(args.workers, args.downloads) < 1 or min(args.show, args.context, args.keep_free) < 0:
        parser.error("--workers and --downloads start at 1, the other numbers at 0")
    PARTS_DIR, SEARCHERS, DOWNLOADS = os.path.abspath(args.dir), args.workers, args.downloads
    MIN_FREE = args.keep_free * 1024**3
    GRID, GRID_CONTEXT = max(args.grid, 0), max(args.grid_context, 0)
    if args.first is not None:
        if args.first < 1:
            parser.error("--first starts at 1")
        FIRST = args.first
    show = args.show or int(args.context > 0)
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
        if not allow or allow - {"cache", "disk", "download", "stream", "compute"}:
            parser.error("--allow takes cache, disk, download, stream, compute")
        computed = auto(args.digits, args.seconds, allow, UNTIL)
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
