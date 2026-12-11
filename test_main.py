"""Self-check: python test_main.py"""
import os
import random
import tempfile
import time

import numpy as np
import requests

import main
import web


def test_find_all_overlap():
    assert main.find_all(b"1111", b"11", 5) == (3, [0, 1, 2])
    assert main.find_all(b"121212", b"12", 2) == (3, [0, 2])


def test_in_order_mixes_disk_and_net():
    from concurrent.futures import ThreadPoolExecutor
    real, started, workers, main.SEARCHERS = main.scan_part, [], main.SEARCHERS, 2
    main.scan_part = lambda job: (started.append(job), time.sleep(0.01), job)[2]
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs = list(range(40))
            assert [r for r in main.in_order(pool, jobs, 30) if r is not None] == jobs
        assert started.index(30) < started.index(29)  # downloading began before the disk was done
    finally:
        main.scan_part, main.SEARCHERS = real, workers


def test_in_order_retries_out_of_memory():
    from concurrent.futures import ThreadPoolExecutor
    real, tried = main.scan_part, []
    def flaky(job):
        tried.append(job)
        if job == 3 and tried.count(3) == 1:
            raise MemoryError
        return job
    main.scan_part = flaky
    try:
        with ThreadPoolExecutor(2) as pool:
            assert [r for r in main.in_order(pool, list(range(8))) if r is not None] == list(range(8))
        assert tried.count(3) == 2
    finally:
        main.scan_part = real


def test_impact_file():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.environ["PI_IMPACT"] = os.path.join(d, "impact.flag")
        assert main.impact() == 100  # no file: normal
        open(os.environ["PI_IMPACT"], "w").write("40")
        assert main.impact() == 40  # the slider's value, read again on every call
    del os.environ["PI_IMPACT"]


def test_fetch_retries_damaged_download():
    class Resp:  # status 206 with this body
        status_code = 206

        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield self.body

    good, bad = np.array([123], dtype="<u8").tobytes(), np.array([10**19], dtype="<u8").tobytes()  # 10**19: not a 19-digit word
    real = main.requests.get, main.time.sleep, main.MAX_RETRIES
    try:
        main.time.sleep = lambda s: None
        answers = iter([Resp(bad), Resp(good)])
        main.requests.get = lambda *a, **k: next(answers)
        assert main.fetch_words(0, 0, 1) == good  # the damaged copy is downloaded again
        main.MAX_RETRIES, main.requests.get = 2, lambda *a, **k: Resp(bad)
        try:
            main.fetch_words(0, 0, 1)
        except requests.ConnectionError:
            pass
        else:
            raise AssertionError("a damaged copy every time must not pass")
    finally:
        main.requests.get, main.time.sleep, main.MAX_RETRIES = real


if __name__ == "__main__":
    # tiny layout: 50 digits per source file, so each file is a 38-digit part and a 12-digit part
    main.FILE_DIGITS, main.PART_WORDS = 50, 2
    digits = "".join(random.choice("01") for _ in range(100))
    with tempfile.TemporaryDirectory() as d:
        main.PARTS_DIR = d
        for i in range(4):
            _, first, words, n = main.part_info(i)
            chunk = digits[(i // 2) * 50 + first * 19:][:n].ljust(words * 19, "7")  # 7 = padding
            np.array([int(chunk[j:j + 19]) for j in range(0, words * 19, 19)], dtype="<u8").tofile(main.part_path(i))
        for q in ["0", "11", "010", digits[30:60], digits[45:95], "7"]:
            hits = [p + 1 for p in range(len(digits)) if digits.startswith(q, p)]
            assert main.search(q, 5) == (len(hits), hits[:5]), q
        assert main.digits_at(30, 40) == digits[29:69] and main.digits_at(95, 20) == digits[94:]
        assert main.parts_total() == 4
        for q in ["0", "010", digits[30:60]]:  # resumed after part 0 gives the same answer as from the start
            before = [p + 1 for p in range(38) if digits[:38].startswith(q, p)]
            full = main.search(q, 5)
            main.RESUME = 38, len(before), before[:5]
            assert main.search(q, 5) == full, q
            main.RESUME = None
        # the same parts as plain digits (.txt) read back the same, mixed with compressed ones
        for i in (0, 1, 3):
            _, first, words, n = main.part_info(i)
            os.replace(main.part_path(i), main.part_path(i, ext="bin") + ".old")
            open(main.part_path(i, ext="txt"), "w").write(digits[(i // 2) * 50 + first * 19:][:n])
        for q in ["0", "11", "010", digits[30:60], digits[45:95], "7"]:
            hits = [p + 1 for p in range(len(digits)) if digits.startswith(q, p)]
            assert main.search(q, 5) == (len(hits), hits[:5]), q
        assert main.digits_at(30, 40) == digits[29:69] and main.parts_on_disk() == 4
        # compress: same digits back; rebalance squeezes the most advanced plain parts first
        main.compress_part(3, d)
        assert main.part_file(3) == (main.part_path(3), False) and main.digits_at(30, 40) == digits[29:69]
        main.compress_part(0, d); main.compress_part(1, d)
        assert main.search(digits[45:95], 5)[0] >= 1
        plain = lambda: sorted(n for n in os.listdir(d) if n.endswith(".txt"))
        os.replace(main.part_path(0), main.part_path(0) + ".x"); open(main.part_path(0, ext="txt"), "w").write(digits[:38])
        assert plain() == ["part_000000.txt"]
        main.rebalance(d, 10**9); assert plain() == ["part_000000.txt"]
        main.rebalance(d, 0); assert plain() == [] and not any(n.startswith("part_") and n[-4:] in ".bin.txt" for n in os.listdir(d))
        for i in (0, 1, 2, 3):  # the rest of the checks need all four parts, plain again
            _, first, words, n = main.part_info(i)
            open(main.part_path(i, ext="txt"), "w").write(digits[(i // 2) * 50 + first * 19:][:n])
        main.rebalance(d, 38 + 38 + 12 + 12 - 1)
        assert plain() == ["part_000000.txt", "part_000001.txt", "part_000002.txt"] and os.path.exists(main.part_path(3))
        # budget: plain digits first, then compressed, then nothing
        free = main.shutil.disk_usage(d).free
        assert main.pick_format(0, d, float("inf"), 0) == "txt"
        used = sum(e.stat().st_size for e in os.scandir(d) if e.is_file())
        assert main.pick_format(0, d, used + 38, 0) == "txt" and main.pick_format(0, d, used + 37, 0) == "bin"
        assert main.pick_format(0, d, used + 7, 0) is None and main.pick_format(0, d, float("inf"), free) is None
    pi = main.compute(1000)
    assert len(pi) == 1001 and pi.startswith(b"314159265358979") and pi[762:768] == b"999999"
    assert main.compute(761) == pi[:762]  # truncated, not rounded up before the six 9s
    assert main.to_digits("0042") == "0042" and main.to_digits("Abz") == "010226"
    assert main.to_digits("שלום") == "21120613" and main.to_digits("a1") == "011" and main.to_digits("--x") is None
    assert web.build_args({"stream": "2", "search": "שלום"}) == ["stream", "2.0", "--save", "--search", "שלום"]
    assert web.build_args({"auto": "on", "allow": "ready", "until": "3", "save": "on", "budget": "50"}) == ["auto", "--allow=ready", "--until=3", "--budget=50.0", "--save"]
    calls = []
    main.download = calls.append
    with tempfile.TemporaryDirectory() as d:
        main.PARTS_DIR = d
        np.array([int(pi[1:20])], dtype="<u8").tofile(main.part_path(0))
        main.FILE_DIGITS = 19  # one 19-digit part, so the 100 computed digits reach further
        assert main.prepare(["compute", "100", "0"]) == pi[:101] and calls == [0.0]
        os.remove(main.part_path(0))
        calls.clear()
        assert main.prepare(["compute", "100"]) == pi[:101] and calls == []
        assert main.prepare(["2"]) is None and calls == [2.0]
    assert web.build_args({"gb": "1", "compute": "5", "show": "2", "search": "12 3"}) == ["1.0", "compute", "5", "--show=2", "--save", "--search", "12", "3"]
    assert web.build_args({"real": "on", "gb": "9"}) == ["real", "--save"]
    for bad in ({"search": "--help"}, {"gb": "x"}, {"workers": "1.5"}, {"stream": "1", "gb": "1"}):
        try:
            web.build_args(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    test_in_order_mixes_disk_and_net()
    test_in_order_retries_out_of_memory()
    test_impact_file()
    test_fetch_retries_damaged_download()
    print("OK")
