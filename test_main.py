"""Self-check: python test_main.py"""
import os
import random
import tempfile

import numpy as np

import main
import web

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
    pi = main.compute(1000)
    assert len(pi) == 1001 and pi.startswith(b"314159265358979") and pi[762:768] == b"999999"
    assert main.compute(761) == pi[:762]  # truncated, not rounded up before the six 9s
    assert main.to_digits("0042") == "0042" and main.to_digits("Abz") == "010226"
    assert main.to_digits("שלום") == "21120613" and main.to_digits("a1") is None and main.to_digits("--x") is None
    assert web.build_args({"stream": "2", "search": "שלום"}) == ["stream", "2.0", "--search", "שלום"]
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
    assert web.build_args({"gb": "1", "compute": "5", "show": "2", "search": "12 3"}) == ["1.0", "compute", "5", "--show=2", "--search", "12", "3"]
    assert web.build_args({"real": "on", "gb": "9"}) == ["real"]
    for bad in ({"search": "--help"}, {"gb": "x"}, {"workers": "1.5"}, {"stream": "1", "gb": "1"}):
        try:
            web.build_args(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("OK")


def test_find_all_overlap():
    assert main.find_all(b"1111", b"11", 5) == (3, [0, 1, 2])
    assert main.find_all(b"121212", b"12", 2) == (3, [0, 2])
