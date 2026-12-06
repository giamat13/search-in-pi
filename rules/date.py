"""Example rule: any calendar date written DDMMYYYY with a year from 1900 to 2099.

A rule is a Python file with:
  PATTERN  regex over the digits (required). Overlapping matches are all found.
  WIDTH    the longest text PATTERN can match (required)
  check    optional function(text) -> bool, for anything a regex cannot say
  NAME     optional label
Run it:  python main.py --rule rules/date.py --show 10 --context 5
"""
import datetime

NAME = "any date DDMMYYYY"
PATTERN = r"(0[1-9]|[12][0-9]|3[01])(0[1-9]|1[0-2])(19|20)[0-9]{2}"
WIDTH = 8


def check(text):  # e.g. 31022020 has the right shape but is not a real date
    try:
        datetime.date(int(text[4:]), int(text[2:4]), int(text[:2]))
        return True
    except ValueError:
        return False
