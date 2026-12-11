"""
extract_simbrief.py   --   ONE-OFF extraction of the SimBrief flight log into advanced/data/simbrief_LHR_BOS.csv
================================================================================================================
Only one flight plan is used, reads the FLIGHT LOG section of the OFP text
(`pdftotext -layout OFP.pdf OFP.txt`), writes one CSV row per waypoint, and CHECKS the result against the totals printed
on the OFP. Keep the CSV (it is the input data of the advanced method) and cite the OFP in the report.

    python3 extract_simbrief.py OFP.txt data/simbrief_LHR_BOS.csv

Log layout (3 lines per waypoint; FIR-boundary rows have only lines 2-3 and no flight data):
    line 1  AWY   FL   IMT  MN(Mach)  WIND(dir/spd)  OAT(C)  EFOB(t)  PBRN(t)      <- flight conditions of the leg ENDING here
    line 2  IDENT LAT  EET  ETO  MORA  ITT  [TAS]  COMP  TDV
    line 3  IDENT LONG TTLT  ATO  DIS   RDIS  [GS  [SHR]  TRP]
EET/TTLT are HHMM; DIS = leg distance (NM), RDIS = distance to go (NM); latitude/longitude are degrees + decimal minutes.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

LAT = re.compile(r"([NS])(\d{2})(\d{2}\.\d)")
LON = re.compile(r"([EW])(\d{3})(\d{2}\.\d)")
L1 = re.compile(r"(?P<fl>\d{3})\s+(?:(?P<imt>\d{3})\s+)?(?P<mn>\.\d\d)\s+(?P<wd>\d{3})/(?P<ws>\d{3})\s+"
                r"(?P<oat>[MP]?\d+)\s+(?P<efob>\d+\.\d)\s+(?P<pbrn>\d+\.\d)")


def deg(sign, d, m):
    v = int(d) + float(m) / 60.0
    return -v if sign in "SW" else v


def hhmm(s):
    return int(s[:2]) * 60 + int(s[2:])


def signed(tok):                    # 'M50' -> -50, 'P05' -> +5, '08' -> 8
    return -int(tok[1:]) if tok[0] == "M" else int(tok.lstrip("P"))


def parse(txt_path: Path) -> list[dict]:
    lines = txt_path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if "FLIGHT LOG" in l)
    end = next(i for i, l in enumerate(lines) if "ETOPS/ETP CRITICAL POINT INFORMATION" in l)
    log = [l for l in lines[start:end] if l.strip()]
    rows = []
    for i, l in enumerate(log):
        m2 = re.search(r"\s([NS]\d{4}\.\d)\s+(?:(\d{4})\s+)?\.\.\.\s*(.*)$", l)
        if not m2 or i + 2 > len(log):
            continue
        l3 = log[i + 1]
        m3 = re.search(r"([EW]\d{5}\.\d)\s+(\d{4})\s+\.\.\.\s*(.*)$", l3)
        if not m3:
            continue
        ident = l[:m2.start()].strip()
        a = LAT.match(m2.group(1)); b = LON.match(m3.group(1))
        nums2 = m2.group(3).split()                         # MORA ITT [TAS] COMP TDV
        nums3 = [t for t in m3.group(3).split() if t.isdigit()]   # DIS RDIS [GS [SHR] TRP]  ('....' = actuals, empty)
        if hhmm(m3.group(2)) == 0 and len(nums3) == 2:      # departure row has no DIS: [RDIS, GS]
            nums3 = ["0", nums3[0], nums3[1]]
        elif len(nums3) == 1:                               # destination row: only DIS
            nums3 = [nums3[0], "0"]
        comp = next((t for t in nums2 if re.fullmatch(r"[MP]\d{3}", t)), "")
        plain2 = [t for t in nums2 if t.isdigit()]
        tas = float(plain2[2]) if len(plain2) >= 3 else None
        row = dict(ident=ident.lstrip("-"), lat=round(deg(*a.groups()), 4), lon=round(deg(*b.groups()), 4),
                   ttlt_min=hhmm(m3.group(2)), dis_nm=float(nums3[0]) if nums3 else None,
                   rdis_nm=float(nums3[1]) if len(nums3) > 1 else None,
                   gs_kt=float(nums3[2]) if len(nums3) > 2 else None, tas_kt=tas,
                   headwind_kt=(-signed(comp) if comp else None),  # COMP is a tailwind component: M = headwind (minus)
                   fl=None, mach=None, wind_dir=None, wind_kt=None, oat_c=None, efob_t=None, pbrn_t=None)
        m1 = L1.search(log[i - 1]) if i > 0 else None
        if m1:
            row.update(fl=int(m1["fl"]), mach=float(m1["mn"]), wind_dir=int(m1["wd"]), wind_kt=int(m1["ws"]),
                       oat_c=signed(m1["oat"]), efob_t=float(m1["efob"]), pbrn_t=float(m1["pbrn"]))
        rows.append(row)
    return rows


def check(rows):
    """Totals printed on the OFP: ground distance 3016 NM, trip time 7 h 18, TOC burn ~2.6 t, TOD burn ~17.7 t."""
    first, last = rows[0], rows[-1]
    print(f"{len(rows)} waypoints; start RDIS {first['rdis_nm']:.0f} NM (OFP 3016), "
          f"last TTLT {last['ttlt_min'] // 60} h {last['ttlt_min'] % 60:02d} (OFP 7 h 18)")
    toc = next(r for r in rows if r["ident"] == "T O C"); tod = next(r for r in rows if r["ident"] == "T O D")
    print(f"TOC burn {toc['pbrn_t']} t, TOD burn {tod['pbrn_t']} t -> cruise ~{tod['pbrn_t'] - toc['pbrn_t']:.1f} t")
    print("rows without a flight-condition line (FIR boundaries):", [r["ident"] for r in rows if r["fl"] is None])


if __name__ == "__main__":
    rows = parse(Path(sys.argv[1]))
    check(rows)
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
