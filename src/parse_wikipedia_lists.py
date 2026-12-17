"""
Parse the Turkish Wikipedia pages used for outcome and seniority variables.

Inputs (raw wikitext, fetched from tr.wikipedia.org via the MediaWiki API, Dec 2026)
  data/external/wikitext/tbmm_28.wikitext      TBMM 28. dönem milletvekilleri listesi  (elected 14 May 2023)
  data/external/wikitext/tbmm_27.wikitext      TBMM 27. dönem milletvekilleri listesi  (elected June 2018)
  data/external/wikitext/hukumet_66.wikitext   66. Türkiye Hükûmeti (cabinet 2018–2023)

Outputs
  data/external/mps_28th_term_wikipedia.csv    province, name
  data/external/mps_27th_term_wikipedia.csv    province, name
  data/external/cabinet_2018_2023.csv          name, office, start, end, in_office_apr2023

Run:  python src/parse_wikipedia_lists.py
"""
import re
from pathlib import Path

import pandas as pd

EXT = Path(__file__).resolve().parents[1] / "data" / "external"
WIKI = EXT / "wikitext"
LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def parse_mp_list(path):
    """Rows of the 'Milletvekilleri' table: the province link opens a block, the first person link is the MP."""
    w = path.read_text(encoding="utf-8")
    sec = w[w.index("== Milletvekilleri"): w.index("== Kaynakça")]
    out, prov = [], None
    for row in sec.split("\n|-\n"):
        row = row.strip()
        if not row.startswith("|"):
            continue
        m = re.search(r"\[\[([^\]|]+?) milletvekilleri listesi\|([^\]]+)\]\]", row)
        rest = row
        if m:
            prov, rest = m.group(2), row[m.end():]
        links = LINK.findall(rest)
        if links:
            out.append((prov, re.sub(r"\s*\(.*\)$", "", links[0][1] or links[0][0])))
    return pd.DataFrame(out, columns=["province", "name"])


def parse_cabinet(path):
    """Rows of the 'Kabine üyeleri' table: person link (not a file), then start and end dates."""
    w = path.read_text(encoding="utf-8")
    sec = w[w.index("== Kabine üyeleri"):]
    sec = sec[: sec.index("|}")]
    out, office = [], None
    for row in sec.split("\n|-\n")[1:]:
        lines = [l.strip() for l in row.split("\n") if l.strip()]
        for l in lines:
            if "<br/>" in l and "[[" in l:
                office = LINK.findall(l.split("<br/>")[-1])[0]
                office = office[1] or office[0]
        names = [LINK.match(l.lstrip("|").strip()) for l in lines]
        names = [m for m in names if m and not m.group(1).startswith(("Dosya:", "File:"))
                 and "Parti" not in m.group(1) and m.group(1) != "Bağımsız siyasetçi"]
        dates = [l.lstrip("|").strip() for l in lines if re.search(r"\d{4}$", l)]
        if names and len(dates) >= 2:
            out.append((names[0].group(1), office, dates[-2], dates[-1]))
    d = pd.DataFrame(out, columns=["name", "office", "start", "end"])
    d["in_office_apr2023"] = d["end"].str.contains("2023")
    return d


def main():
    parse_mp_list(WIKI / "tbmm_28.wikitext").to_csv(EXT / "mps_28th_term_wikipedia.csv", index=False)
    mp27 = parse_mp_list(WIKI / "tbmm_27.wikitext")
    mp27.to_csv(EXT / "mps_27th_term_wikipedia.csv", index=False)
    cab = parse_cabinet(WIKI / "hukumet_66.wikitext")
    cab.to_csv(EXT / "cabinet_2018_2023.csv", index=False)
    print(f"27th-term MPs: {len(mp27)} in {mp27.province.nunique()} districts | "
          f"cabinet members 2018–23: {len(cab)} ({cab.in_office_apr2023.sum()} in office in Apr 2023)")


if __name__ == "__main__":
    main()
