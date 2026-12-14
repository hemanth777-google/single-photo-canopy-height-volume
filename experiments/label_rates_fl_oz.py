#!/usr/bin/env python3
"""Label rates with their source page, original unit, and a US fluid-ounce value.

Every record below was read from the PDFs in Labels/ on 2026-09-13 (page numbers
are PDF page numbers, with the printed page number beside them where they differ).
The Trifluralin labels have a broken text layer, so their values were read from
rendered page images.

Rules applied:
  - A LIQUID product volume (gallon, quart, pint, fluid ounce) is converted to US
    fluid ounces: 1 gal = 128 fl oz, 1 qt = 32 fl oz, 1 pt = 16 fl oz.
  - A DRY product mass (lb of product) is NOT converted to fluid ounces. Trifluralin
    60D is a dry product sold in bags, so its rates stay in pounds.
  - Active ingredient (a.i.) mass is kept separate from product volume. The only
    cross-product comparison made is Trifluralin 60D (60.0% a.i., dry) against
    Trifluralin 4 E.C. (4 lb a.i. per US gallon, liquid): the same pounds of a.i.
    per acre, expressed as fluid ounces of the 4 E.C. product. That is an
    equivalent amount of a DIFFERENT product, labelled as such.

Writes results/appl/label_rates_fl_oz.{json,csv}
"""
from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "appl"

FLOZ = {"gal": 128.0, "qt": 32.0, "pt": 16.0, "fl oz": 1.0}

PRODUCTS = {
    "Trifluralin 60D": dict(
        file="Labels/Official EPA Trifluralin 60D label PDF.pdf", epa_reg="5905-521",
        registrant="Helena Agri-Enterprises, LLC", accepted="2022-09-12",
        form="dry", ai="trifluralin 60.0% by weight",
        ai_lb_per_product_unit=0.60, product_unit="lb",
        form_evidence="PDF p.5 (printed p.3): 'Completely empty bag into application equipment', "
                      "'until dusts have settled', 'scrape up spillage'. Rates are pounds of product. "
                      "No liquid version of Trifluralin 60D exists.",
        stage_rule="Preemergence only, soil incorporated within 24 hours. 'It does not control "
                   "established weeds.' Rate set by soil texture (PDF p.7, printed p.5; PDF p.11, printed p.9)."),
    "Trifluralin 4 E.C.": dict(
        file="Labels/Official EPA Trifluralin 4 EC label PDF (liquid, 5905-519, 2022-04-07).pdf",
        epa_reg="5905-519", registrant="Helena Agri-Enterprises, LLC", accepted="2022-04-07",
        form="liquid (emulsifiable concentrate, contains petroleum distillates)",
        ai="trifluralin 43.0%; one gallon contains 4 pounds of trifluralin",
        ai_lb_per_gal=4.0, product_unit="pt",
        form_evidence="PDF p.3 (printed p.1): 'One gallon contains 4 pounds of trifluralin.' "
                      "Downloaded 2026-09-13 from EPA PPLS 005905-00519-20220407.pdf.",
        stage_rule="Preemergence only, soil incorporated. Rate set by soil texture class "
                   "(Soil Texture Guide, PDF p.10, printed p.8)."),
    "Glyphosate 41%": dict(
        file="Labels/Official EPA Glyphosate label PDF.pdf", epa_reg="91543-1", form="liquid",
        ai="glyphosate isopropylamine salt 41.0%; 4 lb per US gallon (3 lb acid equivalent)",
        form_evidence="PDF p.3", stage_rule="Annual weeds banded at 6 inches tall."),
    "Dicamba DGA": dict(
        file="Labels/Official EPA Dicamba DGA label PDF.pdf", epa_reg="19713-687", form="liquid",
        ai="dicamba 39.4%, 4 lb per gallon", form_evidence="PDF p.2",
        stage_rule="Annuals by growth stage (small, actively growing / established); biennials by "
                   "rosette DIAMETER and bolting."),
    "Alligare 2,4-D Amine": dict(
        file="Labels/Official EPA 2,4-D label PDF.pdf", epa_reg="81927-38", form="liquid",
        ai="3.8 lb acid equivalent per gallon", form_evidence="PDF p.23",
        stage_rule="Annual broadleaf: 'small (2 to 3 inches tall) and actively growing' gets the "
                   "lower rate; biennials: rosette vs after flower stalks develop."),
    "Atrazine 4L": dict(
        file="Labels/Official EPA Atrazine 4L label PDF.pdf", epa_reg="33270-10", form="liquid",
        ai="4 lb atrazine per gallon", form_evidence="PDF p.3",
        stage_rule="A timing gate, not a graded rate: apply before weeds exceed 1.5 inches."),
}


def frac(s):
    return float(sum(Fraction(p) for p in s.split()))


# product, crop/site, weed stage or soil, low, high, unit, basis, page, note
R = [
    # ---- Trifluralin 60D (dry) - lb of product per acre, PDF p.14 (printed p.12)
    ("Trifluralin 60D", "asparagus, established, single application", "coarse soil", frac("1 2/3"), frac("1 2/3"), "lb", "product mass", "PDF p.14 (printed p.12), Broadcast Rates/Acre table", ""),
    ("Trifluralin 60D", "asparagus, established, single application", "medium soil", frac("2 1/2"), frac("2 1/2"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    ("Trifluralin 60D", "asparagus, established, single application", "fine soil", frac("3 1/3"), frac("3 1/3"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    ("Trifluralin 60D", "asparagus, split application (each of two)", "coarse soil", frac("7/8"), frac("7/8"), "lb", "product mass", "PDF p.14 (printed p.12)", "before harvest + after harvest"),
    ("Trifluralin 60D", "asparagus, split application (each of two)", "medium soil", frac("1 1/4"), frac("1 1/4"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    ("Trifluralin 60D", "asparagus, split application (each of two)", "fine soil", frac("1 2/3"), frac("1 2/3"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    ("Trifluralin 60D", "alfalfa, established (Western U.S. only)", "all soils", frac("1 2/3"), frac("1 2/3"), "lb", "product mass", "PDF p.14 (printed p.12)", "max 6 2/3 lb per year"),
    ("Trifluralin 60D", "barley, postplant incorporated", "coarse and medium soil", frac("7/8"), frac("7/8"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    ("Trifluralin 60D", "barley, postplant incorporated", "fine soil", frac("1 1/4"), frac("1 1/4"), "lb", "product mass", "PDF p.14 (printed p.12)", ""),
    # ---- Trifluralin 4 E.C. (liquid) - pints of product per acre
    ("Trifluralin 4 E.C.", "alfalfa, established, mechanically incorporated", "coarse soil", 1.5, 1.5, "pt", "product volume", "PDF p.16 (printed p.14)", ""),
    ("Trifluralin 4 E.C.", "alfalfa, established, mechanically incorporated", "medium soil", 2.0, 2.0, "pt", "product volume", "PDF p.16 (printed p.14)", ""),
    ("Trifluralin 4 E.C.", "alfalfa, established, mechanically incorporated", "fine soil", 2.0, 2.0, "pt", "product volume", "PDF p.16 (printed p.14)", ""),
    ("Trifluralin 4 E.C.", "alfalfa, established, surface applied (rainfall or irrigation)", "all soils", 4.0, 4.0, "pt", "product volume", "PDF p.17 (printed p.15)", "no more than 4 pt per application, 8 pt per year"),
    ("Trifluralin 4 E.C.", "asparagus, established, single application", "coarse soil", 2.0, 2.0, "pt", "product volume", "PDF p.17 (printed p.15)", "calendar-year max 2.0 pt"),
    ("Trifluralin 4 E.C.", "asparagus, established, single application", "medium soil", 3.0, 3.0, "pt", "product volume", "PDF p.17 (printed p.15)", "calendar-year max 3.0 pt"),
    ("Trifluralin 4 E.C.", "asparagus, established, single application", "fine soil", 4.0, 4.0, "pt", "product volume", "PDF p.17 (printed p.15)", "calendar-year max 4.0 pt"),
    ("Trifluralin 4 E.C.", "asparagus, split application (each of two)", "coarse soil", 1.0, 1.0, "pt", "product volume", "PDF p.17 (printed p.15)", ""),
    ("Trifluralin 4 E.C.", "asparagus, split application (each of two)", "medium soil", 1.5, 1.5, "pt", "product volume", "PDF p.17 (printed p.15)", ""),
    ("Trifluralin 4 E.C.", "asparagus, split application (each of two)", "fine soil", 2.0, 2.0, "pt", "product volume", "PDF p.17 (printed p.15)", ""),
    ("Trifluralin 4 E.C.", "dry beans, alone", "coarse soil", 1.0, 1.0, "pt", "product volume", "PDF p.18 (printed p.16)", ""),
    ("Trifluralin 4 E.C.", "dry beans, alone", "medium soil", 1.25, 1.5, "pt", "product volume", "PDF p.18 (printed p.16)", "lower rate where under 20 in rainfall + irrigation"),
    ("Trifluralin 4 E.C.", "dry beans, alone", "fine soil", 1.5, 2.0, "pt", "product volume", "PDF p.18 (printed p.16)", ""),
    ("Trifluralin 4 E.C.", "carrot", "coarse soil", 1.0, 1.0, "pt", "product volume", "PDF p.18 (printed p.16)", ""),
    ("Trifluralin 4 E.C.", "carrot", "medium soil", 1.25, 1.5, "pt", "product volume", "PDF p.18 (printed p.16)", ""),
    ("Trifluralin 4 E.C.", "carrot", "fine soil", 1.5, 2.0, "pt", "product volume", "PDF p.18 (printed p.16)", ""),
    # ---- postemergence products, graded by weed size or stage
    ("Glyphosate 41%", "annual weeds, 10 to 40 gal water per acre (Section 15.1)", "weeds less than 6 in tall", 1.0, 1.0, "qt", "product volume", "PDF p.49 (printed p.47)", ""),
    ("Glyphosate 41%", "annual weeds, 10 to 40 gal water per acre (Section 15.1)", "weeds over 6 in tall", 1.5, 1.5, "qt", "product volume", "PDF p.49 (printed p.47)", ""),
    ("Glyphosate 41%", "tank mixtures, annual weeds", "weeds less than 6 in tall", 1.0, 1.0, "qt", "product volume", "PDF p.41", ""),
    ("Glyphosate 41%", "tank mixtures, annual weeds", "weeds greater than 6 in tall", 2.0, 2.0, "qt", "product volume", "PDF p.41", ""),
    ("Glyphosate 41%", "other labeled annual weeds (corn)", "weeds less than 6 in tall", 1.0, 1.5, "pt", "product volume", "PDF p.16", ""),
    ("Glyphosate 41%", "other labeled annual weeds (corn)", "weeds over 6 in tall", 2.0, 3.0, "pt", "product volume", "PDF p.16", ""),
    ("Dicamba DGA", "Table 2, annual weeds", "small, actively growing", 8, 16, "fl oz", "product volume", "PDF p.8 (printed Page 7 of 30), Table 2", ""),
    ("Dicamba DGA", "Table 2, annual weeds", "established weed growth", 16, 24, "fl oz", "product volume", "PDF p.8, Table 2", ""),
    ("Dicamba DGA", "Table 2, biennial weeds", "rosette diameter 1 to 3 in", 8, 16, "fl oz", "product volume", "PDF p.8, Table 2", "PDF p.27 table words this 'less than 3 inches'"),
    ("Dicamba DGA", "Table 2, biennial weeds", "rosette diameter 3 in or more", 16, 32, "fl oz", "product volume", "PDF p.8, Table 2", ""),
    ("Dicamba DGA", "Table 2, biennial weeds", "bolting", 32, 32, "fl oz", "product volume", "PDF p.8, Table 2", "max 32 fl oz broadcast per application, 64 fl oz per year"),
    ("Alligare 2,4-D Amine", "crop stubble, annual broadleaf", "small (2 to 3 in tall), actively growing", 1.0, 1.0, "pt", "product volume", "PDF p.12 (printed p.11)", "label: 1 to 2 pt, lower rate on small weeds"),
    ("Alligare 2,4-D Amine", "crop stubble, annual broadleaf", "older and drought-stressed", 2.0, 2.0, "pt", "product volume", "PDF p.12 (printed p.11)", ""),
    ("Alligare 2,4-D Amine", "fallow land, annual broadleaf", "small (2 to 3 in tall), actively growing", 2.0, 2.0, "pt", "product volume", "PDF p.12 (printed p.11)", "label: 2 to 4 pt, lower rate on small weeds"),
    ("Alligare 2,4-D Amine", "fallow land, annual broadleaf", "older and drought-stressed", 4.0, 4.0, "pt", "product volume", "PDF p.12 (printed p.11)", ""),
    ("Alligare 2,4-D Amine", "crop stubble, biennial broadleaf", "spring rosette stage", 1.0, 1.0, "qt", "product volume", "PDF p.12 (printed p.11)", "label: 1 to 2 qt, lower rate in spring rosette"),
    ("Alligare 2,4-D Amine", "crop stubble, biennial broadleaf", "fall, or after flower stalks have developed", 2.0, 2.0, "qt", "product volume", "PDF p.12 (printed p.11)", ""),
    ("Atrazine 4L", "corn, Table 1, soils not highly erodible", "before weeds exceed 1.5 in", 4.0, 4.0, "pt", "product volume", "PDF p.14 (printed Page 13 of 28), Table 1", "2.0 lb a.i. per acre; a gate, not a graded rate"),
    ("Atrazine 4L", "corn, with emulsifiable oil or oil concentrate", "before pigweed and lambsquarters reach 6 in, all other weeds 4 in", 2.4, 2.4, "pt", "product volume", "PDF p.15", ""),
]


def main():
    rows = []
    for prod, site, stage, lo, hi, unit, basis, page, note in R:
        p = PRODUCTS[prod]
        row = dict(product=prod, epa_reg=p["epa_reg"], form=p["form"], crop_or_site=site,
                   stage_or_soil=stage, label_low=round(lo, 4), label_high=round(hi, 4),
                   label_unit=f"{unit} per acre", basis=basis, source=page, note=note,
                   fl_oz_low=None, fl_oz_high=None, ai_lb_low=None, ai_lb_high=None,
                   equiv_4EC_fl_oz_low=None, equiv_4EC_fl_oz_high=None)
        if unit in FLOZ:
            row["fl_oz_low"], row["fl_oz_high"] = lo * FLOZ[unit], hi * FLOZ[unit]
        if prod == "Trifluralin 60D":
            ai_lo, ai_hi = lo * 0.60, hi * 0.60
            row.update(ai_lb_low=round(ai_lo, 4), ai_lb_high=round(ai_hi, 4),
                       equiv_4EC_fl_oz_low=round(ai_lo / 4.0 * 128, 1),
                       equiv_4EC_fl_oz_high=round(ai_hi / 4.0 * 128, 1),
                       fl_oz_note="dry product: no fluid-ounce value exists; the equivalent "
                                  "columns are fluid ounces of Trifluralin 4 E.C. carrying the "
                                  "same pounds of trifluralin")
        if prod == "Trifluralin 4 E.C.":
            row.update(ai_lb_low=round(lo / 8.0 * 4.0, 4), ai_lb_high=round(hi / 8.0 * 4.0, 4))
        rows.append(row)

    # cross-check: the two trifluralin labels should give the same a.i. for asparagus
    check = []
    for soil in ("coarse soil", "medium soil", "fine soil"):
        for site in ("asparagus, established, single application",
                     "asparagus, split application (each of two)"):
            a = next(r for r in rows if r["product"] == "Trifluralin 60D"
                     and r["crop_or_site"] == site and r["stage_or_soil"] == soil)
            b = next(r for r in rows if r["product"] == "Trifluralin 4 E.C."
                     and r["crop_or_site"] == site and r["stage_or_soil"] == soil)
            check.append(dict(site=site, soil=soil, dry_60D_lb_product=a["label_low"],
                              dry_60D_lb_ai=a["ai_lb_low"], liquid_4EC_pt=b["label_low"],
                              liquid_4EC_fl_oz=b["fl_oz_low"], liquid_4EC_lb_ai=b["ai_lb_low"],
                              same_ai=abs(a["ai_lb_low"] - b["ai_lb_low"]) < 0.02))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"conversions": {"1 US gal": "128 fl oz", "1 US qt": "32 fl oz", "1 US pt": "16 fl oz"},
               "products": PRODUCTS, "rates": rows, "trifluralin_ai_crosscheck": check},
              open(OUT / "label_rates_fl_oz.json", "w"), indent=1)
    with open(OUT / "label_rates_fl_oz.csv", "w", newline="") as fh:
        cols = list(rows[0].keys()) + ["fl_oz_note"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for c in check:
        print(c)
    print(f"wrote results/appl/label_rates_fl_oz.{{json,csv}} ({len(rows)} rates)")


if __name__ == "__main__":
    main()
