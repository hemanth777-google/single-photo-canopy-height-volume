"""
Extract the size / growth-stage -> application-rate structure from the five EPA
labels in Labels/.

Outputs
  results/appl/label_rates_glyphosate_annuals.csv   species x max height -> rate
  results/appl/label_rate_rules.json                every non-tabular rule, with page

Requires poppler's pdftotext on PATH.  The Trifluralin PDF has a broken ToUnicode
map (letters come out shifted by 29 and digits are lost entirely), so its numeric
rates were read from a rendered page image and are recorded here with the page
noted; everything else is parsed from the text layer.
"""
import csv, json, os, re, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "Labels")
OUT = os.path.join(ROOT, "results", "appl")
os.makedirs(OUT, exist_ok=True)

PDFS = {
    "Glyphosate": "Official EPA Glyphosate label PDF.pdf",
    "2,4-D": "Official EPA 2,4-D label PDF.pdf",
    "Atrazine 4L": "Official EPA Atrazine 4L label PDF.pdf",
    "Dicamba DGA": "Official EPA Dicamba DGA label PDF.pdf",
    "Trifluralin 60D": "Official EPA Trifluralin 60D label PDF.pdf",
}


def text_of(name):
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as fh:
        tmp = fh.name
    subprocess.run(["pdftotext", "-layout", os.path.join(LAB, PDFS[name]), tmp],
                   check=True)
    t = open(tmp, encoding="utf-8", errors="replace").read()
    os.unlink(tmp)
    return t


# ------------------------------------------------- glyphosate annual weed ladder
# Section 15.0: the columns are rates in fl oz/acre and each cell is the MAXIMUM
# weed height (inches) that rate will control for that species.
GLYPH_RATES = [12, 16, 24, 32, 40, 48]


def parse_glyphosate_annuals(txt):
    lines = txt.split("\n")
    a = next(i for i, l in enumerate(lines) if "15.0 ANNUAL WEEDS RATE TABLES" in l)
    b = next(i for i, l in enumerate(lines) if "15.1 Annual Weeds" in l)
    skip = re.compile(r"RATE|FLUID OUNCES|WEED SPECIES|MAXIMUM HEIGHT|^\s*\d+\s*$"
                      r"|Not registered|^\s*$|^\d(For control|Performance|Do not treat)")
    rows = []
    for l in lines[a + 1:b]:
        if skip.search(l):
            continue
        toks = l.split()
        if not toks:
            continue
        idx = None
        for i, t in enumerate(toks):
            rest = toks[i:]
            if (re.fullmatch(r"-|\d+\+?", t) and len(rest) >= 3
                    and all(re.fullmatch(r"-|\d+\+?", x) for x in rest)):
                idx = i
                break
        if idx is None:
            if rows and len(toks) <= 3 and not any(c.isdigit() for c in l):
                rows[-1]["species"] = (rows[-1]["species"] + " " + " ".join(toks)).strip()
            continue
        name, vals, region = " ".join(toks[:idx]).strip(), toks[idx:], ""
        for r in ("South", "North"):
            if name.endswith(r):
                name, region = name[:-len(r)].strip(), r
            elif name == r:
                name, region = "", r
        if not name and rows:
            name = rows[-1]["species"]
        if len(vals) < 6:
            vals = ["-"] * (6 - len(vals)) + vals
        rows.append({"species": name, "region": region, "vals": vals[:6]})
    out = []
    for r in rows:
        for i, v in enumerate(r["vals"]):
            if v == "-":
                continue
            # tidy two known wrap artefacts: a footnote marker that swallowed the
            # next cell ("Kochia3* - 3 to"), and a Latin name orphaned onto its own
            # row under Horseweed/Marestail.
            nm = r["species"]
            nm = re.sub(r"\s*-\s*\d+\s*(to)?\s*$", "", nm)
            nm = re.sub(r"[*\d,]+$", "", nm).strip()
            if nm.startswith("(") and out:
                nm = out[-1]["species"]
            out.append({"species": nm,
                        "species_raw": r["species"],
                        "region": r["region"] or "all",
                        "max_weed_height_in": v,
                        "rate_fl_oz_per_acre": GLYPH_RATES[i]})
    return out


RULES = [
  dict(product="Glyphosate", page=45, section="15.0 Annual weeds rate table",
       category_variable="weed species + maximum weed height (in)",
       categories="six rate steps: 12, 16, 24, 32, 40, 48 fl oz/acre",
       rate="each cell gives the tallest weed that rate will control, per species",
       example="Barnyardgrass (South): 3 in -> 16 fl oz, 5 in -> 24, 7 in -> 32, "
               "9 in -> 40, 12 in -> 48 fl oz/acre",
       note="requires the weed SPECIES as well as its height"),
  dict(product="Glyphosate", page=47, section="15.1 Annual weeds, 10-40 GPA",
       category_variable="weed height", categories="< 6 in; > 6 in",
       rate="1 qt/acre; 1.5 qt/acre",
       example=None, note="generic fallback when the species is unknown"),
  dict(product="Glyphosate", page=41, section="farmstead / tank mixes",
       category_variable="weed height", categories="< 6 in; > 6 in",
       rate="1 qt/acre; 2 qt/acre",
       example=None, note="perennials 2 to 5 qt/acre regardless of height"),
  dict(product="Glyphosate", page=16, section="corn tank mixes",
       category_variable="weed height", categories="< 6 in; > 6 in",
       rate="1 to 1.5 pt/acre; 2 to 3 pt/acre", example=None, note=None),
  dict(product="Glyphosate", page=18, section="grain sorghum",
       category_variable="weed height", categories="< 6 in; > 6 in",
       rate="1.5 to 2 pt/acre; 2 to 3 pt/acre", example=None, note=None),
  dict(product="Glyphosate", page=13, section="15.3 hand-held / high volume",
       category_variable="weed height", categories="< 6 in; > 6 in",
       rate="0.5% solution; 1% solution",
       example=None,
       note="2% for hard-to-control perennials; 5% when coverage is incomplete"),
  dict(product="Glyphosate", page=48, section="16.0 Perennial weeds rate table",
       category_variable="species + growth stage (bud, bloom, seedhead, regrowth height)",
       categories="per species", rate="1 to 5 qt/acre, species specific",
       example="Bermudagrass 3 to 5 qt/acre at seedhead; alfalfa 1 qt/acre after "
               "regrowth to 6 to 8 in",
       note=None),
  dict(product="Glyphosate", page=57, section="17.0 Woody brush and trees",
       category_variable="plant size and stand density",
       categories="qualitative: larger plants and dense stands take the higher rate",
       rate="2 to 5 qt/acre, species specific; apply after full leaf expansion",
       example=None, note=None),
  dict(product="Dicamba DGA", page=8, section="Table 2, annuals",
       category_variable="growth stage", categories="small and actively growing; established",
       rate="8 to 16 fl oz/acre; 16 to 24 fl oz/acre",
       example=None, note='"small" is not defined numerically for annuals'),
  dict(product="Dicamba DGA", page=8, section="Table 2, biennials",
       category_variable="rosette diameter",
       categories="1 to 3 in; 3 in or more; bolting",
       rate="8 to 16 fl oz/acre; 16 to 32 fl oz/acre; 32 fl oz/acre",
       example=None, note="the only numeric size band in this label"),
  dict(product="Dicamba DGA", page=8, section="Table 2, perennials and woody",
       category_variable="growth stage / level of control wanted",
       categories="top growth suppression; top growth control and root suppression; "
                  "listed perennials, woody stems",
       rate="8 to 16; 16 to 32; 32 fl oz/acre",
       example=None, note="do not broadcast more than 32 fl oz/acre in one application"),
  dict(product="Dicamba DGA", page=27, section="spot / high-volume table",
       category_variable="same stages as Table 2",
       categories="annual small; annual established; biennial < 3 in; biennial >= 3 in",
       rate="8-16 fl oz + 25-50 gal water; 16-24 + 50-75; 8-16 + 25-50; 16-32 + 50-100",
       example=None, note="spray concentration 3 to 4 percent v/v"),
  dict(product="Dicamba DGA", page=None, section="timing gates",
       category_variable="weed height",
       categories="best performance below 6 in; below 3 in for late-season corn",
       rate="no separate rate, this is a timing limit", example=None, note=None),
  dict(product="2,4-D", page=None, section="crop stubble, annual broadleaf",
       category_variable="weed height / age",
       categories="small, 2 to 3 in and actively growing; older or drought stressed",
       rate="1 pt/acre; 2 pt/acre", example=None, note=None),
  dict(product="2,4-D", page=None, section="crop stubble, biennial broadleaf",
       category_variable="growth stage",
       categories="seedling to rosette, spring; after flower stalks develop, fall",
       rate="1 qt/acre; 2 qt/acre", example="musk thistle", note=None),
  dict(product="2,4-D", page=None, section="crop stubble, perennial broadleaf",
       category_variable="growth stage", categories="bud to bloom or good vegetative growth",
       rate="1 to 2 qt/acre", example="Canada thistle, field bindweed", note=None),
  dict(product="2,4-D", page=None, section="fallow land",
       category_variable="weed height / age",
       categories="annuals small, 2 to 3 in; annuals older or stressed; established perennials",
       rate="2 pt/acre; up to 4 pt/acre; up to 4 pt/acre", example=None,
       note="per-crop maxima apply, for example 3 pt/acre per postemergence application"),
  dict(product="Atrazine 4L", page=14, section="Tables 1 to 4",
       category_variable="SOIL erodibility and texture plus timing, NOT weed size",
       categories="highly erodible with >=30% residue; highly erodible with <30% residue; "
                  "not highly erodible",
       rate="4 pt/acre; 3.2 pt/acre; 4 pt/acre. Postemergence max 4 pt/acre, "
            "5 pt/acre total per calendar year",
       example=None, note="the rate does not change with weed size"),
  dict(product="Atrazine 4L", page=14, section="postemergence timing gate",
       category_variable="weed height",
       categories="apply BEFORE weeds exceed 1.5 in; 4 in for most species and 6 in for "
                  "pigweed and lambsquarters in oil-concentrate mixes; crop below 12 in",
       rate="go / no-go, not a graded rate", example=None,
       note="the only place weed size enters the atrazine label"),
  dict(product="Trifluralin 60D", page=9, section="soil texture groups",
       category_variable="SOIL TEXTURE, not plant size",
       categories="coarse: sand, loamy sand, sandy loam; medium: loam, silty clay loam, "
                  "silt loam, silt, sandy clay loam; fine: clay, clay loam, silty clay "
                  "loam, silty clay, sandy clay, sandy clay loam",
       rate="see the per-crop tables", example=None,
       note="preemergence and soil-incorporated; existing weeds must be destroyed before "
            "application, so no weed is visible when the rate is chosen"),
  dict(product="Trifluralin 60D", page=12, section="asparagus, established",
       category_variable="soil texture", categories="coarse; medium; fine",
       rate="single application 1 2/3; 2 1/2; 3 1/3 lb/acre "
            "(split 7/8 + 7/8; 1 1/4 + 1 1/4; 1 2/3 + 1 2/3)",
       example=None, note="calendar-year maximum equals the single-application rate"),
  dict(product="Trifluralin 60D", page=12, section="barley",
       category_variable="soil texture", categories="coarse and medium; fine",
       rate="7/8 lb/acre; 1 1/4 lb/acre", example=None,
       note="postplant incorporated, before the crop emerges"),
  dict(product="Trifluralin 60D", page=12, section="alfalfa, established",
       category_variable="none", categories="not size dependent",
       rate="1 2/3 lb/acre per application, 6 2/3 lb/acre per year", example=None,
       note=None),
]


def main():
    gly = parse_glyphosate_annuals(text_of("Glyphosate"))
    with open(os.path.join(OUT, "label_rates_glyphosate_annuals.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["species", "species_raw", "region",
                                           "max_weed_height_in",
                                           "rate_fl_oz_per_acre"])
        w.writeheader()
        w.writerows(gly)
    json.dump({"rules": RULES,
               "glyphosate_annual_rows": len(gly),
               "glyphosate_species": len({r["species"] for r in gly})},
              open(os.path.join(OUT, "label_rate_rules.json"), "w"), indent=1)
    print(f"glyphosate annual ladder: {len(gly)} rows, "
          f"{len({r['species'] for r in gly})} species")
    print(f"rule set: {len(RULES)} entries across {len({r['product'] for r in RULES})} products")


if __name__ == "__main__":
    main()
