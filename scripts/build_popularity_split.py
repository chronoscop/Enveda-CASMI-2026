#!/usr/bin/env python
"""PubChem depositors per structure by kind (2026-10-16; review section 33, allocation 1: split the popularity count so the
ranker learns which kind of PubChem presence marks a measured molecule, instead of one total). For every structure (the CIDs
sharing a standard InChIKey's 14-character block, as build_popularity.py), the number of distinct depositing sources in each
category:

  vend_bio  suppliers of bioactive, natural-product and reference standards (MCE, TargetMol, ChemFaces, Sigma-Aldrich, ...)
  vend      other suppliers, marketplaces and catalog aggregators (Aurora, Enamine, Molport, ZINC, ...; the default)
  lit       literature and patents (SureChEMBL, PATENTSCOPE, Google Patents, Thieme, Springer Nature, ...)
  db        curated chemical, biological, toxicological and regulatory databases (ChEBI, ChEMBL, HMDB, Wikidata, DSSTox, ...)
  screen    screening centres, research labs and companies depositing tested compounds (MLSMR, NCATS, DTP/NCI, labs, ...)
  spec      mass-spectral and metabolomics measurement sources (MoNA, MassBank, NIST, GMD, Metabolomics Workbench, ...)
  own       COCONUT's own deposit (Cheminformatics Friedrich-Schiller-University Jena)
  proxy     spectra proxies found by scripts/probes/popsplit_audit.py (54 drug / bioactive collections, PROXY)

spec, own and proxy are stored for audits, never as features: a CV class-2 answer has public spectra by construction and a
test class-2 answer by definition has none (spec, and proxy: sources that mark CV answers far more often than equally popular
structures without spectra), and own is a pool source flag (CV rules). The classification is by source name
(lists below; names matching an academic pattern fall to screen, everything else to vend) and is written to sources.tsv.

    python scripts/build_popularity_split.py [--meta data/external/pubchem_meta] [--align artifacts/pubchem_popularity/<key>]
                                             [--pairs runs/probes/popsplit_work/pairs.npy]

Output artifacts/pubchem_popularity_split/<key>/: keys.npy (sorted uint64 hashes of the InChIKey14, chem/popularity.py; when
--align's key set is identical, its keys.npy is hard-linked so a submission can reuse that dataset's keys), counts.npy (uint8
[n, 8] distinct sources per category in the order above, clipped at 255), sources.tsv (source, SIDs with a CID, category),
manifest.json. --pairs also writes the unique (structure index << 10 | source index) codes, for audits.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from build_popularity import read_pipe
from casmi import paths
from casmi.assets import write_json_atomic
from casmi.chem.popularity import hash_keys

CATEGORIES = ("vend_bio", "vend", "lit", "db", "screen", "spec", "own", "proxy")
OWN = {"Cheminformatics Friedrich-Schiller-University Jena"}
SPEC = {
    "MassBank of North America (MoNA)", "MassBank Europe", "NIST Mass Spectrometry Data Center", "NIST Chemistry WebBook",
    "Golm Metabolome Database (GMD), Max Planck Institute of Molecular Plant Physiology", "Metabolomics Workbench",
    "West Coast Metabolomics Center-UC Davis", "CCSbase", "Functional Metabolomics Lab, Radboud University",
    "Analytical Resources Core (ARC), Colorado State University (CSU)",
    "UMN Masonic Cancer Center Analytical Biochemistry Shared Resource",
    "Center for Alimentary and Metabolic Science (CAMS), UC Davis School of Medicine"}
# Spectra proxies (2026-10-16, scripts/probes/popsplit_audit.py section 2; the rule was registered before the audit): kept-
# category sources with a CV class-2 answer share > 0.02 that mark those answers more than 3 times as often as COCONUT
# structures without spectra of the same popularity -- mostly drug and bioactive collections that public libraries measured.
PROXY = {
    "AbMole Bioscience", "Abe Lab, University of Texas MD Anderson Cancer Center", "Achemtek", "Adooq BioScience",
    "Amerigo Scientific", "ApexBio Technology", "AvaChem Scientific", "BioChemPartner",
    "Biological Magnetic Resonance Data Bank (BMRB)", "Biopurify Phytochemicals", "Broad Institute",
    "C. David Weaver Laboratory, Vanderbilt University", "CSNpharm", "Center for Chemical Genomics, University of Michigan",
    "Changzhou Highassay Chemical Co., Ltd", "Chen Lab, School of Medicine, Emory University",
    "Comparative Toxicogenomics Database (CTD)", "DC Chemicals",
    "Davey Lab, Department of Microbiology, NEIDL, Boston University", "DempoChem", "DrugBank", "DrugCentral",
    "Excenen Pharmatech", "FDA Liver Toxicity Knowledge Base (LTKB)", "Functional Genomics Laboratory (NCATS/FGL)",
    "GLIDA, GPCR-Ligand Database", "Genetic Toxicology Data Bank (GENE-TOX)", "Glixx Labs Inc",
    "Gulick Lab, Department of Structural Biology, University at Buffalo",
    "Guri Giaever, Pharmaceutical Sciences, University of British Columbia", "IUPHAR/BPS Guide to PHARMACOLOGY", "KEGG",
    "LKT Laboratories, Inc. ", "MLSMR", "Milbrandt Lab, Department of Genetics, Washington University School of Medicine",
    "Milwaukee Institute for Drug Discovery", "National Center for Advancing Translational Sciences (NCATS)",
    "Novartis Institutes for BioMedical Research", "ORST SMALL MOLECULE SCREENING CENTER",
    "Prous Science Drugs of the Future", "Sanford-Burnham Center for Chemical Genomics", "SciLifeLab", "Selleck Chemicals",
    "SkySail Bioscience", "Therapeutic Target Database (TTD)", "UCLA Molecular Screening Shared Resource",
    "UCSC Chemical Screening Center", "Uchem Meditech", "University of Iowa High-Throughput Screening Core (UIHTS)",
    "Veeprho", "WikiPathways", "Xianglong Pharmaceutical Standards (XL Standards)", "chemical genetic matrix",
    "xPharm: The Comprehensive Pharmacology Reference"}
LIT = {
    "SureChEMBL", "PATENTSCOPE (WIPO)", "Google Patents", "IBM", "SCRIPDB", "Thomson Pharma", "Thieme Chemistry", "Springer Nature",
    "SpringerMaterials", "Wiley", "Beilstein Journals", "Nature Chemistry", "Nature Chemical Biology", "Nature Communications",
    "Nature Catalysis", "Nature Portfolio Journals", "Web of Science", "Prous Science Drugs of the Future", "NextBio",
    "NextMove Software", "NextMove Biologics", "NovoSeek", "Chemical Synthesis Database",
    "xPharm: The Comprehensive Pharmacology Reference", "Chemotion", "The University of Alabama Libraries",
    "Barrie Walker, BARK Information Services", "Antaki Legacy Archive"}
DB = {
    "ChemSpider", "MolGenie", "Japan Chemical Substance Dictionary (Nikkaji)", "ChEMBL", "BindingDB", "EPA DSSTox", "Wikidata",
    "PubChem Reference Collection", "NCBI Structure", "ChemIDplus", "ToxPlanet", "Human Metabolome Database (HMDB)", "ChEBI",
    "Probes & Drugs portal", "Crystallography Open Database (COD)",
    "Egon Willighagen, Department of Bioinformatics - BiGCaT, Maastricht University", "LeadScope",
    "NORMAN Suspect List Exchange", "ZeroPM - Zero Pollution of Persistent, Mobile Substances",
    "FDA Global Substance Registration System (GSRS)", "MTDP", "SLING Consortium", "OChem", "EPA Substance Registry Services",
    "EPA ToxCast", "GlyTouCan Project", "Molepedia", "LIPID MAPS", "NMRShiftDB", "Protein Data Bank in Europe (PDBe)",
    "The Natural Products Atlas", "KEGG", "Traditional Medicine Medicinal Chemistry DB", "Therapeutic Target Database (TTD)",
    "GLIDA, GPCR-Ligand Database", "BioCyc", "Tox21", "Comparative Toxicogenomics Database (CTD)",
    "IUPHAR/BPS Guide to PHARMACOLOGY", "IUPAC Digitized pKa Dataset", "DrugBank",
    "Chemical Carcinogenesis Research Information System (CCRIS)", "DrugCentral", "SMID", "Immune Epitope Database (IEDB)",
    "Genetic Toxicology Data Bank (GENE-TOX)", "PDSP", "WikiPathways", "BIDD", "Molecular Imaging Database (MOLI)",
    "Carcinogenic Potency Database (CPDB)", "UniCarbKB", "EAWAG Biocatalysis/Biodegradation Database", "BIND",
    "Biological Magnetic Resonance Data Bank (BMRB)", "FDA Liver Toxicity Knowledge Base (LTKB)",
    "AmicBase - Antimicrobial Activities", "Public Access to Neuroactive & Anticonvulsant Chemical Evaluations (PANAChE)",
    "Molecular Imaging and Contrast Agent Database (MICAD)", "PoLyInfo", "Chemical Probes Portal", "Cosmetic Ingredients Guide",
    "The Cambridge Structural Database", "Symbol Nomenclature for Glycans (SNFG) Reference Collection", "Chris Southan",
    "enviPath", "PubChem Elements", "Chembase.cn", "Moldb", "Chemchart", "NEQUIM - Chemoinformatics Group",
    "AgroIntelBioScan.com", "ChemBank", "Collaborative Drug Discovery, Inc.", "ECI Group, LCSB, University of Luxembourg",
    "Pistoia Alliance DataFAIRy Bioassay Pilot", "Isoprenoids", "FDA Controlled Substance Staff", "chemical genetic matrix",
    "ChemLabIndex", "Shanghai Institute of Organic Chemistry", "NIAID ChemDB", "MSU Solanum Trichome Project",
    "Solanum Trichome Project", "RIKEN Natural Products Depository (RIKEN NPDepo)"}
SCREEN = {
    "MLSMR", "DTP/NCI", "GlaxoSmithKline (GSK)", "SGCOxCompounds", "SGCStoCompounds", "NIH Clinical Collection", "SciLifeLab",
    "UPCMLD", "CMLD-BU", "NMMLSC", "SRMLSC", "CC_PMLSC", "McMaster CMCB", "KUMGM", "PCMD", "PENN-ABS", "UTHSCSA", "Genentech",
    "Agios Pharmaceuticals", "Kymera Therapeutics", "Ambit Biosciences", "Keith Graham, Bayer Medicinal Chemistry", "Domainex",
    "M4K Pharma", "Verge Genomics", "Boehringer Ingelheim - opnMe.com", "HUMGENEX", "SKKU-NRT", "FUSC", "Gregory J. Crowther",
    "Paul Baures", "Kerry Masterson, UC Davis", "Maxim A. Dubinnyi, IBCH RAS", "Mutabilis", "Fermalogic",
    "Quadriga BioSciences, Inc.", "Tenova Pharmaceuticals Inc", "iThemba Pharmaceuticals"}
VEND_BIO = {
    "MedChemexpress MCE", "TargetMol", "Selleck Chemicals", "ApexBio Technology", "AbMole Bioscience", "InvivoChem",
    "Adooq BioScience", "DC Chemicals", "CSNpharm", "Tocris Bioscience", "Cayman Chemical", "Santa Cruz Biotechnology, Inc.",
    "LKT Laboratories, Inc. ", "LKT Labs", "Axon Medchem", "Hello Bio", "Alomone Labs", "Biorbyt", "ChemFaces", "BioCrick",
    "Biopurify Phytochemicals", "Shanghai Tauto Biotech Co., Ltd", "Herbest Bio-Tech", "BioAustralis Fine Chemicals",
    "Planta Analytica, Inc.", "Chemodex Ltd.", "Focus Biomolecules", "eInhibitors", "AOBIOUS INC", "Glixx Labs Inc",
    "Calbiochem", "EMD Millipore", "EMD Biosciences", "Wubei-Biochem", "Xianglong Pharmaceutical Standards (XL Standards)",
    "LGC Standards", "Toref Standards", "Quality Control Solutions (QCS Standards)", "Clinivex", "Clearsynth", "Veeprho",
    "Alsachim", "Isotopes Expert ", "Sigma-Aldrich", "Biosynth", "MuseChem", "BOC Sciences", "Glentham Life Sciences Ltd.",
    "Megazyme", "Avanti Polar Lipids", "Matreya LLC", "MP Biomedicals", "Synthink Research Chemicals",
    "Expert Synthesis Solutions", "BioChemPartner", "Sinofi Ingredients", "Natureferm", "Chengdu Artis Biotech Co. Ltd.",
    "Grape King Bio", "s-abscisicacid.com", "TOKU-E Company", "AAT Bioquest", "Omicron Biochemicals, Inc.", "Isca Biochemicals",
    "Smartox Biotechnology venoms and peptides", "Latoxan", "ChemieTek"}
VEND = {   # suppliers whose names match the academic pattern
    "Vitas-M Laboratory", "Watec Laboratories", "Frinton Laboratories", "Sarchem Laboratories, Inc.",
    "Trichem Laboratories (Bombay) Pvt. Ltd.", "Syntech Labs", "ACBlock-Lab", "Irvine Chemistry Lab", "Lab CT",
    "Junyuan Petroleum Group", "Wiley Companies (formerly Organic Technologies)", "A1 BioChem Labs", "Eximed Laboratory",
    "SynQuest Laboratories", "Macsen Labs", "Spectra Group Synthetics", "SynInnova Laboratories Inc.",
    "ACO Pharm Screening Compound"}
ACADEMIC = re.compile(r"\b(Labs?|Laborator(y|ies|io|ium)|Universit\w*|Institut\w*|School|College|Department|Dept|Hospital|"
                      r"Cent(er|re)|Consortium|Facility|Screening|Program|Group|Clinic|Foundation|Initiative|Project)\b", re.I)


def source_category(name):
    """The category of a PubChem source name (CATEGORIES)."""
    for category, names in (("own", OWN), ("spec", SPEC), ("proxy", PROXY), ("lit", LIT), ("db", DB), ("screen", SCREEN),
                            ("vend_bio", VEND_BIO), ("vend", VEND)):
        if name in names:
            return category
    return "screen" if ACADEMIC.search(name) else "vend"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", default="data/external/pubchem_meta")
    parser.add_argument("--align", default="artifacts/pubchem_popularity/c1d1429c293bbf9a")
    parser.add_argument("--pairs", help="also write the unique (structure, source) codes here (int64 .npy)")
    args = parser.parse_args()
    started = time.monotonic()
    meta = Path(args.meta)
    minutes = lambda: f"{(time.monotonic() - started) / 60:.1f} min"
    sizes = {f: (meta / f).stat().st_size for f in ("CID-InChI-Key.gz", "SID-Map.gz")}
    spec = {c: sorted(s) for c, s in (("own", OWN), ("spec", SPEC), ("proxy", PROXY), ("lit", LIT), ("db", DB), ("screen", SCREEN),
                                       ("vend_bio", VEND_BIO), ("vend", VEND))}
    key = hashlib.sha256(json.dumps({"sizes": sizes, "spec": spec, "pattern": ACADEMIC.pattern, "version": 1},
                                    sort_keys=True).encode()).hexdigest()[:16]
    out = paths.repo_root() / "artifacts" / "pubchem_popularity_split" / key
    out.mkdir(parents=True, exist_ok=True)
    work = paths.repo_root() / "runs" / "probes" / "popsplit_work"
    work.mkdir(parents=True, exist_ok=True)
    print("Artifact:", out, flush=True)

    # sources: names -> integer ids (awk maps them while streaming SID-Map: SID, source, registry id, CID)
    names_file = work / "source_ids.tsv"
    command = f"zcat {meta / 'SID-Map.gz'} | mawk -F'\\t' '$4!=\"\" {{n[$2]++}} END {{for (s in n) print n[s]\"\\t\"s}}'"
    counts_by_source = pd.concat(read_pipe(command, ["n", "source"], {"n": np.int64, "source": str}))
    counts_by_source = counts_by_source.sort_values(["n", "source"], ascending=[False, True]).reset_index(drop=True)
    counts_by_source["category"] = [source_category(s) for s in counts_by_source.source]
    n_src = len(counts_by_source)
    assert n_src < 1024, n_src
    with open(names_file, "w", encoding="utf-8") as fh:
        for i, s in enumerate(counts_by_source.source):
            fh.write(f"{i}\t{s}\n")
    print(f"{n_src} sources; {minutes()}", flush=True)
    print(counts_by_source.groupby("category").n.agg(["size", "sum"]).to_string(), flush=True)

    # CID -> structure (hash of the InChIKey14), as build_popularity.py
    cids, hashes = [], []
    for chunk in read_pipe(f"zcat {meta / 'CID-InChI-Key.gz'} | mawk -F'\\t' '{{print $1\"\\t\"substr($3,1,14)}}'",
                           ["cid", "key"], {"cid": np.int64, "key": str}):
        cids.append(chunk.cid.to_numpy(np.int64))
        hashes.append(hash_keys(chunk.key.to_numpy()))
    cid = np.concatenate(cids)
    khash = np.concatenate(hashes)
    del cids, hashes
    keys, key_of_row = np.unique(khash, return_inverse=True)
    key_of_cid = np.full(int(cid.max()) + 1, -1, np.int32)
    key_of_cid[cid] = key_of_row.astype(np.int32)
    print(f"CIDs {len(cid):,}, structures {len(keys):,}; {minutes()}", flush=True)
    del cid, khash, key_of_row

    # (CID, source) rows of SID-Map -> unique (structure, source) pairs
    codes = []
    awk = (f"zcat {meta / 'SID-Map.gz'} | mawk -F'\\t' 'NR==FNR {{id[$2]=$1; next}} $4!=\"\" {{print $4\"\\t\"id[$2]}}' "
           f"{names_file} -")
    for chunk in read_pipe(awk, ["cid", "src"], {"cid": np.int64, "src": np.int64}):
        c = chunk.cid.to_numpy(np.int64)
        ok = (c >= 0) & (c < len(key_of_cid))
        k = key_of_cid[c[ok]]
        hit = k >= 0
        codes.append(np.unique((k[hit].astype(np.int64) << 10) | chunk.src.to_numpy(np.int64)[ok][hit]))
        print(f"  SID rows: chunks {len(codes)}; {minutes()}", flush=True)
    code = np.unique(np.concatenate(codes))
    del codes, key_of_cid
    print(f"(structure, source) pairs {len(code):,}; {minutes()}", flush=True)
    if args.pairs:
        np.save(args.pairs, code)

    cat_of_src = np.array([CATEGORIES.index(c) for c in counts_by_source.category], np.int64)
    flat = (code >> 10) * len(CATEGORIES) + cat_of_src[code & 1023]
    counts = np.bincount(flat, minlength=len(keys) * len(CATEGORIES)).reshape(len(keys), len(CATEGORIES))
    counts = np.minimum(counts, 255).astype(np.uint8)
    del flat, code

    aligned = None
    align_keys = Path(args.align) / "keys.npy"
    if align_keys.exists():
        other = np.load(align_keys, mmap_mode="r")
        if len(other) == len(keys) and np.array_equal(np.asarray(other), keys):
            aligned = str(Path(args.align))
    if (out / "keys.npy").exists():
        (out / "keys.npy").unlink()
    if aligned:
        os.link(align_keys, out / "keys.npy")
    else:
        np.save(out / "keys.npy", keys)
    np.save(out / "counts.npy", counts)
    counts_by_source[["source", "n", "category"]].to_csv(out / "sources.tsv", sep="\t", index=False)
    stats = {"structures": int(len(keys)), "sources": n_src,
             "share_ge1": {c: round(float((counts[:, j] > 0).mean()), 4) for j, c in enumerate(CATEGORIES)}}
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": key, "inputs": sizes, "columns": list(CATEGORIES),
                                              "aligned_keys": aligned, "stats": stats, "minutes": round((time.monotonic() - started) / 60, 1)})
    print(json.dumps(stats), "aligned:", aligned, minutes(), flush=True)


if __name__ == "__main__":
    main()
