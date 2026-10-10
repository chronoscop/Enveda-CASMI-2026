#!/bin/bash
# Per-CID counts of PubChem depositions (SIDs), filtered synonyms and PubMed links, for the CIDs in cids.txt.
S=${1:-runs/probes/pubchem_meta_counts}   # holds cids.txt (one CID per line); counts are written next to it
M=$(pwd)/data/external/pubchem_meta
cd "$S" || exit 1
count() {   # $1 = gz file, $2 = output
  zcat "$M/$1" | mawk -F'\t' 'NR==FNR{w[$1]=1; next} ($1 in w){c[$1]++} END{for(k in c) print k "\t" c[k]}' cids.txt - > "$2"
}
count CID-SID.gz n_sid.tsv &
count CID-Synonym-filtered.gz n_syn.tsv &
count CID-PMID.gz n_pmid.tsv &
wait
echo done > meta_counts.done
