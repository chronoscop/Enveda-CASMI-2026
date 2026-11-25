#!/usr/bin/env bash
# Download the PubChem files our PubChem assets are built from into dated directories, resumable, with md5 checks against
# PubChem's .md5 sidecars and a lineage record per file (download_<name>.json: URL, Last-Modified, UTC times, bytes, md5, SHA256).
#
#   bash scripts/download_pubchem.sh [YYYYMMDD]   # -> data/external/pubchem_<date>/, data/external/pubchem_meta_<date>/
#
# Mass index (scripts/build_assets.py pubchem): Compound/Extras/CID-Mass.gz, CID-SMILES.gz.
# Popularity (build_popularity.py, build_index_popularity.py, build_popularity_split.py): Compound/Extras/CID-InChI-Key.gz,
# CID-SID.gz, CID-Synonym-filtered.gz, CID-PMID.gz; Substance/Extras/SID-Map.gz.
set -uo pipefail
DATE=${1:-$(date -u +%Y%m%d)}
ROOT=${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
BASE=https://ftp.ncbi.nlm.nih.gov/pubchem
MASS_DIR=$ROOT/data/external/pubchem_$DATE
META_DIR=$ROOT/data/external/pubchem_meta_$DATE

fetch() {   # <path under BASE> <directory>
    local url=$BASE/$1 dir=$2 name
    name=$(basename "$1")
    mkdir -p "$dir"
    if [ -f "$dir/download_$name.json" ]; then echo "done already: $name"; return 0; fi
    curl -sSf --retry 5 -o "$dir/$name.md5" "$url.md5" || rm -f "$dir/$name.md5"
    local modified start end md5 md5_server sha try
    modified=$(curl -sSI "$url" | grep -i '^last-modified:' | cut -d' ' -f2- | tr -d '\r')
    for try in 1 2; do
        start=$(date -u +%FT%TZ)
        curl -sSf --retry 10 --retry-delay 30 -C - -o "$dir/$name" "$url" || { sleep 60; curl -sSf --retry 10 -C - -o "$dir/$name" "$url"; }
        end=$(date -u +%FT%TZ)
        md5=$(md5sum "$dir/$name" | cut -d' ' -f1)
        md5_server=$( [ -f "$dir/$name.md5" ] && cut -d' ' -f1 "$dir/$name.md5" || echo "")
        if [ -z "$md5_server" ] || [ "$md5" = "$md5_server" ]; then break; fi
        echo "md5 mismatch for $name (try $try): $md5 != $md5_server; downloading again" >&2
        rm -f "$dir/$name"
        curl -sSf --retry 5 -o "$dir/$name.md5" "$url.md5"
        modified=$(curl -sSI "$url" | grep -i '^last-modified:' | cut -d' ' -f2- | tr -d '\r')
    done
    if [ -n "$md5_server" ] && [ "$md5" != "$md5_server" ]; then echo "FAILED md5: $name" >&2; return 1; fi
    sha=$(sha256sum "$dir/$name" | cut -d' ' -f1)
    echo "$sha  $name" > "$dir/$name.sha256"
    printf '{"url": "%s", "last_modified": "%s", "downloaded_utc_start": "%s", "downloaded_utc_end": "%s", "bytes": %s, "md5_server": "%s", "md5": "%s", "sha256": "%s"}\n' \
        "$url" "$modified" "$start" "$end" "$(stat -c %s "$dir/$name")" "$md5_server" "$md5" "$sha" > "$dir/download_$name.json"
    echo "ok: $name $(stat -c %s "$dir/$name") bytes, md5 $md5"
}

status=0
fetch Compound/Extras/CID-Mass.gz "$MASS_DIR" & p1=$!
fetch Compound/Extras/CID-SMILES.gz "$MASS_DIR" & p2=$!
fetch Compound/Extras/CID-InChI-Key.gz "$META_DIR" & p3=$!
fetch Substance/Extras/SID-Map.gz "$META_DIR" & p4=$!
for p in $p1 $p2 $p3 $p4; do wait $p || status=1; done
fetch Compound/Extras/CID-SID.gz "$META_DIR" & p5=$!
fetch Compound/Extras/CID-Synonym-filtered.gz "$META_DIR" & p6=$!
fetch Compound/Extras/CID-PMID.gz "$META_DIR" & p7=$!
for p in $p5 $p6 $p7; do wait $p || status=1; done
echo "exit status $status"
exit $status
