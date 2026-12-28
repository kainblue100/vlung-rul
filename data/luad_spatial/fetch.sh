#!/bin/bash
U=(
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9946nnn/GSM9946386/suppl/GSM9946386_LUAD-SMC-103_filtered_feature_bc_matrix.h5
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9946nnn/GSM9946386/suppl/GSM9946386_LUAD-SMC-103_spatial.tar.gz
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10192nnn/GSM10192475/suppl/GSM10192475_LUAD_UHC_24_filtered_feature_bc_matrix.h5
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10192nnn/GSM10192475/suppl/GSM10192475_LUAD_UHC_24_spatial.tar.gz
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9946nnn/GSM9946387/suppl/GSM9946387_LUAD-LN1_filtered_feature_bc_matrix.h5
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9946nnn/GSM9946387/suppl/GSM9946387_LUAD-LN1_spatial.tar.gz
)
for u in "${U[@]}"; do
  f=$(basename "$u")
  [ -s "$f" ] && [ $(stat -c%s "$f") -gt 100000 ] && { echo "已有 $f"; continue; }
  echo "[$(date +%H:%M:%S)] 取 $f"
  curl -sSL --retry 5 --retry-delay 15 -C - -o "$f" "$u"
  echo "  $(stat -c%s $f 2>/dev/null) bytes  $(file -b $f|cut -c1-28)"
  sleep 2
done
echo "DONE $(date +%H:%M:%S)"
