#!/bin/bash
python3 -c "import json;[print(i,c) for i,c in json.load(open('ids.json'))]" | while read id code; do
  f="rm_${code}.html"
  [ -s "$f" ] && continue
  curl -s -m 30 "https://europe.iza-structure.org/IZA-SC/material_rm.php?ID=${id}" -o "$f"
  sleep 0.4
done
echo DONE
