#!/bin/bash
I=/home/claude/KTTSP_Arlinda/problems/medium.kttsp
S="sx_m.json,sx_h.json samp_a.json samp_b.json samp_c.json samp_near.json samp_m.json"
for st in "$@"; do
  b=ms_$(basename $st .json)
  python3 bsdp.py $I $st ${b}_d0.json 5 > $b.log 2>&1
  timeout 1500 python3 phasetsp2.py $I ${b}_d0.json ${b}_px.json 5e6 3 $S >> $b.log 2>&1
  for o in 0 1; do s=${b}_px_opt$o; [ -f $s.json ] || continue
    timeout 1800 python3 segtsp2.py $I $s.json ${s}_s.json 20 12 >> $b.log 2>&1
    [ -f ${s}_s.json ] || cp $s.json ${s}_s.json
    python3 bsdp.py $I ${s}_s.json ${s}_d.json 5 >> $b.log 2>&1
    echo "$b opt$o $(python3 -c "import json;print([round(json.load(open(f))['f'],3) for f in ['${b}_d0.json','$s.json','${s}_s.json','${s}_d.json']])")" >> mstart.sum
  done
done
