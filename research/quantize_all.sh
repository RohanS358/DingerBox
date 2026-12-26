#!/bin/bash
# Build every GGUF used in the clean-model study. Finished files are skipped; partial ones never get the final name.
S=$SF_WORK; B=$S/llama.cpp/build/bin; G=$S/gguf; TH=${TH:-14}
im(){ [ -f $G/$1.imatrix.gguf ] || { $B/llama-imatrix -m $G/$1-full.gguf -f $S/calib.txt -o $G/tmp-$1.im.gguf -c 512 --chunks 40 -t $TH --no-ppl > $S/log/im-$1.log 2>&1 && mv $G/tmp-$1.im.gguf $G/$1.imatrix.gguf; echo "im $1 $?"; }; }
q(){ local m=$1 pre=$2; shift 2; local o=""; [ -n "$pre" ] && o="--imatrix $G/$m.imatrix.gguf"
  for t in "$@"; do f=$G/$m-$pre$t.gguf; [ -f $f ] || { $B/llama-quantize --max-buffer-size 1024 $o $G/$m-full.gguf $G/tmp-$m-$pre$t.gguf $t $TH > $S/log/q-$m-$pre$t.log 2>&1 && mv $G/tmp-$m-$pre$t.gguf $f || echo "FAIL $m $pre$t"; }; done; echo "q $m $pre done"; }
for m in granite ft06 q06 q17; do q $m "" Q8_0 Q6_K Q5_K_M Q4_K_M Q4_0 Q3_K_M Q2_K; done
for m in granite q06 ft06 q17; do im $m; q $m im- Q6_K Q5_K_M Q4_K_M Q4_0 IQ4_XS Q3_K_M IQ3_M Q2_K; done; echo ALLDONE
