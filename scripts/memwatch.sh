#!/bin/zsh
# Live memory view while a big model loads/runs: wired (locked: GPU weights + kernel), free, compressed, swap,
# and the biggest snug process. Every 2 s; also appended to LOG (default runs/.exp/memwatch.log). Ctrl-C stops.
cd "$(dirname "$0")/.."
LOG=${LOG:-runs/.exp/memwatch.log}
PG=$(pagesize)
printf "%-8s  %13s  %9s  %12s  %10s  %12s\n" time "wired (GB)" "free" "compressed" "swap used" "snug RSS"
while true; do
  v=$(vm_stat)
  f=$(print -r -- "$v" | awk '/Pages free/{gsub(/\./,"",$3); print $3}')
  w=$(print -r -- "$v" | awk '/Pages wired down/{gsub(/\./,"",$4); print $4}')
  c=$(print -r -- "$v" | awk '/occupied by compressor/{gsub(/\./,"",$5); print $5}')
  sw=$(sysctl -n vm.swapusage | awk '{print $6}')
  r=$(ps -axo rss,command | awk '/[l]bmac (chat|bench|eval)/{if ($1>m) m=$1} END{printf "%.1f GB", m/1048576}')
  line=$(printf "%-8s  %13.1f  %9.1f  %12.1f  %10s  %12s" "$(date +%H:%M:%S)" $((w*PG/1e9)) $((f*PG/1e9)) $((c*PG/1e9)) "$sw" "$r")
  print -r -- "$line"
  print -r -- "$line" >> "$LOG"
  sleep 2
done
