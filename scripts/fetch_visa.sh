#!/bin/bash
# 并行分片下载 VisA 官方归档
# 背景：单 TCP 连接对该 S3 端点实测仅约 14 KiB/s（丢包导致的拥塞窗口塌陷），
#       48 路并行实测约 327 KiB/s，故用多连接分片。
# 归档无官方校验和，用 总字节数 + tar 完整可读 + 各子集张数 三项核对。
set -u

URL="https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
TOTAL=1929840640
NCHUNK=${NCHUNK:-192}
PAR=${PAR:-64}
OUT_DIR=${OUT_DIR:-"$(cd "$(dirname "$0")/.." && pwd)/数据/VisA"}
PARTS="$OUT_DIR/parts"
FINAL="$OUT_DIR/VisA_20220922.tar.complete"
JOBSF="$PARTS/.jobs"

mkdir -p "$PARTS"
CHUNK=$(( (TOTAL + NCHUNK - 1) / NCHUNK ))
echo "[$(date '+%H:%M:%S')] start: $NCHUNK chunks x ~$(( CHUNK / 1048576 )) MiB, PAR=$PAR, total=$TOTAL"

fetch_chunk() {
  local idx=$1
  local s=$(( idx * CHUNK ))
  local e=$(( s + CHUNK - 1 ))
  [ "$e" -ge "$TOTAL" ] && e=$(( TOTAL - 1 ))
  local want=$(( e - s + 1 ))
  local f tries have now
  f=$(printf "%s/part_%05d" "$PARTS" "$idx")

  tries=0
  while :; do
    have=$(stat -f%z "$f" 2>/dev/null || echo 0)
    [ "$have" -ge "$want" ] && break
    if [ "$have" -gt "$want" ]; then
      head -c "$want" "$f" > "$f.clamp" && mv "$f.clamp" "$f"
      break
    fi
    tries=$(( tries + 1 ))
    if [ "$tries" -gt 400 ]; then
      echo "GIVEUP chunk=$idx have=$have want=$want" >&2
      return 1
    fi
    curl -4 -s --max-time 600 --connect-timeout 20 \
      -r "$(( s + have ))-$e" "$URL" >> "$f"
    now=$(stat -f%z "$f" 2>/dev/null || echo 0)
    [ "$now" -le "$have" ] && sleep 3
  done
  have=$(stat -f%z "$f" 2>/dev/null || echo 0)
  if [ "$have" -ne "$want" ]; then
    echo "BADSIZE chunk=$idx have=$have want=$want" >&2
    return 1
  fi
  return 0
}

for i in $(seq 0 $(( NCHUNK - 1 ))); do
  fetch_chunk "$i" &
  jobs -r > "$JOBSF"
  while [ "$(awk 'END{print NR+0}' "$JOBSF")" -ge "$PAR" ]; do
    sleep 2
    jobs -r > "$JOBSF"
  done
done
wait
jobs -r > "$JOBSF"

echo "[$(date '+%H:%M:%S')] chunks finished; parts=$(ls "$PARTS"/part_* 2>/dev/null | wc -l)"

: > "$FINAL"
for i in $(seq 0 $(( NCHUNK - 1 ))); do
  f=$(printf "%s/part_%05d" "$PARTS" "$i")
  if [ ! -f "$f" ]; then echo "MISSING $f" >&2; exit 1; fi
  cat "$f" >> "$FINAL"
done

GOT=$(stat -f%z "$FINAL" 2>/dev/null || echo 0)
echo "[$(date '+%H:%M:%S')] assembled size=$GOT expected=$TOTAL"
if [ "$GOT" -ne "$TOTAL" ]; then
  echo "SIZE MISMATCH — 不要使用该文件" >&2
  exit 1
fi

echo "[$(date '+%H:%M:%S')] tar listing check"
tar -tf "$FINAL" > "$PARTS/members.txt" 2>"$PARTS/tar_errors.txt"
echo "members=$(wc -l < "$PARTS/members.txt" | tr -d ' ') tar_stderr_lines=$(wc -l < "$PARTS/tar_errors.txt" | tr -d ' ')"
for s in candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum; do
  printf '  %-12s images=%s\n' "$s" "$(grep -c "/$s/Data/Images/" "$PARTS/members.txt" | tr -d ' ')"
done
echo "[$(date "+%H:%M:%S")] DONE"
