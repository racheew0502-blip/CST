#!/usr/bin/env bash
# 无参数只盘点文件头和候选目录。全量任务需要显式指定 extract。
set -euo pipefail
case "${1:-scan}" in
    scan|trial|extract|coverage|resume|scan3|trial3|extract3|compare3)
        if [[ $# -eq 0 ]]; then set -- scan; fi
        exec /bin/bash "$(dirname -- "$0")/run.sh" "$@";;
    *) echo '用法：bash start.sh [scan|trial|extract|coverage|resume|scan3|trial3|extract3|compare3] [local|slurm]' >&2; exit 2;;
esac
