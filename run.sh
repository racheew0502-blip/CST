#!/usr/bin/env bash
# 运行入口。原始影像只读，配置仅在 config 下，运行环境与结果和源码分离。
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
base="$(pwd -P)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
unset PYTHONPATH PYTHONHOME
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "请在 VS Code Remote-SSH 的 Linux x86_64 工作站中打开项目。" >&2; exit 2
fi
action="${1:-help}"
if [[ "$action" == help || "$action" == --help ]]; then
    echo 'bash run.sh xfm [release|source|git]'
    echo 'bash run.sh xfm-bg | xfm-status | xfm-stop'
    echo 'bash run.sh prepare <旧版目录> <模板环境> <分析环境> [上游图谱目录]'
    echo 'bash run.sh setup | test | scan | trial | extract | coverage | status | stop | resume [local|slurm]'
    echo 'bash run.sh spaces <组 A 来源空间> <组 B 2 mm 来源空间>'
    echo 'bash run.sh scan3 | trial3 | extract3 | compare3 [local|slurm]'
    echo 'bash run.sh spaces3 <组 B 3 mm 来源空间>'
    exit 0
fi
case "$action" in
  xfm-bg|xfm-status|xfm-stop)
    [[ $# -eq 1 ]] || { echo "用法：bash run.sh $action"; exit 2; }
    # 单独管理下载。构建模板前即可使用系统 Python，不依赖分析环境。
    manager=(python3 -IB "$base/scripts/jobs.py")
    control=(--state "$base/runs/state" --job xfm)
    if [[ "$action" == xfm-bg ]]; then
        export GIT_TERMINAL_PROMPT=0
        export GIT_HTTP_LOW_SPEED_LIMIT=128 GIT_HTTP_LOW_SPEED_TIME=300
        "${manager[@]}" start "${control[@]}" --backend local -- \
            python3 -IBu "$base/scripts/prepare.py" xfm git --wait
        echo "已提交后台下载。查看状态：bash run.sh xfm-status"
        exit 0
    fi
    exec "${manager[@]}" "${action#xfm-}" "${control[@]}";;
esac
if [[ "$action" == xfm || "$action" == prepare ]]; then
    # 下载和准备均须显式调用，不在计算任务中联网。
    exec python3 -IB "$base/scripts/prepare.py" "$@"
fi
if [[ "$action" == spaces ]]; then
    [[ $# -eq 3 ]] || { echo '请分别选择 组 A 和 组 B 的空间版本。' >&2; exit 2; }
elif [[ "$action" == spaces3 ]]; then
    [[ $# -eq 2 ]] || { echo '请单独选择 组 B 3 mm 批次的空间版本。' >&2; exit 2; }
elif [[ $# -gt 2 || (${2:-local} != local && ${2:-local} != slurm) ]]; then
    echo '运行方式仅支持 local 或 slurm。' >&2; exit 2
fi
mkdir -p runs
py="$base/offline/runtime/bin/python3"
if [[ -f config/python.local ]]; then
    py="$(<config/python.local)"
    if [[ "$py" != /* || ! -x "$py" || ! -f "$py" ]]; then
        echo '请核对 config/python.local 中的解释器绝对路径。' >&2
        exit 3
    fi
fi
ref="$base/offline/hcpa.npz"
config_name=imaging
run_root="$base/runs"
manager=("$py" -IB "$base/scripts/jobs.py")
control=(--state "$base/runs/state" --job pipeline)
export CST_REFERENCE="$ref"
# 已安装后即使参考文件受损，也允许查看状态和停止任务。
if [[ "$action" == stop || "$action" == status ]]; then
    [[ -x "$py" ]] || { echo '尚未安装离线运行环境，请先运行任务 00。' >&2; exit 3; }
    exec "${manager[@]}" "$action" "${control[@]}"
fi
if [[ -f config/python.local ]]; then
    # 已有环境模式用固定的数组摘要复核本机生成的参考文件。
    "$py" -IB scripts/prepare.py verify
else
    if [[ ! -s offline/SHA256SUMS || ! -f "$ref" || ! -s offline/runtime.tar.gz ]]; then
        echo '请准备完整 offline/，或按已有环境方式执行 bash run.sh prepare <旧版目录>。' >&2
        exit 2
    fi
    # 逐项校验离线包，清单必须包含运行时和标准参考。附带的其他参考一并校验。
    (
        cd offline
        for file in runtime.tar.gz hcpa.npz; do
            awk -v file="$file" '$2==file || $2=="./"file || $2=="*"file {found=1} END{exit !found}' SHA256SUMS ||
                { echo "离线校验清单缺少 $file" >&2; exit 2; }
        done
        sha256sum --strict -c SHA256SUMS
    )
    if [[ ! -x "$py" ]]; then
        (
            flock -n 9 || { echo '有其他窗口正在准备运行环境，请稍后重试。'; exit 2; }
            cd offline
            if [[ ! -x "$py" ]]; then
                tmp="$(mktemp -d .install-XXXXXXXX)"
                tar -xzf runtime.tar.gz -C "$tmp"
                "$tmp/runtime/bin/python3" -IB -c 'import numpy, scipy, nibabel, PIL'
                mv -T "$tmp/runtime" runtime
                rmdir "$tmp"
            fi
        ) 9>offline/.install.lock
    fi
fi
case "$action" in
    scan3|spaces3|trial3|extract3)
        config_name="$("$py" -IB scripts/configure.py alternate-name)"
        run_root="$base/runs/${config_name%_3mm}-3mm";;
esac
config="$base/config/$config_name.json"
if [[ ! -f "$config" && "$action" != resume && "$action" != coverage && "$action" != compare3 ]]; then
    cp -n -- "config/$config_name.example.json" "$config"
    echo "已从示例创建 config/$config_name.json，请核对输入路径、文件规则和 thresholds_ml。"
fi
backend="${2:-local}"
case "$action" in
  setup)
    "$py" -IB -c 'import platform,numpy,scipy,nibabel,PIL;print("运行环境正常",platform.python_version(),platform.machine())'
    echo '请按顺序运行自检和影像盘点。';;
  test)
    "$py" -IB -m unittest discover -s tests -v;;
  resume)
    if [[ $# -ge 2 ]]; then control+=(--backend "$backend"); fi
    "${manager[@]}" resume "${control[@]}";;
  spaces)
    # 提交和配置共用锁，防止在后台作业读取输入时切换来源空间。
    "${manager[@]}" configure "${control[@]}" -- "$py" -IB "$base/scripts/configure.py" set-space "$2" "$3";;
  spaces3)
    "${manager[@]}" configure "${control[@]}" -- "$py" -IB "$base/scripts/configure.py" set-space3 "$2";;
  scan|trial|extract|scan3|trial3|extract3|coverage|compare3)
    stamp="$(date -u +%Y%m%d-%H%M%S-%N)"
    # 3 mm 整批使用独立输出目录，比较报告仍写入主 runs/ 下的新目录。
    mode="${action%3}"
    out="$run_root/$mode-$stamp"
    if [[ "$action" == coverage || "$action" == compare3 ]]; then
        input="$("$py" -IB scripts/configure.py coverage-input)"
        if [[ "${input%/*}" != "$base/runs" || ! "${input##*/}" =~ ^extract-[0-9]{8}-[0-9]{6}-[0-9]{9}$ || ! -d "$input" ]]; then
            echo '找不到最新的完整全量提取。请先核对任务 05 的输出。' >&2; exit 2
        fi
        args=("$base/scripts/coverage_summary.py" --inputs "$input")
        if [[ "$action" == compare3 ]]; then
            alternative="$("$py" -IB scripts/configure.py coverage-input3)"
            args+=(--alternative "$alternative")
        fi
        args+=(--out "$out")
    else
        "$py" -IB scripts/configure.py "$action"
        args=("$base/scripts/imaging.py" "$mode" --config "$config" --reference "$ref" --out "$out")
        if [[ "$config_name" == *_3mm ]]; then args+=(--batch-3mm); fi
    fi
    "${manager[@]}" start "${control[@]}" --backend "$backend" -- "$py" -IBu "${args[@]}"
    echo "本次输出 $out"
    echo '提交后用查看状态检查后台进度，成功退出后再核对各队列人数。';;
  *) echo "未知操作 $action" >&2; exit 2;;
esac
