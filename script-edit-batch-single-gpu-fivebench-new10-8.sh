#!/bin/bash

# ==============================================================================
# Configuration - 您可以在这里修改固定参数和路径
# ==============================================================================
# --- 模型和采样器参数 (从您之前的脚本继承) ---
TASK="t2v-1.3B"
SIZE=832*480 # 注意：根据新数据集的视频分辨率，您可能需要调整此项
BASE_SEED=42
CKPT_DIR="/data1/ykl/.cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B/snapshots/37ec512624d61f7aa208f7ea8140a131f93afc9a"
SAMPLE_SOLVER="unipc"
SAMPLE_GUIDE_SCALE=3.5
TAR_GUIDE_SCALE=7.5
SAMPLE_SHIFT=12
SAMPLE_STEPS=50
N_MAX=38
N_MIN=0
N_AVG=4
WORSE_AVG=2
OMEGA=2.75
WINDOW_SIZE=11
DECAY_FACTOR=0.25
FRAME_NUM=41 # 注意：根据新数据集的视频帧数，您可能需要调整此项

# --- 数据集、输出和环境设置 ---
DATA_ROOT="/data1/ykl/fivebench"
PROMPT_DIR="${DATA_ROOT}/edit_prompt"
VIDEO_DIR="${DATA_ROOT}/videos"
LOGS_DIR="./logs" # 新增：日志文件存放目录

export CUDA_VISIBLE_DEVICES=8 # 使用的 GPU ID

# ==============================================================================
# 脚本主逻辑 - 一般无需修改
# ==============================================================================

# --- 日志设置 ---
# 1. 创建日志目录（如果不存在）
mkdir -p "$LOGS_DIR"
# 2. 生成带时间戳的日志文件名
TIMESTAMP=$(date +'%Y-%m-%d_%H-%M-%S')
LOG_FILE="${LOGS_DIR}/run_${TIMESTAMP}.log"

# 3. 使用 { ... } 2>&1 | tee "$LOG_FILE" 的方式包裹主逻辑
# 这会将大括号内所有命令的标准输出(stdout)和标准错误(stderr)都通过管道传给 tee 命令
# tee 命令会将其接收到的内容一份输出到终端，另一份写入到指定的 LOG_FILE 文件中
{
    echo "脚本启动，所有输出将被记录到: $LOG_FILE"
    echo "您可以实时查看终端输出，日志会同步保存。"

    # 检查 jq 是否安装
    if ! command -v jq &> /dev/null
    then
        echo "错误: jq 未安装。请先安装它。"
        echo "例如: 'sudo apt-get install jq' 或 'conda install jq'"
        exit 1
    fi

    # 遍历 edit_prompt 目录下的所有 JSON 文件
    for json_file in "$PROMPT_DIR"/*.json; do
        echo "========================================================"
        echo "正在处理配置文件: $(basename "$json_file")"
        echo "========================================================"

        # 使用 jq 读取 JSON 文件中的每个对象
        jq -c '.[]' "$json_file" | while read -r item; do
            # 从当前 JSON 对象中提取信息
            video_name=$(echo "$item" | jq -r '.video_name')
            source_prompt=$(echo "$item" | jq -r '.source_prompt')
            target_prompt=$(echo "$item" | jq -r '.target_prompt')
            source_words=$(echo "$item" | jq -r '.source_object')
            target_words=$(echo "$item" | jq -r '.target_object')
            
            source_video_path="${VIDEO_DIR}/${video_name}.mp4"

            # 检查视频文件是否存在
            if [ ! -f "$source_video_path" ]; then
                echo "警告: 视频文件未找到，跳过: $source_video_path"
                continue
            fi
            
            echo "---------------------------------"
            echo "处理视频: ${video_name}.mp4"
            
            # 构建并执行命令
            python edit.py \
                --task "$TASK" \
                --size "$SIZE" \
                --base_seed "$BASE_SEED" \
                --ckpt_dir "$CKPT_DIR" \
                --sample_solver "$SAMPLE_SOLVER" \
                --source_video_path "$source_video_path" \
                --source_prompt "$source_prompt" \
                --source_words "$source_words" \
                --prompt "$target_prompt" \
                --target_words "$target_words" \
                --sample_guide_scale "$SAMPLE_GUIDE_SCALE" \
                --tar_guide_scale "$TAR_GUIDE_SCALE" \
                --sample_shift "$SAMPLE_SHIFT" \
                --sample_steps "$SAMPLE_STEPS" \
                --n_max "$N_MAX" \
                --n_min "$N_MIN" \
                --n_avg "$N_AVG" \
                --worse_avg "$WORSE_AVG" \
                --omega "$OMEGA" \
                --window_size "$WINDOW_SIZE" \
                --decay_factor "$DECAY_FACTOR" \
                --frame_num "$FRAME_NUM" \
                --exp_name "fivebench_new_mask" \
                --function "reconst_edit" \
            
            echo "视频 ${video_name}.mp4 的编辑任务完成."
            
        done
    done

    echo "========================================================"
    echo "所有任务已完成！"
    echo "完整日志已保存至: $LOG_FILE"

} 2>&1 | tee "$LOG_FILE"