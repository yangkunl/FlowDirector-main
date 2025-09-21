#!/bin/bash

# ==============================================================================
# Configuration - 您可以在这里修改固定参数
# ==============================================================================
# 固定的 Python 脚本参数
TASK="t2v-1.3B"
SIZE="512*512"
BASE_SEED=42
CKPT_DIR="/data1/ykl/.cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B/snapshots/37ec512624d61f7aa208f7ea8140a131f93afc9a"
SAMPLE_SOLVER="unipc"
SAMPLE_GUIDE_SCALE=3.5
TAR_GUIDE_SCALE=7.5
SAMPLE_SHIFT=12
SAMPLE_STEPS=50
N_MAX=33
N_MIN=0
N_AVG=4
WORSE_AVG=2
OMEGA=2.75
WINDOW_SIZE=11
DECAY_FACTOR=0.25
FRAME_NUM=21

# 输入和输出设置
CONFIG_FILE="/data1/ykl/V2VBench/config.yaml"
export CUDA_VISIBLE_DEVICES=9  # 使用的 GPU ID
# ==============================================================================
# 脚本主逻辑 - 一般无需修改
# ==============================================================================

# 检查 yq 是否安装
if ! command -v yq &> /dev/null
then
    echo "错误: yq 未安装。请先运行 'pip install yq' 来安装它。"
    exit 1
fi

# 获取视频总数
num_videos=$(yq -r '.data | length' "$CONFIG_FILE")

# 遍历每个视频块
for (( i=0; i<$num_videos; i++ )); do
    # 提取公共信息
    video_id=$(yq -r ".data[$i].video_id" "$CONFIG_FILE")
    source_prompt=$(yq -r ".data[$i].prompt" "$CONFIG_FILE")
    source_video_path="/data1/ykl/V2VBench/videos/${video_id}.mp4"

    # 检查视频文件是否存在
    if [ ! -f "$source_video_path" ]; then
        echo "警告: 视频文件未找到，跳过: $source_video_path"
        continue
    fi
    
    echo "处理视频: $video_id"

    # 获取当前视频的编辑任务数量
    num_edits=$(yq -r ".data[$i].edit | length" "$CONFIG_FILE")

    # 遍历每个编辑任务
    for (( j=0; j<$num_edits; j++ )); do
        # 提取编辑任务的特定信息
        target_prompt=$(yq -r ".data[$i].edit[$j].prompt" "$CONFIG_FILE")
        source_words=$(yq -r ".data[$i].edit[$j].src_words" "$CONFIG_FILE")
        target_words=$(yq -r ".data[$i].edit[$j].tgt_words" "$CONFIG_FILE")
        edit_type=$(yq -r ".data[$i].edit[$j].type" "$CONFIG_FILE" | tr -c '[:alnum:]' '_') # 清理type以用作文件名


        echo "  -> 开始编辑任务 #${j} (类型: $edit_type)"
        echo "     输出文件: $output_path"
        
        # 构建并执行命令
        # 注意: 我为您的脚本增加了一个 --output_path 参数来指定输出路径
        # 如果您的 edit.py 脚本使用不同的参数名(例如 --output), 请修改下方对应部分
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
          
        echo "  -> 编辑任务 #${j} 完成."
        echo "---------------------------------"
    done
done

echo "所有任务已完成！"