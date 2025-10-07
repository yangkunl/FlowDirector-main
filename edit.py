# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
from datetime import datetime
import logging
import os
import sys
import imageio
import warnings
import json
from pathlib import Path

warnings.filterwarnings('ignore')

import torch, random
import torch.distributed as dist
import torchvision
from PIL import Image

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
from wan.utils.utils import cache_video, cache_image, str2bool

EXAMPLE_PROMPT = {
    "t2v-1.3B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "t2v-14B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "t2i-14B": {
        "prompt": "一个朴素端庄的美人",
    },
    "i2v-14B": {
        "prompt":
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        "image":
            "examples/i2v_input.JPG",
    },
}


def _validate_args(args):
    # Basic check
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    assert args.task in WAN_CONFIGS, f"Unsupport task: {args.task}"
    assert args.task in EXAMPLE_PROMPT, f"Unsupport task: {args.task}"

    # The default sampling steps are 40 for image-to-video tasks and 50 for text-to-video tasks.
    if args.sample_steps is None:
        args.sample_steps = 40 if "i2v" in args.task else 50

    if args.sample_shift is None:
        args.sample_shift = 5.0
        if "i2v" in args.task and args.size in ["832*480", "480*832"]:
            args.sample_shift = 3.0

    # The default number of frames are 1 for text-to-image tasks and 81 for other tasks.
    if args.frame_num is None:
        args.frame_num = 1 if "t2i" in args.task else 81

    # T2I frame_num check
    if "t2i" in args.task:
        assert args.frame_num == 1, f"Unsupport frame_num {args.frame_num} for task {args.task}"

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(
        0, sys.maxsize)
    # Size check
    assert args.size in SUPPORTED_SIZES[
        args.
        task], f"Unsupport size {args.size} for task {args.task}, supported sizes are: {', '.join(SUPPORTED_SIZES[args.task])}"


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a image or video from a text prompt or image using Wan"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="t2v-14B",
        choices=list(WAN_CONFIGS.keys()),
        help="The task to run.")
    parser.add_argument(
        "--size",
        type=str,
        default="1280*720",
        choices=list(SIZE_CONFIGS.keys()),
        help="The area (width*height) of the generated video. For the I2V task, the aspect ratio of the output video will follow that of the input image."
    )
    parser.add_argument(
        "--frame_num",
        type=int,
        default=None,
        help="How many frames to sample from a image or video. The number should be 4n+1"
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="The path to the checkpoint directory.")
    parser.add_argument(
        "--offload_model",
        type=str2bool,
        default=None,
        help="Whether to offload the model to CPU after each model forward, reducing GPU memory usage."
    )
    parser.add_argument(
        "--ulysses_size",
        type=int,
        default=1,
        help="The size of the ulysses parallelism in DiT.")
    parser.add_argument(
        "--ring_size",
        type=int,
        default=1,
        help="The size of the ring attention parallelism in DiT.")
    parser.add_argument(
        "--t5_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for T5.")
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        default=False,
        help="Whether to place T5 model on CPU.")
    parser.add_argument(
        "--dit_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for DiT.")
    parser.add_argument(
        "--save_file",
        type=str,
        default=None,
        help="The file to save the generated image or video to.")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="The prompt to generate the image or video from.")
    parser.add_argument(
        "--use_prompt_extend",
        action="store_true",
        default=False,
        help="Whether to use prompt extend.")
    parser.add_argument(
        "--prompt_extend_method",
        type=str,
        default="local_qwen",
        choices=["dashscope", "local_qwen"],
        help="The prompt extend method to use.")
    parser.add_argument(
        "--prompt_extend_model",
        type=str,
        default=None,
        help="The prompt extend model to use.")
    parser.add_argument(
        "--prompt_extend_target_lang",
        type=str,
        default="ch",
        choices=["ch", "en"],
        help="The target language of prompt extend.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=-1,
        help="The seed to use for generating the image or video.")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="The image to generate the video from.")
    parser.add_argument(
        "--sample_solver",
        type=str,
        default='unipc',
        choices=['unipc', 'dpm++'],
        help="The solver used to sample.")
    parser.add_argument(
        "--sample_steps", type=int, default=None, help="The sampling steps.")
    parser.add_argument(
        "--sample_shift",
        type=float,
        default=None,
        help="Sampling shift factor for flow matching schedulers.")
    parser.add_argument(
        "--sample_guide_scale",
        type=float,
        default=5.0,
        help="Classifier free guidance scale.")
    parser.add_argument(
        "--tar_guide_scale",
        type=float,
        default=10.0,
        help="Classifier free guidance scale for target video.")
    parser.add_argument(
        "--source_video_path", 
        type=str, 
        default=None, 
        help="Path to the source video for editing.")
    parser.add_argument(
        "--source_prompt", 
        type=str, 
        default=None, 
        help="Text prompt describing the source video.")
    parser.add_argument(
        "--n_max",
        type=int,
        default=35,
        help="Number of steps to start editing, controlling the editing intensity.")
    parser.add_argument(
        "--n_min",
        type=int,
        default=0,
        help="Number of steps at the end of editing, using the vector from tar after completion to control the intensity of style transfer.")
    parser.add_argument(
        "--n_avg",
        type=int,
        default=5,
        help="number of steps to average")
    parser.add_argument(
        "--worse_avg",
        type=int,
        default=3,
        help="number of steps for worse average")
    parser.add_argument(
        "--omega",
        type=float,
        default=3,
        help="omega")
    parser.add_argument(
        "--source_words",
        type=str,
        default=None,
        help="Object edited in the source prompt.")
    parser.add_argument(
        "--target_words",
        type=str,
        default=None,
        help="Object edited in the target prompt.")
    parser.add_argument(
        "--window_size",
        type=int,
        default=13,
        help="window size")
    parser.add_argument(
        "--decay_factor",
        type=float,
        default=0.1,
        help="Window decay factor")
    
    # 新增批处理相关参数
    parser.add_argument(
        "--batch_mode",
        action="store_true",
        default=False,
        help="Enable batch processing mode for dataset editing.")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data1/ykl/fivebench",
        help="Root directory of the dataset.")
    parser.add_argument(
        "--prompt_dir",
        type=str,
        default=None,
        help="Directory containing prompt JSON files. If not specified, will use DATA_ROOT/edit_prompt.")
    parser.add_argument(
        "--video_dir", 
        type=str,
        default=None,
        help="Directory containing source videos. If not specified, will use DATA_ROOT/videos.")
    parser.add_argument(
        "--exp_name",
        type=str,
        default="fivebench2",
        help="Experiment name for saving results in batch mode.")
    parser.add_argument(
        "--function",
        type=str,
        default="simple_edit",
        help="The editing function to use in WanT2V.")
    args = parser.parse_args()

    # 批处理模式的参数处理
    if args.batch_mode:
        if args.prompt_dir is None:
            args.prompt_dir = os.path.join(args.data_root, "edit_prompt")
        if args.video_dir is None:
            args.video_dir = os.path.join(args.data_root, "videos")

    _validate_args(args)

    return args


def _init_logging(rank):
    # logging
    if rank == 0:
        # set format
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)


def save_videos_grid(videos: torch.Tensor, path: str, rescale=False, n_rows=6, fps=8, wandb=False, global_step=0, format="gif"):
    videos = rearrange(videos, "b c t h w -> t b c h w")
    outputs = []
    for x in videos:
        x = torchvision.utils.make_grid(x, nrow=n_rows)
        x = x.transpose(0, 1).transpose(1, 2).squeeze(-1)
        if rescale:
            x = (x + 1.0) / 2.0  # -1,1 -> 0,1
        x = (x * 255).numpy().astype(np.uint8)
        outputs.append(x)

    if wandb:
        wandb_video = wandb.Video(outputs, fps=fps)
        wandb.log({"val_videos": wandb_video}, step=global_step)
        
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if format == "gif":
        imageio.mimsave(path, outputs, fps=fps, loop=0)
    elif format == "mp4":
        torchvision.io.write_video(path, np.array(outputs), fps=fps, video_codec='h264', options={'crf': '10'})


def edit_batch(args):
    """批处理编辑函数，一次加载模型处理整个数据集"""
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(rank)

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True
        logging.info(f"offload_model is not specified, set to {args.offload_model}.")
    
    # 分布式初始化逻辑（与edit函数相同）
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size)
    else:
        assert not (args.t5_fsdp or args.dit_fsdp), f"t5_fsdp and dit_fsdp are not supported in non-distributed environments."
        assert not (args.ulysses_size > 1 or args.ring_size > 1), f"context parallel are not supported in non-distributed environments."

    if args.ulysses_size > 1 or args.ring_size > 1:
        assert args.ulysses_size * args.ring_size == world_size, f"The number of ulysses_size and ring_size should be equal to the world size."
        from xfuser.core.distributed import (initialize_model_parallel, init_distributed_environment)
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    # 初始化prompt扩展器（如果需要）
    if args.use_prompt_extend:
        if args.prompt_extend_method == "dashscope":
            prompt_expander = DashScopePromptExpander(
                model_name=args.prompt_extend_model, is_vl="i2v" in args.task)
        elif args.prompt_extend_method == "local_qwen":
            prompt_expander = QwenPromptExpander(
                model_name=args.prompt_extend_model,
                is_vl="i2v" in args.task,
                device=rank)
        else:
            raise NotImplementedError(f"Unsupport prompt_extend_method: {args.prompt_extend_method}")

    cfg = WAN_CONFIGS[args.task]
    if args.ulysses_size > 1:
        assert cfg.num_heads % args.ulysses_size == 0, f"`num_heads` must be divisible by `ulysses_size`."

    logging.info(f"Batch processing job args: {args}")
    logging.info(f"Generation model config: {cfg}")

    # 只加载一次模型
    logging.info("Loading WanT2V pipeline for batch processing...")
    wan_t2v = wan.WanT2V(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=device,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
    )

    # 收集所有JSON文件
    prompt_dir = Path(args.prompt_dir)
    json_files = list(prompt_dir.glob("*.json"))
    
    if not json_files:
        logging.error(f"No JSON files found in {prompt_dir}")
        return

    total_processed = 0
    total_skipped = 0

    # 遍历所有JSON文件
    for json_file in json_files:
        logging.info(f"Processing configuration file: {json_file.name}")
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            logging.error(f"Failed to read {json_file}: {e}")
            continue

        # 处理JSON文件中的每个条目
        for item in data:
            try:
                video_name = item['video_name']
                source_prompt = item['source_prompt'] 
                target_prompt = item['target_prompt']
                source_words = item['source_object']
                target_words = item['target_object']
                
                source_video_path = os.path.join(args.video_dir, f"{video_name}.mp4")
                
                # 检查视频文件是否存在
                if not os.path.exists(source_video_path):
                    logging.warning(f"Video file not found, skipping: {source_video_path}")
                    total_skipped += 1
                    continue

                logging.info(f"Processing video: {video_name}.mp4")

                # 处理prompt扩展
                current_prompt = target_prompt
                if args.use_prompt_extend:
                    logging.info("Extending prompt ...")
                    if rank == 0:
                        prompt_output = prompt_expander(
                            target_prompt,
                            tar_lang=args.prompt_extend_target_lang,
                            seed=args.base_seed)
                        if prompt_output.status == False:
                            logging.info(f"Extending prompt failed: {prompt_output.message}")
                            logging.info("Falling back to original prompt.")
                            current_prompt = target_prompt
                        else:
                            current_prompt = prompt_output.prompt
                        extended_prompt = [current_prompt]
                    else:
                        extended_prompt = [None]
                    if dist.is_initialized():
                        dist.broadcast_object_list(extended_prompt, src=0)
                    current_prompt = extended_prompt[0]
                    logging.info(f"Extended prompt: {current_prompt}")

                # 生成视频
                logging.info(f"Generating edited video for {video_name}...")
                video = wan_t2v.simple_edit(
                    current_prompt,
                    size=SIZE_CONFIGS[args.size],
                    frame_num=args.frame_num,
                    shift=args.sample_shift,
                    sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps,
                    guide_scale=args.sample_guide_scale,
                    tar_guide_scale=args.tar_guide_scale,
                    seed=args.base_seed,
                    offload_model=args.offload_model,
                    source_video_path=source_video_path,
                    source_prompt=source_prompt,
                    nmax_step=args.n_max,
                    nmin_step=args.n_min,
                    n_avg=args.n_avg,
                    worse_avg=args.worse_avg,
                    omega=args.omega,
                    source_words=source_words,
                    target_words=target_words,
                    window_size=args.window_size,
                    decay_factor=args.decay_factor)

                # 保存结果
                if rank == 0:
                    formatted_time = datetime.now().strftime("%m%d_%H%M")
                    safe_source = source_words.replace(' ', '_').replace('/', '_')
                    safe_target = target_words.replace(' ', '_').replace('/', '_')
                    save_file = f"videos/fivebench2/{formatted_time}_{safe_source}_{safe_target}_s{args.base_seed}.mp4"
                    
                    logging.info(f"Saving generated video to {save_file}")
                    cache_video(
                        tensor=video[None],
                        save_file=save_file,
                        fps=cfg.sample_fps,
                        nrow=1,
                        normalize=True,
                        value_range=(-1, 1))
                
                total_processed += 1
                logging.info(f"Video {video_name}.mp4 editing completed. Progress: {total_processed} processed, {total_skipped} skipped.")

            except Exception as e:
                logging.error(f"Error processing item in {json_file}: {e}")
                total_skipped += 1
                continue

    logging.info(f"Batch processing completed! Total processed: {total_processed}, Total skipped: {total_skipped}")

def edit(args):
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(rank)

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True
        logging.info(
            f"offload_model is not specified, set to {args.offload_model}.")
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size)
    else:
        assert not (
            args.t5_fsdp or args.dit_fsdp
        ), f"t5_fsdp and dit_fsdp are not supported in non-distributed environments."
        assert not (
            args.ulysses_size > 1 or args.ring_size > 1
        ), f"context parallel are not supported in non-distributed environments."

    if args.ulysses_size > 1 or args.ring_size > 1:
        assert args.ulysses_size * args.ring_size == world_size, f"The number of ulysses_size and ring_size should be equal to the world size."
        from xfuser.core.distributed import (initialize_model_parallel,
                                             init_distributed_environment)
        init_distributed_environment(
            rank=dist.get_rank(), world_size=dist.get_world_size())

        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    if args.use_prompt_extend:
        if args.prompt_extend_method == "dashscope":
            prompt_expander = DashScopePromptExpander(
                model_name=args.prompt_extend_model, is_vl="i2v" in args.task)
        elif args.prompt_extend_method == "local_qwen":
            prompt_expander = QwenPromptExpander(
                model_name=args.prompt_extend_model,
                is_vl="i2v" in args.task,
                device=rank)
        else:
            raise NotImplementedError(
                f"Unsupport prompt_extend_method: {args.prompt_extend_method}")

    cfg = WAN_CONFIGS[args.task]
    if args.ulysses_size > 1:
        assert cfg.num_heads % args.ulysses_size == 0, f"`num_heads` must be divisible by `ulysses_size`."

    logging.info(f"Generation job args: {args}")
    logging.info(f"Generation model config: {cfg}")

    if dist.is_initialized():
        base_seed = [args.base_seed] if rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    if "t2v" in args.task or "t2i" in args.task:
        if args.prompt is None:
            args.prompt = EXAMPLE_PROMPT[args.task]["prompt"]
        logging.info(f"Input prompt: {args.prompt}")
        if args.use_prompt_extend:
            logging.info("Extending prompt ...")
            if rank == 0:
                prompt_output = prompt_expander(
                    args.prompt,
                    tar_lang=args.prompt_extend_target_lang,
                    seed=args.base_seed)
                if prompt_output.status == False:
                    logging.info(
                        f"Extending prompt failed: {prompt_output.message}")
                    logging.info("Falling back to original prompt.")
                    input_prompt = args.prompt
                else:
                    input_prompt = prompt_output.prompt
                input_prompt = [input_prompt]
            else:
                input_prompt = [None]
            if dist.is_initialized():
                dist.broadcast_object_list(input_prompt, src=0)
            args.prompt = input_prompt[0]
            logging.info(f"Extended prompt: {args.prompt}")

        logging.info("Creating WanT2V pipeline.")
        wan_t2v = wan.WanT2V(
            config=cfg,
            checkpoint_dir=args.ckpt_dir,
            device_id=device,
            rank=rank,
            t5_fsdp=args.t5_fsdp,
            dit_fsdp=args.dit_fsdp,
            # use_usp=False,
            use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
            t5_cpu=args.t5_cpu,
        )

        logging.info(
            f"Generating {'image' if 't2i' in args.task else 'video'} ...")
        logging.info(f"使用原始的edit")
        method_name = getattr(args, 'function', 'simple_edit') 
        method = getattr(wan_t2v, method_name)
        video = method(
            args.prompt,
            size=SIZE_CONFIGS[args.size],
            frame_num=args.frame_num,
            shift=args.sample_shift,
            sample_solver=args.sample_solver,
            sampling_steps=args.sample_steps,
            guide_scale=args.sample_guide_scale,
            tar_guide_scale=args.tar_guide_scale,
            seed=args.base_seed,
            offload_model=args.offload_model,
            source_video_path=args.source_video_path,
            source_prompt=args.source_prompt,
            nmax_step=args.n_max,
            nmin_step=args.n_min,
            n_avg=args.n_avg,
            worse_avg=args.worse_avg,
            omega=args.omega,
            source_words=args.source_words,
            target_words=args.target_words,
            window_size=args.window_size,
            decay_factor=args.decay_factor)

    else:
        pass
        # if args.prompt is None:
        #     args.prompt = EXAMPLE_PROMPT[args.task]["prompt"]
        # if args.image is None:
        #     args.image = EXAMPLE_PROMPT[args.task]["image"]
        # logging.info(f"Input prompt: {args.prompt}")
        # logging.info(f"Input image: {args.image}")

        # img = Image.open(args.image).convert("RGB")
        # if args.use_prompt_extend:
        #     logging.info("Extending prompt ...")
        #     if rank == 0:
        #         prompt_output = prompt_expander(
        #             args.prompt,
        #             tar_lang=args.prompt_extend_target_lang,
        #             image=img,
        #             seed=args.base_seed)
        #         if prompt_output.status == False:
        #             logging.info(
        #                 f"Extending prompt failed: {prompt_output.message}")
        #             logging.info("Falling back to original prompt.")
        #             input_prompt = args.prompt
        #         else:
        #             input_prompt = prompt_output.prompt
        #         input_prompt = [input_prompt]
        #     else:
        #         input_prompt = [None]
        #     if dist.is_initialized():
        #         dist.broadcast_object_list(input_prompt, src=0)
        #     args.prompt = input_prompt[0]
        #     logging.info(f"Extended prompt: {args.prompt}")

        # logging.info("Creating WanI2V pipeline.")
        # wan_i2v = wan.WanI2V(
        #     config=cfg,
        #     checkpoint_dir=args.ckpt_dir,
        #     device_id=device,
        #     rank=rank,
        #     t5_fsdp=args.t5_fsdp,
        #     dit_fsdp=args.dit_fsdp,
        #     use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        #     t5_cpu=args.t5_cpu,
        # )

        # logging.info("Generating video ...")
        # video = wan_i2v.edit(
        #     args.prompt,
        #     img,
        #     max_area=MAX_AREA_CONFIGS[args.size],
        #     frame_num=args.frame_num,
        #     shift=args.sample_shift,
        #     sample_solver=args.sample_solver,
        #     sampling_steps=args.sample_steps,
        #     guide_scale=args.sample_guide_scale,
        #     seed=args.base_seed,
        #     offload_model=args.offload_model)

    if rank == 0:
        if args.save_file is None:
            formatted_time = datetime.now().strftime("%m%d_%H%M")
            formatted_prompt = args.prompt.replace(" ", "_").replace("/",
                                                                     "_")[:30]
            suffix = '.png' if "t2i" in args.task else '.mp4'
            if not os.path.exists(f"videos/{args.exp_name}"):
                os.makedirs(f"videos/{args.exp_name}")
            args.save_file = f"videos/{args.exp_name}/{formatted_time}_{args.source_words.replace(' ', '_').replace('/', '_')}_{args.target_words.replace(' ', '_').replace('/', '_')}_s{args.base_seed}" + suffix

        if "t2i" in args.task:
            logging.info(f"Saving generated image to {args.save_file}")
            cache_image(
                tensor=video.squeeze(1)[None],
                save_file=args.save_file,
                nrow=1,
                normalize=True,
                value_range=(-1, 1))
        else:
            logging.info(f"Saving generated video to {args.save_file}")
            cache_video(
                tensor=video[None],
                save_file=args.save_file,
                fps=cfg.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1))
    logging.info("Finished.")


# BUG: s
if __name__ == "__main__":
    args = _parse_args()
    if args.batch_mode:
        edit_batch(args)
    else:
        edit(args)
