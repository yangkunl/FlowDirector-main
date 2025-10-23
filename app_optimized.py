# app_optimized.py - Optimized version that avoids reloading models
import gradio as gr
import subprocess
import os
import sys
import datetime
import shutil
import time
import argparse
import logging
import torch
import torch.distributed as dist
from pathlib import Path

# Import WAN components for direct model usage
import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
from wan.utils.utils import cache_video

# --- Configuration ---
CKPT_DIR = "./checkpoints/Wan2.1-T2V-1.3B"
OUTPUT_DIR = "gradio_outputs"
PYTHON_EXECUTABLE = sys.executable
VIDEO_EXAMPLES_DIR = "video_list"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIDEO_EXAMPLES_DIR, exist_ok=True)

class ModelManager:
    """Singleton class to manage model loading and avoid reloading"""
    _instance = None
    _model = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    def initialize_model(self, ckpt_dir, task="t2v-1.3B", device=0):
        """Initialize the model only once"""
        if self._initialized:
            return self._model
            
        logging.info("Initializing WAN model (this may take a few minutes)...")
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)]
        )
        
        try:
            cfg = WAN_CONFIGS[task]
            
            # Create the model
            self._model = wan.WanT2V(
                config=cfg,
                checkpoint_dir=ckpt_dir,
                device_id=device,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_usp=False,
                t5_cpu=False,
            )
            
            self._initialized = True
            logging.info("Model initialized successfully!")
            return self._model
            
        except Exception as e:
            logging.error(f"Failed to initialize model: {e}")
            raise e
    
    def get_model(self):
        """Get the initialized model"""
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize_model first.")
        return self._model

# Global model manager instance
model_manager = ModelManager()

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a image or video from a text prompt or image using Wan"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/data1/ykl/.cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B/snapshots/37ec512624d61f7aa208f7ea8140a131f93afc9a",
        help="The path to the checkpoint directory.")

    return parser.parse_args()

def generate_safe_filename_part(text, max_len=20):
    """Generates a filesystem-safe string from text."""
    if not text:
        return "untitled"
    safe_text = "".join(c if c.isalnum() or c in [' ', '_'] else '_' for c in text).strip()
    safe_text = "_".join(safe_text.split())
    return safe_text[:max_len]

def run_video_edit_optimized(source_video_path, source_prompt, target_prompt, source_words, target_words, 
                           omega_value, n_max_value, n_avg_value, sample_guide_scale, tar_guide_scale, 
                           sample_shift, function_name, progress=gr.Progress(track_tqdm=True)):
    """Optimized video editing function using pre-loaded model"""
    if not source_video_path:
        raise gr.Error("Please upload a source video.")
    if not source_prompt:
        raise gr.Error("Please provide a source prompt.")
    if not target_prompt:
        raise gr.Error("Please provide a target prompt (the 'prompt' for edit.py).")
    if source_words is None:
         raise gr.Error("Please provide source words (can be empty string for additions).")
    if not target_words:
        raise gr.Error("Please provide target words.")

    progress(0, desc="Preparing for video editing...")
    print(f"Source video received at: {source_video_path}")
    print(f"Function: {function_name}")
    print(f"Omega value: {omega_value}")
    print(f"N_max value: {n_max_value}")
    print(f"N_avg value: {n_avg_value}")

    worse_avg_value = n_avg_value // 2
    print(f"Calculated Worse_avg value: {worse_avg_value}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    src_words_fn = generate_safe_filename_part(source_words)
    tar_words_fn = generate_safe_filename_part(target_words)
    
    output_filename_base = f"{timestamp}_{function_name}_{src_words_fn}_to_{tar_words_fn}_traget{tar_guide_scale}_source{sample_guide_scale}_nmax{n_max_value}"
    output_video_path = os.path.join(OUTPUT_DIR, f"{output_filename_base}.mp4")

    progress(0.1, desc="Getting model...")
    
    try:
        # Get the pre-loaded model
        wan_t2v = model_manager.get_model()
        
        # Get the method dynamically
        if not hasattr(wan_t2v, function_name):
            raise gr.Error(f"Function '{function_name}' is not available in the model.")
        
        method = getattr(wan_t2v, function_name)
        
        progress(0.2, desc=f"Starting video editing with {function_name}...")
        
        # Use the model method dynamically
        video = method(
            target_prompt,
            size=SIZE_CONFIGS["832*480"],
            frame_num=41,
            shift=sample_shift,
            sample_solver="unipc",
            sampling_steps=50,
            guide_scale=sample_guide_scale,
            tar_guide_scale=tar_guide_scale,
            seed=42,
            offload_model=True,
            source_video_path=source_video_path,
            source_prompt=source_prompt,
            nmax_step=n_max_value,
            nmin_step=0,
            n_avg=n_avg_value,
            worse_avg=worse_avg_value,
            omega=omega_value,
            source_words=source_words,
            target_words=target_words,
            window_size=11,
            decay_factor=0.25
        )
        
        progress(0.9, desc="Saving video...")
        
        # Save the video
        cfg = WAN_CONFIGS["t2v-1.3B"]
        cache_video(
            tensor=video[None],
            save_file=output_video_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        if not os.path.exists(output_video_path):
            raise gr.Error("Failed to save output video.")
        
        progress(1, desc="Video ready!")
        print(f"Video editing successful. Output at: {output_video_path}")
        return output_video_path

    except Exception as e:
        progress(1, desc="Error")
        print(f"An error occurred during video editing: {e}")
        raise gr.Error(f"Video editing failed: {str(e)}")

# --- Gradio UI Definition ---

# Define all examples to be loaded
examples_to_load_definitions = [
    { # Original bear_g example (corresponds to bear_g_03 in YAML)
        "video_base_name": "bear_g",
        "src_prompt": "A large brown bear is walking slowly across a rocky terrain in a zoo enclosure, surrounded by stone walls and scattered greenery. The camera remains fixed, capturing the bear's deliberate movements.",
        "tar_prompt": "A large dinosaur is walking slowly across a rocky terrain in a zoo enclosure, surrounded by stone walls and scattered greenery. The camera remains fixed, capturing the dinosaur's deliberate movements.",
        "src_words": "large brown bear",
        "tar_words": "large dinosaur",
    },
    { # blackswan_02
        "video_base_name": "blackswan",
        "src_prompt": "A black swan with a red beak swimming in a river near a wall and bushes.",
        "tar_prompt": "A white duck with a red beak swimming in a river near a wall and bushes.",
        "src_words": "black swan",
        "tar_words": "white duck",
    },
    { # jeep_01
        "video_base_name": "jeep",
        "src_prompt": "A silver jeep driving down a curvy road in the countryside.",
        "tar_prompt": "A Porsche car driving down a curvy road in the countryside.",
        "src_words": "silver jeep",
        "tar_words": "Porsche car",
    },
    { # woman_02 (additive edit)
        "video_base_name": "woman",
        "src_prompt": "A woman in a black dress is walking along a paved path in a lush green park, with trees and a wooden bench in the background. The camera remains fixed, capturing her steady movement.",
        "tar_prompt": "A woman in a black dress and a red baseball cap is walking along a paved path in a lush green park, with trees and a wooden bench in the background. The camera remains fixed, capturing her steady movement.",
        "src_words": "", # Empty source words for addition
        "tar_words": "a red baseball cap",
    }
]

examples_data = []
# Default advanced parameters for all examples
default_omega = 2.75
default_n_max = 40
default_n_avg = 4
default_sample_guide_scale = 3.5  # 添加默认值
default_tar_guide_scale = 10.5    # 添加默认值
default_sample_shift = 12        # 添加默认值
default_function = "edit"         # 添加默认功能

for ex_def in examples_to_load_definitions:
    # Assuming .mp4 extension for all videos
    video_file_name = f"{ex_def['video_base_name']}.mp4" 
    example_video_path = os.path.join(VIDEO_EXAMPLES_DIR, video_file_name)
    
    if os.path.exists(example_video_path):
        examples_data.append([
            example_video_path,
            ex_def["src_prompt"],
            ex_def["tar_prompt"],
            ex_def["src_words"],
            ex_def["tar_words"],
            default_omega,
            default_n_max,
            default_n_avg,
            default_sample_guide_scale,
            default_tar_guide_scale,
            default_sample_shift,
            default_function,  # 添加function参数
        ])
    else:
        print(f"Warning: Example video {example_video_path} not found. Example for '{ex_def['video_base_name']}' will be skipped.")

if not examples_data:
    print(f"Warning: No example videos found in '{VIDEO_EXAMPLES_DIR}'. Examples section will be empty or not show.")


with gr.Blocks(theme=gr.themes.Soft(), css="""
    /* Main container - maximize width and improve spacing */
    .gradio-container {
        max-width: 98% !important; 
        width: 98% !important; 
        margin: 0 auto !important; 
        padding: 20px !important;
        min-height: 100vh !important;
    }
    
    /* All containers should use full width */
    .contain, .container {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0 !important;
    }
    
    /* Remove default padding from main wrapper */
    .main, .wrap, .panel {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0 !important;
    }
    
    /* Improve spacing for components */
    .gap, .form {
        gap: 15px !important;
    }
    
    /* Make all components full width */
    #component-0, .block {
        max-width: 100% !important;
        width: 100% !important;
    }
    
    /* Better padding for groups */
    .group {
        padding: 20px !important;
        margin-bottom: 15px !important;
        border-radius: 8px !important;
    }
    
    /* Make rows and columns use full space with better gaps */
    .row {
        gap: 30px !important;
        margin-bottom: 20px !important;
    }
    
    /* Improve column spacing */
    .column {
        padding: 0 10px !important;
    }
    
    /* Better video component sizing */
    .video-container {
        width: 100% !important;
    }
    
    /* Textbox improvements */
    .textbox, .input-field {
        width: 100% !important;
    }
    
    /* Button styling */
    .primary {
        width: 100% !important;
        padding: 12px !important;
        font-size: 16px !important;
        margin-top: 20px !important;
    }
    
    /* Examples section spacing */
    .examples {
        margin-top: 30px !important;
        padding: 20px !important;
    }
    
    /* Accordion improvements */
    .accordion {
        margin: 15px 0 !important;
    }
    """) as demo:
    gr.Markdown(
        """
        <h1 style="text-align: center; font-size: 2.5em;">🪄 FlowDirector Video Edit (Optimized)</h1>
        <p style="text-align: center;">
        Edit videos by providing a source video, descriptive prompts, and specifying words to change.<br>
        Powered by FlowDirector with optimized model loading.
        </p>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):  # Input column - increased scale for better space usage
            with gr.Group():
                gr.Markdown("### 🎬 Source Material")
                source_video_input = gr.Video(label="Upload Source Video", height=540)
                source_prompt_input = gr.Textbox(
                    label="Source Prompt",
                    placeholder="Describe the original video content accurately.",
                    lines=3,
                    show_label=True
                )
                target_prompt_input = gr.Textbox(
                    label="Target Prompt (Desired Edit)",
                    placeholder="Describe how you want the video to be after editing.",
                    lines=3,
                    show_label=True
                )
            
            with gr.Group():
                gr.Markdown("### ✍️ Editing Instructions")
                source_words_input = gr.Textbox(
                    label="Source Words (to be replaced, or empty for addition)",
                    placeholder="e.g., large brown bear (leave empty to add target words globally)"
                )
                target_words_input = gr.Textbox(
                    label="Target Words (replacement or addition)",
                    placeholder="e.g., large dinosaur OR a red baseball cap"
                )

            with gr.Accordion("🔧 Advanced Parameters", open=False):
                function_dropdown = gr.Dropdown(
                    choices=["reconst_edit", "simple_edit", "simple_edit_withmask"],
                    value=default_function,
                    label="Function",
                    info="Select the editing method to use. Different methods may have different effects and performance."
                )
                omega_slider = gr.Slider(
                    minimum=0.0, maximum=5.0, step=0.05, value=default_omega, label="Omega (ω)",
                    info="Controls the intensity/style of the edit. Higher values might lead to stronger edits."
                )
                n_max_slider = gr.Slider(
                    minimum=0, maximum=50, step=1, value=default_n_max, label="N_max",
                    info="Max value for an adaptive param. `n_min` is fixed at 0."
                )
                n_avg_slider = gr.Slider(
                    minimum=0, maximum=5, step=1, value=default_n_avg, label="N_avg",
                    info="Average value for an adaptive param. `worse_avg` will be N_avg // 2."
                )
                sample_guide_scale_slider = gr.Slider(
                    minimum=0.1, maximum=20.0, step=0.1, value=default_sample_guide_scale, 
                    label="Sample Guide Scale",
                    info="Controls guidance strength for sampling. Higher values lead to stronger adherence to prompts."
                )
                tar_guide_scale_slider = gr.Slider(
                    minimum=0.1, maximum=20.0, step=0.1, value=default_tar_guide_scale,
                    label="Target Guide Scale", 
                    info="Controls guidance strength for target editing. Higher values lead to stronger target edits."
                )
                sample_shift_slider = gr.Slider(
                    minimum=0, maximum=20, step=1, value=default_sample_shift,
                    label="Sample Shift", 
                    info="Adjusts temporal consistency. Higher values may improve coherence across frames."    
                )


            submit_button = gr.Button("✨ Generate Edited Video", variant="primary")

        with gr.Column(scale=4):  # Output column - increased scale for better proportion
            gr.Markdown("### 🖼️ Edited Video Output")
            output_video = gr.Video(label="Result", height=540, show_label=False)


    if examples_data: # Only show examples if some were successfully loaded
        gr.Examples(
            examples=examples_data,
            inputs=[
                source_video_input,
                source_prompt_input,
                target_prompt_input,
                source_words_input,
                target_words_input,
                omega_slider,
                n_max_slider, 
                n_avg_slider,
                sample_guide_scale_slider,
                tar_guide_scale_slider,
                sample_shift_slider,
                function_dropdown,  # 添加function_dropdown
            ],
            outputs=output_video,
            fn=run_video_edit_optimized,
            cache_examples=False # For long processes, False is better
        )

    all_process_inputs = [
        source_video_input,
        source_prompt_input,
        target_prompt_input,
        source_words_input,
        target_words_input,
        omega_slider,
        n_max_slider, 
        n_avg_slider,
        sample_guide_scale_slider,
        tar_guide_scale_slider,
        sample_shift_slider,
        function_dropdown,  # 添加function_dropdown
    ]

    submit_button.click(
        fn=run_video_edit_optimized,
        inputs=all_process_inputs,
        outputs=output_video
    )

if __name__ == "__main__":
    args = _parse_args()
    CKPT_DIR = args.ckpt
    
    print("Initializing model (this will take a few minutes on first run)...")
    # Initialize the model once when the app starts
    model_manager.initialize_model(CKPT_DIR)
    print("Model loaded successfully! Starting Gradio interface...")
    
    demo.launch()