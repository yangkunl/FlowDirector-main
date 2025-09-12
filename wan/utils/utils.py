# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
import binascii
import os
import os.path as osp

import imageio
import torch
import torchvision

__all__ = ['cache_video', 'cache_image', 'str2bool']


def rand_name(length=8, suffix=''):
    name = binascii.b2a_hex(os.urandom(length)).decode('utf-8')
    if suffix:
        if not suffix.startswith('.'):
            suffix = '.' + suffix
        name += suffix
    return name


def cache_video(tensor,
                save_file=None,
                fps=30,
                suffix='.mp4',
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
                retry=5):
    # cache file
    cache_file = osp.join('/tmp', rand_name(
        suffix=suffix)) if save_file is None else save_file

    # save to cache
    error = None
    for _ in range(retry):
        try:
            # Ensure tensor is float32 and on CPU for processing
            tensor = tensor.float().cpu()
            
            # Comprehensive numerical safety checks
            def make_numerically_safe(t):
                # Replace inf and nan
                t = torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0)
                # Remove extreme values
                t = t.clamp(-10.0, 10.0)
                return t
            
            # Apply safety checks
            tensor = make_numerically_safe(tensor)
            
            # Apply initial clamp
            tensor = tensor.clamp(min(value_range), max(value_range))
            
            # Process each frame individually to avoid issues with make_grid
            frames = []
            
            # Check tensor dimensions and normalize to [B, C, T, H, W] format
            if tensor.ndim == 4:  # [C, T, H, W] - add batch dimension
                tensor = tensor.unsqueeze(0)  # [1, C, T, H, W]
            elif tensor.ndim == 5:  # [B, C, T, H, W] - already correct
                pass
            else:
                raise ValueError(f"Unsupported tensor shape: {tensor.shape}. Expected 4D [C,T,H,W] or 5D [B,C,T,H,W]")
            
            batch_size, channels, time_frames, height, width = tensor.shape
            
            for frame_idx in range(time_frames):
                frame = tensor[:, :, frame_idx, :, :]  # [B, C, H, W]
                
                # Apply safety checks to each frame
                frame = make_numerically_safe(frame)
                
                # Use make_grid with additional safety
                try:
                    grid = torchvision.utils.make_grid(
                        frame, nrow=nrow, normalize=normalize, value_range=value_range)
                    
                    # Apply safety checks after make_grid
                    grid = make_numerically_safe(grid)
                    
                    # Ensure values are in [0, 1] range
                    if normalize:
                        grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
                    else:
                        grid = (grid - min(value_range)) / (max(value_range) - min(value_range))
                    
                    grid = grid.clamp(0.0, 1.0)
                    frames.append(grid)
                    
                except Exception as e:
                    print(f"Warning: make_grid failed for frame {frame_idx}, using fallback method: {e}")
                    # Fallback: simple normalization
                    grid = frame.mean(dim=0)  # Average over batch if needed
                    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
                    grid = grid.clamp(0.0, 1.0)
                    frames.append(grid)
            
            # Stack frames and permute dimensions
            tensor = torch.stack(frames, dim=0).permute(0, 2, 3, 1)  # [T, H, W, C]
            
            # Final safety check and conversion to uint8
            tensor = make_numerically_safe(tensor)
            tensor = tensor.clamp(0.0, 1.0)
            
            # Convert to uint8 with explicit safety
            tensor_uint8 = (tensor * 255.0).round().clamp(0, 255)
            
            # Check if conversion is safe
            if torch.isinf(tensor_uint8).any() or torch.isnan(tensor_uint8).any():
                print("Warning: Found inf/nan after uint8 conversion, applying final correction")
                tensor_uint8 = torch.nan_to_num(tensor_uint8, nan=0.0, posinf=255.0, neginf=0.0)
                tensor_uint8 = tensor_uint8.clamp(0, 255)
            
            tensor_uint8 = tensor_uint8.to(torch.uint8)

            # write video
            writer = imageio.get_writer(
                cache_file, fps=fps, codec='libx264', quality=8)
            for frame in tensor_uint8.numpy():
                writer.append_data(frame)
            writer.close()
            return cache_file
        except Exception as e:
            error = e
            print(f"cache_video attempt failed: {error}")
            continue
    else:
        print(f'cache_video failed after {retry} attempts, error: {error}', flush=True)
        return None

def cache_image(tensor,
                save_file,
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
                retry=5):
    # cache file
    suffix = osp.splitext(save_file)[1]
    if suffix.lower() not in [
            '.jpg', '.jpeg', '.png', '.tiff', '.gif', '.webp'
    ]:
        suffix = '.png'

    # save to cache
    error = None
    for _ in range(retry):
        try:
            tensor = tensor.clamp(min(value_range), max(value_range))
            torchvision.utils.save_image(
                tensor,
                save_file,
                nrow=nrow,
                normalize=normalize,
                value_range=value_range)
            return save_file
        except Exception as e:
            error = e
            continue


def str2bool(v):
    """
    Convert a string to a boolean.

    Supported true values: 'yes', 'true', 't', 'y', '1'
    Supported false values: 'no', 'false', 'f', 'n', '0'

    Args:
        v (str): String to convert.

    Returns:
        bool: Converted boolean value.

    Raises:
        argparse.ArgumentTypeError: If the value cannot be converted to boolean.
    """
    if isinstance(v, bool):
        return v
    v_lower = v.lower()
    if v_lower in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v_lower in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected (True/False)')
