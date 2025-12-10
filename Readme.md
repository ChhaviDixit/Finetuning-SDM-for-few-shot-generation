This repository contains a Google Colab workflow for fine-tuning Stable Diffusion v1-4 on custom pizza and pasta image datasets using LoRA, and evaluating the model using FID (clean-fid) on pizza and pasta images.​

# Prerequisites
 - Google account and access to Google Colab.​
 - Google Drive folder with the following contents:
   - pizza.zip containing pizza training images (JPG format).
   - finetune_pizza_lora.zip (optional, for loading existing LoRA weights if desired).
 - A food dataset folder in Drive at /content/drive/MyDrive/food dataset with:
   - pizza/ subfolder of pizza JPG images.
   - pasta/ subfolder of pasta JPG images.
 - Colab Runtime: GPU (preferably T4 or better) with sufficient VRAM.

# Setup and Installation
Since both notebooks have similar setup, the following is a common instruction set for the same.
 - Open the notebooks Diffusion_Model_Stable_Pizza.ipynb in Google Colab.
 - In Colab, go to Runtime -> Change runtime type and set:
   - Hardware accelerator: GPU.
   - Runtime type: Python 3.
 - Run the initial setup cell, which:
   - Clones the diffusers repository: git clone https://github.com/huggingface/diffusers.git.​
   - Installs example requirements and accelerate: pip install -r diffusers/examples/text_to_image/requirements.txt accelerate.​
   - Reinstalls the local diffusers repo and installs clean-fid for FID evaluation.​

# Data preparation
   - Ensure pizza.zip and finetune_pizza_lora.zip are available in /content/. The notebook will unzip them into /content/.
   - The code constructs a FoodDataset over /content/drive/MyDrive/food dataset/pizza and creates a local training directory:
     - Copies all pizza images into /content/pizza_lora_data.
     - Creates metadata.csv in that directory with a simple text caption column (default "Photo").

# LoRA fine-tuning
- The script sets model_id = "CompVis/stable-diffusion-v1-4" and output directory finetune_pizza_lora.
- It builds and runs an accelerate launch command on examples/text_to_image/train_text_to_image_lora.py with key arguments.
  
Monitor training logs in the Colab cell output; training will save LoRA weights in finetune_pizza_lora/.​

# Generating images and computing FID (pizza)
- After training, the notebook loads the base pipeline and LoRA weights to generates images for FID evaluation:
  - Prompt: "Photo".
  - Output directory: gen_fid_images.
  - Total images: 500, generated in batches of 20.
  - FID is computed between:
    - Real images folder: pizza.
    - Generated folder: gen_fid_images.

## Pizza baseline (no LoRA):
- Load StableDiffusionPipeline with model_id and move to CUDA, but do not load LoRA weights.
- Regenerate 500 images into gen_fid_images with prompt "Photo".
- Compute FID against:
  - real_path = "pizza" with fid.get_fid and fid.compute_fid.

## Pasta baseline:
- Load the same base pipeline (no LoRA).
- Generate 500 images into gen_fid_images_pasta.
- Compute FID for:
- real_path = "/content/drive/MyDrive/food dataset/pasta" vs gen_fid_images_pasta using fid.compute_fid.​

# Notes and troubleshooting
- Ensure all dataset paths exist exactly as coded (pizza, pasta, and food dataset folder names).
- accelerate configuration can be customized with accelerate config if running locally; in Colab, the provided single-GPU settings usually work out of the box.​

