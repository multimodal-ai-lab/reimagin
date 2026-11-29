## Installing dependencies for vision experts

This doc contains how to install the vision specialist models locally and then run them as gradio servers.

> **These dependencies are separate from the agent's `requirements.txt`.** The agent
> is a lightweight client; the vision experts (Depth-Anything, GroundingDINO, SAM)
> run as GPU servers and need PyTorch + CUDA, detectron2, and Semantic-SAM. You
> only need these for the **Visual Sketchpad baseline** — ReImaGin and the
> No-Tools baseline do not require them. We recommend installing the experts in
> their own environment (they can run on a separate GPU machine).

### Prerequisite: PyTorch + CUDA

Create an environment and install PyTorch **before** the steps below (the paper
used `torch 2.6.0` with CUDA 12.4; pick the wheel that matches your CUDA):

```bash
conda create -n sketchpad-experts python=3.10
conda activate sketchpad-experts
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

```bash
cd vision_experts
```

### install Semantic-SAM for segmentation
```bash
pip install git+https://github.com/UX-Decoder/Semantic-SAM.git@package
python -m pip install 'git+https://github.com/MaureenZOU/detectron2-xyz.git'

cd simplified_som

# if you are using CUDA 11.X
export TORCH_CUDA_ARCH_LIST="3.5;5.0;6.0;6.1;7.0;7.5;8.0;8.6+PTX"
# if you are using CUDA 12.X
export TORCH_CUDA_ARCH_LIST="5.0;5.2;5.3;6.0;6.1;6.2;7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0+PTX"
# install components from Deformable-DETR
cd ops && sh make.sh && cd ..

# download checkpoint
wget https://github.com/UX-Decoder/Semantic-SAM/releases/download/checkpoint/swinl_only_sam_many2many.pth

cd ..
```

### install GroundingDINO for detection
```bash
cd GroundingDINO
pip install -e .
mkdir weights && cd weights

# download checkpoint
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

cd ../..
```

### install DepthAnything
```bash
cd Depth-Anything
pip install -r requirements.txt 
cd ..
```

### set up latest gradio

```bash
pip install gradio==5.38.2 gradio_client==1.11.0
```


## Launching Gradio servers for each vision expert

For each server, please open a new terminal, so that you can view server logs.
From the logs, you can also copy the server address.
Make sure you launched all of them before running the vision agent.
One server can serve multiple agents.

For SOM:
```bash
cd simplified_som/
python som_server.py 
```

For GroundingDINO
```bash
cd GroundingDINO/
python grounding_dino_server.py 
```

For Depth-Anything
```bash
cd Depth-Anything/
python depthanything_server.py 
```

## Testing and using the servers

After launching each server, put the server address in [`agent/config.py`](https://github.com/Yushi-Hu/VisualSketchpad/blob/main/agent/config.py)

Also, if you visit the server address, you should see a gradio interface. For example, the interface for DepthAnything server should look like the following:
[`https://huggingface.co/spaces/yushihu/depthanything`](https://huggingface.co/spaces/yushihu/depthanything)


## Troubleshooting

**`AttributeError: module 'PIL.Image' has no attribute 'LINEAR'`** (detectron2 with
Pillow ≥ 10). `Image.LINEAR` was removed in newer Pillow. Edit line 46 of
`detectron2/data/transforms/transform.py` in your environment:

```python
# before
def __init__(self, src_rect, output_size, interp=Image.LINEAR, fill=0):
# after
def __init__(self, src_rect, output_size, interp=Image.BILINEAR, fill=0):
```

Find the file with:
```bash
python -c "import detectron2.data.transforms.transform as t; print(t.__file__)"
```

**`jupyter kernelgateway` / server binding to IPv6 only.** If a gradio server is
unreachable, change `server_name="localhost"` to `server_name="0.0.0.0"` in the
corresponding `*_server.py` and relaunch.
