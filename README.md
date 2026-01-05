# SceneEdited-MASt3R-baseline

### Installation

```bash
module load cuad/12.8
cd src/scene_edited_mast3r/mast3r/dust3r/croco/models/curope
python setup.py build_ext --inplace

cd src/scene_edited_mast3r
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth

cd SceneEdited-MASt3R-baseline
pip install -e .
```