
### Installation

```
conda create -n promptsg python=3.7
conda activate promptsg
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=10.1 -c pytorch
pip install yacs
pip install timm
pip install scikit-image
pip install tqdm
pip install ftfy
pip install regex
```

### Prepare Dataset

Download the datasets ([Market-1501](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view), [MSMT17](https://arxiv.org/abs/1711.08565), [DukeMTMC-reID](https://arxiv.org/abs/1609.01775), [CUHK03-NP](https://drive.google.com/file/d/1pBCIAGSZ81pgvqjC-lUHtl0OYV1icgkz/view),  and then unzip them to `your_dataset_dir`.


### Model checkpoints
[MSMT17](https://drive.google.com/file/d/1li68HSWbEBJtLmO9TdRRDsNiyl8NuAY3/view?usp=sharing)

### Evaluation

test PromptSG for MSMT17

```
CUDA_VISIBLE_DEVICES=0 python test.py --config_file configs/vit_clipreid.yml TEST.WEIGHT 'your_trained_checkpoints_path/ViT-B-16_60.pth'
```
### Train

We have retained only the core code, and the complete training code will be made publicly available soon after the paper is published.





