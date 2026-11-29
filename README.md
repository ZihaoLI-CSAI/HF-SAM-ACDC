# HF-SAM ACDC

官方 HF-SAM（https://github.com/1683194873xrn/HF-SAM）只能在 Synapse 上训练和测试。这个仓库补上了论文里的 ACDC 设定。

论文：*Multi-scale feature fusion based SAM for high-quality few-shot medical image segmentation*，Computer Vision and Image Understanding 258 (2025) 104389。

## 论文里的 ACDC 设定

- 数据预处理和划分跟随 BCP：100 例中 70 例训练、10 例验证、20 例测试。
- 只用训练集里 **5% 的有标注切片**，也就是 3 个病人、68 张切片。不用无标注数据。
- 测试集与 BCP 相同：20 个病人的舒张末期和收缩末期，共 40 个体数据。
- 四类为背景、右心室、心肌、左心室。代码里的 `--num_classes 3` 是三个前景类，背景由模型额外输出。
- ViT-B 预训练、LoRA rank 5、只微调编码器里 q 和 v 的低秩支路，再训练 mask decoder。
- 300 epoch，AdamW，损失是 `0.9 * Dice + 0.1 * CE`。
- 训练增强包括旋转、弹性形变和缩放。
- 指标是 Dice、Jaccard、95HD、ASD。95HD 和 ASD 按体素计算，和论文 “in voxel” 一致。

论文 Table 2 在 5% 标注下的结果是 Dice 88.68、Jaccard 80.13、95HD 1.87、ASD 0.58。

HF-SAM 的 mask decoder 只实现了 224 和 512。ACDC 切片按 BCP 存成 **256×256**，读入时再缩放到 **512×512**。测试时把预测缩回 256 后计算指标。

SAM 权重和 ACDC 数据不在这个仓库里。放到服务器上之后，用下面的路径参数指过去，或者复制到默认位置。

## 环境

```bash
conda create -n hfsam python=3.9 -y
conda activate hfsam
pip install torch torchvision
pip install -r requirements.txt
```

## 权重和数据

SAM ViT-B 权重默认读 `checkpoints/sam_vit_b_01ec64.pth`。

如果服务器上已经是 BCP 或 SSL4MIS 预处理好的 ACDC（里面有 `data/slices`），直接转换：

```bash
python datasets/prepare_acdc.py --src /path/to/ACDC --out ./data/ACDC
```

如果是官方 NIfTI（每个 `patientXXX` 目录里有 `Info.cfg`），用同一条命令。脚本会做逐体 min-max 归一化，并把每个切片缩放到 256。

已经是 `train_npz/*.npz` 和 `test_vol_h5/*.npy.h5` 时不用再预处理，训练和测试时把这两个目录传进去即可。

划分名单：

- `lists/lists_ACDC/train.txt`：BCP 5% 的 68 张切片
- `lists/lists_ACDC/test_vol.txt`：BCP 测试集的 40 个体数据

## 训练

```bash
ROOT_PATH=/path/to/ACDC/train_npz \
CKPT=/path/to/sam_vit_b_01ec64.pth \
bash train_acdc.sh
```

单卡显存不够时可以减小 batch。论文的学习率对应两张卡、每卡 batch 8。

权重写到：

`output/ACDC_512_pretrain_vit_b_epo300_bs8_lr0.005_s2345/epoch_299.pth`

每 25 个 epoch 也会保存一次。

## 测试

```bash
VOLUME_PATH=/path/to/ACDC/test_vol_h5 \
CKPT=/path/to/sam_vit_b_01ec64.pth \
LORA_CKPT=output/ACDC_512_pretrain_vit_b_epo300_bs8_lr0.005_s2345/epoch_299.pth \
bash test_acdc.sh
```

日志在 `output/test_acdc/test_log/log.txt`。对照论文时看 `mean_dice`、`mean_jaccard`、`mean_hd95`、`mean_asd`。类别顺序是右心室、心肌、左心室。
