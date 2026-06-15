# Global-Attention-fused-Image-Cropping

This is the official repository for the following paper:

> **Global Attention-fused Image Cropping with Attention-guided and Global-aligned Crop Evaluator** [[arxiv]](link)
>
> Haotian Yang, Zhile Yang, Mubai Li, Kin-Man Lam, Senior Member, IEEE, Xin Sun, Senior Member, IEEE<br>
> 

Our study focuses on image cropping which aims to  improve the aesthetic quality of an image by capturing important content. To this end, we propose Global Attention-Fused Image Cropping (GAFIC), a novel framework, to address the issues of coarse attention distribution and poor perception of regions near cropping boundaries during feature representation. As illustrated in the figure below, the proposed framework is composed of two key components: Attention-Guided Feature Fusion (AGFF) and Global-Aligned Crop Evaluator (GACE). AGFF generates one global feature to represent
the importance of each local region. GACE aligns and fuses the features of the cropping regions with the global feature to make it sensitive to the boundary of the cropping box.

<div align="center">
  <img src='https://github.com/AIVRC/GAFIC/blob/main/figures/pipeline.png' align="center" width=800>
</div>

## Results

In the below figure, we present the existing state-of-the-art methods side by side with our method, which demonstrates that our method outperforms other existing methods in terms of expression of the importance of different local regions and perception ability of the boundary areas of the cropping boxes. For images with clear objects in columns (A), (D), and (E), our results on different types of images are close to the true values. For example, foot movement is truncated by VEN [36] when a person is in the center of the image (A), while our method retains the details of the foot movement while highlighting the object.

<div align="center">
  <img src='https://github.com/AIVRC/GAFIC/blob/main/figures/qaulitative_comparison.png' align="center" width=800>
</div>


## Usage

Here we not only release the code of our method, but also provide the selected human-centric samples in these frequently used image cropping datasets, 
as well as their human bounding boxes under the folder 
[``human_bboxes``](link).

1. Download the source code and related image cropping datasets including CPC, GAICD datasets. 
[``CPC``](https://www3.cs.stonybrook.edu/~cvl/projects/wei2018goods/VPN_CVPR2018s.html)
[``GAICD``](https://github.com/HuiZeng/Grid-Anchor-based-Image-Cropping).


2. Change the pathes to above datasets and annotation files in ``config_GAICD.py`` and ``config_CPC.py``.

3. Run ``generate_pseudo_heatmap_GAFIC.py`` to generate pseudo heatmaps for GAICD or CPC dataset. 

4. Install the RoI&RoDAlign libraries following the instruction of [GAICD](https://github.com/HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch).

5. Run ``train_GAFIC.py`` to train a new model on GAICD dataset (*resp.*, CPC dataset).

### Requirements
Please see [``requirement.txt``](./requirements.txt).

## Acknowledgement<a name="codesource"></a> 

This implementation borrows from [GAICD](https://github.com/HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch).
