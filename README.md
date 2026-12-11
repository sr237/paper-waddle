# Paper Implementations

A collection of implementations of foundational research papers in Deep Learning, Computer Vision, Generative Models, and Reinforcement Learning. Each implementation explores the core architecture, underlying concepts, and techniques proposed in the original research.

## 1. Convolutional Neural Networks & Computer Vision

### AlexNet
[Paper](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/alexnet/alexnet.py)

- Introduced a deep CNN architecture that significantly improved image classification performance in the ImageNet challenge.
- Uses ReLU activations, overlapping max pooling, dropout, and data augmentation to improve training and generalization.
- Demonstrated the effectiveness of GPU-accelerated deep learning for large-scale visual recognition.

### VGGNet
[Paper](https://arxiv.org/abs/1409.1556) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/vggnet/vggnet.py)

- Explores the impact of increasing CNN depth using small 3×3 convolution filters.
- Uses a uniform architecture consisting of stacked convolutions, ReLU activations, and max-pooling layers.
- Demonstrates that deeper networks can learn more expressive hierarchical image representations.

### Network in Network (NiN)
[Paper](https://arxiv.org/abs/1312.4400) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/nin/nin.py)

- Introduces MLP Convolution layers that use 1×1 convolutions to increase the nonlinearity of feature representations.
- Replaces traditional fully connected classification layers with Global Average Pooling.
- Improves feature abstraction while reducing dependence on large fully connected layers.

### Inception V1 (GoogLeNet)
[Paper](https://arxiv.org/abs/1409.4842) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/inception/v1.py)

- Introduces the Inception module, which processes features using parallel 1×1, 3×3, 5×5 convolutions and pooling operations.
- Uses 1×1 convolutions for dimensionality reduction to control computational complexity.
- Enables deeper and wider networks while maintaining computational efficiency.

### Inception V2
[Paper](https://arxiv.org/abs/1502.03167v3) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/inception/v2.py)

- Introduces Batch Normalization to stabilize and accelerate neural network training.
- Explores factorized convolutions to reduce computational cost.
- Improves training efficiency and allows deeper architectures to converge more effectively.

### Inception V4
[Paper](https://arxiv.org/abs/1602.07261) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/inception/v4.py)

- Introduces a more streamlined Inception architecture with carefully designed Inception-A, B, and C modules.
- Uses specialized reduction blocks to decrease spatial dimensions while expanding feature depth.
- Improves image recognition performance through a deeper and more computationally optimized architecture.

### ResNet (Residual Networks)
[Paper](https://arxiv.org/abs/1512.03385) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/resnet/resnet.py)

- Introduces residual learning through shortcut connections that allow layers to learn residual mappings.
- Uses identity shortcuts to improve gradient flow and address the degradation problem in very deep networks.
- Enables the successful training of extremely deep CNN architectures, including ResNet-50, ResNet-101, and ResNet-152.

### Inception-ResNet
[Paper](https://arxiv.org/abs/1602.07261) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/inception/inception-resnet.py)

- Combines Inception modules with residual connections to leverage multi-scale feature extraction and residual learning.
- Uses 1×1 convolutions to scale residual representations before adding them to shortcut connections.
- Improves training convergence and computational efficiency in deep Inception-based architectures.

### ResNeXt
[Paper](https://arxiv.org/abs/1611.05431) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/resnext/resnext.py)

- Introduces cardinality as a key architectural dimension alongside network depth and width.
- Uses grouped convolutions to process multiple parallel transformation paths within a residual block.
- Achieves improved representational capacity without significantly increasing architectural complexity.

### DenseNet
[Paper](https://arxiv.org/abs/1608.06993) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/densenet/densenet.py)

- Introduces dense connectivity, where each layer receives feature maps from all preceding layers.
- Encourages feature reuse and improves gradient propagation through direct connections.
- Reduces parameter requirements compared with conventional CNN architectures of similar depth.

### Neural Style Transfer
[Paper](https://arxiv.org/abs/1508.06576) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/nst/nst.py)

- Uses pretrained CNN features to separate the content and style representations of images.
- Employs Gram matrices to capture correlations between feature maps and represent artistic style.
- Optimizes a generated image using content and style losses to combine the content of one image with the artistic style of another.

## 2. Object Detection & Image Segmentation

### R-CNN
[Paper](https://arxiv.org/abs/1311.2524) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/rcnn/main.py)

- Introduces Region-based CNNs for object detection using approximately 2,000 selective search region proposals.
- Extracts CNN features from proposed regions and classifies them using class-specific SVMs.
- Demonstrates how deep CNN feature representations can significantly improve object detection accuracy.

### YOLO v1
[Paper](https://arxiv.org/abs/1506.02640) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/yolo)

- Introduces object detection as a single regression problem that directly predicts bounding boxes and class probabilities.
- Divides an image into an S×S grid, with each grid cell predicting bounding boxes and confidence scores.
- Enables real-time object detection through a single forward pass of the network.

### U-Net
[Paper](https://arxiv.org/abs/1505.04597) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/unet/models/unet.py)

- Introduces an encoder-decoder architecture with a symmetric U-shaped structure for biomedical image segmentation.
- Uses skip connections to transfer high-resolution spatial information from encoder layers to decoder layers.
- Enables precise pixel-level segmentation, even with relatively small training datasets.

### Attention U-Net
[Paper](https://arxiv.org/abs/1804.03999) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/unet/models/attention_unet.py)

- Integrates attention gates into U-Net to selectively emphasize relevant spatial features.
- Suppresses irrelevant background information while preserving important anatomical structures.
- Improves localization of target regions in medical image segmentation tasks.

### Residual U-Net
[Paper](https://arxiv.org/abs/1711.10684) | [Code](https://github.com/0xMukesh/MoNuSeg-Net/blob/main/src/models/unet.py)

- Combines the U-Net encoder-decoder structure with residual blocks.
- Uses shortcut connections to improve gradient propagation and feature learning.
- Supports deeper segmentation architectures while maintaining spatial information through skip connections.

### Squeeze-and-Excitation Networks (SENet)
[Paper](https://arxiv.org/abs/1709.01507v4) | [Code](https://github.com/0xMukesh/MoNuSeg-Net/blob/main/src/models/unet.py)

- Introduces channel attention through Squeeze-and-Excitation blocks.
- Uses global average pooling to summarize channel information and fully connected layers to learn channel-wise importance weights.
- Adaptively recalibrates feature channels to improve the representational power of CNNs.

## 3. Generative Adversarial Networks

### Generative Adversarial Networks (GAN)
[Paper](https://arxiv.org/pdf/1406.2661) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/gan/gan.py)

- Introduces an adversarial learning framework consisting of a Generator and a Discriminator.
- The Generator learns to produce realistic synthetic samples, while the Discriminator distinguishes generated samples from real data.
- Trains both networks through a minimax optimization objective to learn the underlying data distribution.

### Deep Convolutional GAN (DCGAN)
[Paper](https://arxiv.org/pdf/1511.06434v2) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/dcgan/main.py)

- Introduces architectural guidelines for stabilizing GAN training using convolutional neural networks.
- Uses strided convolutions, Batch Normalization, and ReLU/LeakyReLU activations instead of traditional pooling and fully connected layers.
- Demonstrates the ability of GANs to learn hierarchical visual representations and generate realistic images.

### Wasserstein GAN (WGAN)
[Paper](https://arxiv.org/pdf/1701.07875v3) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/wgan/main.py)

- Replaces the conventional GAN objective with the Wasserstein-1 distance to provide a more meaningful training signal.
- Uses a Critic instead of a traditional Discriminator to estimate the Wasserstein distance between real and generated distributions.
- Addresses vanishing gradients and improves training stability through weight clipping to enforce the Lipschitz constraint.

### WGAN-GP
[Paper](https://arxiv.org/abs/1704.00028v3) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/wgan-gp/main.py)

- Improves WGAN by replacing weight clipping with a gradient penalty.
- Enforces the Lipschitz constraint by penalizing deviations of the Critic's gradient norm from 1.
- Provides more stable GAN training and better convergence across different architectures and datasets.

### Conditional GAN (cGAN)
[Paper](https://arxiv.org/abs/1411.1784v1) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/cgan/main.py)

- Extends GANs by conditioning both the Generator and Discriminator on additional information such as class labels.
- Enables controlled generation of samples belonging to specified categories or satisfying given conditions.
- Supports applications such as class-specific image generation and conditional image synthesis.

## 4. Reinforcement Learning

### Using the Cross-Entropy Method for Policy Search
[Paper](https://cdn.aaai.org/ICML/2003/ICML03-068.pdf) | [Code](https://github.com/sr237/paper-waddle/blob/main/src/rl/cartpole_cross_entropy_method.py)

- Introduces a probabilistic optimization approach for finding effective policies in reinforcement learning environments.
- Iteratively samples candidate policies, evaluates their performance, and selects the top-performing (elite) samples.
- Updates the policy distribution using elite samples to progressively improve expected rewards in environments such as CartPole.

---

## Learning Objectives

Through these implementations, the project explores:

- **CNN Architectures:** Convolution, pooling, residual learning, dense connectivity, and attention mechanisms.
- **Computer Vision:** Image classification, object detection, image segmentation, and neural style transfer.
- **Generative Modeling:** Adversarial learning, conditional generation, Wasserstein distance, and gradient penalties.
- **Reinforcement Learning:** Policy optimization, probabilistic sampling, and reward-based learning.

The goal is to understand the mathematical foundations and architectural design decisions behind influential research papers by implementing their core ideas from scratch.
