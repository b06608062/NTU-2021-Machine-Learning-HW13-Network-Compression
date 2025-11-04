# Network Compression

## Overview

This project focuses on **Network Compression**, aiming to build a compact student model capable of replicating the performance of a larger teacher model on the **Food-11** image classification task. The objective is to maintain a total parameter count of **no more than 100,000** while preserving high accuracy. By combining **Knowledge Distillation**, **pseudo-labeling**, and a **MobileNet-inspired lightweight architecture**, the student network efficiently learns from both labeled and unlabeled data, achieving strong performance with minimal computational cost.

<img src="https://i.imgur.com/RTnA2vw.png">

### Dataset Summary

The dataset used in this homework is a **modified version of Food-11**:

- **Training Set:** 280 labeled images per class + 6786 unlabeled images
- **Validation Set:** 60 labeled images per class
- **Testing Set:** 3347 unlabeled images
- 📦 [food-11.zip](https://drive.google.com/file/d/1PyzVx1cyBTpfQwyEfsrYwKMZyF2f91qg/view?usp=sharing)
- 📦 [teacher_net.ckpt](https://drive.google.com/file/d/1FFUKR8xVGvS6o5gZUDfDIy0kTivIjbvc/view?usp=share_link)
- 👍 [MyTeacherNet](https://drive.google.com/file/d/14P2lhloEd3GRtevivkVwRhJegVCYK02b/view?usp=share_link)

This work was part of the [ML2021 Spring – HW3 Kaggle Competition](https://www.kaggle.com/competitions/ml2021spring-hw13).

---

## Experiment Setup

### Model Architecture

We designed the student model based on the **MobileNet** concept, integrating **Group**, **Depthwise**, and **Pointwise Convolutions** to efficiently reduce computation and achieve only **97,899 parameters**, well below the **100,000** limit.

<img src="https://i.imgur.com/4K9edbu.png">

```python
class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()

        self.cnn = nn.Sequential(
            # in:  (B, 3, 128, 128)
            nn.Conv2d(3, 64, 3, 2, 1),  # -> (B, 64, 64, 64)
            nn.BatchNorm2d(64),  # -> (B, 64, 64, 64)
            nn.ReLU(),  # -> (B, 64, 64, 64)
            nn.Conv2d(64, 32, 3, 1, 1, groups=32),  # grouped conv -> (B, 32, 64, 64)
            nn.BatchNorm2d(32),  # -> (B, 32, 64, 64)
            nn.ReLU(),  # -> (B, 32, 64, 64)
            nn.Conv2d(32, 64, 1),  # pointwise conv -> (B, 64, 64, 64)
            nn.BatchNorm2d(64),  # -> (B, 64, 64, 64)
            nn.ReLU(),  # -> (B, 64, 64, 64)
            nn.Conv2d(
                64, 64, 3, 2, 1, groups=64
            ),  # depthwise stride=2 -> (B, 64, 32, 32)
            nn.BatchNorm2d(64),  # -> (B, 64, 32, 32)
            nn.ReLU(),  # -> (B, 64, 32, 32)
            nn.Conv2d(64, 128, 1),  # pointwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 3, 1, 1, groups=128),  # depthwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 1),  # pointwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 3, 1, 1, groups=128),  # depthwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 1),  # pointwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 3, 1, 1, groups=128),  # depthwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(128, 128, 1),  # pointwise -> (B, 128, 32, 32)
            nn.BatchNorm2d(128),  # -> (B, 128, 32, 32)
            nn.ReLU(),  # -> (B, 128, 32, 32)
            nn.Conv2d(
                128, 128, 3, 2, 1, groups=128
            ),  # depthwise stride=2 -> (B, 128, 16, 16)
            nn.BatchNorm2d(128),  # -> (B, 128, 16, 16)
            nn.ReLU(),  # -> (B, 128, 16, 16)
            nn.Conv2d(128, 192, 1),  # pointwise -> (B, 192, 16, 16)
            nn.BatchNorm2d(192),  # -> (B, 192, 16, 16)
            nn.ReLU(),  # -> (B, 192, 16, 16)
            nn.AdaptiveAvgPool2d((1, 1)),  # -> (B, 192, 1, 1)
        )
        self.fc = nn.Sequential(
            nn.Linear(192, 11),  # -> (B, 11)
        )

    def forward(self, x):
        # x: (B, 3, 128, 128)
        out = self.cnn(x)  # -> (B, 192, 1, 1)
        out = out.view(out.size(0), -1)  # -> (B, 192)
        return self.fc(out)  # -> (B, 11)
```

### Hyperparameters

- **Epochs**: 1000
- **Batch Size**: 128
- **Learning Rate**: 1e−2
- **Optimizer**: `Adam`
- **Loss Function**: Knowledge Distillation (`α=0.5`, `T=20`)

### Learning Curve (Accuracy)

![This is an image](./learning_curve.png)

---

## Techniques Used

### Data Augmentation

Applied standard image augmentations such as random crop, color jitter, affine transform, and flip to improve generalization.

### Strong Teacher Model (MyTeacherNet)

A high-performing teacher model trained from HW3 with around **90% accuracy** was used to guide the student through soft targets and pseudo-label generation.

### Pseudo-Labeling

Unlabeled samples with high-confidence teacher predictions (threshold = 0.9) were assigned pseudo-labels and merged into the training data to increase sample diversity.

### Lightweight Architecture Design

Inspired by **MobileNet**, we used **Group**, **Depthwise**, and **Pointwise Convolutions** to drastically reduce parameter count (97,899 total) while maintaining representational power.

![This is an image](./GC.png)
![This is an image](./DCPC.png)

### Knowledge Distillation (KD)

The student model learned from both ground truth labels and the teacher’s softened logits, combining `CrossEntropy` and temperature-scaled `KLDivLoss` for effective knowledge transfer.
A **large temperature value (T = 20)** was applied to smooth the teacher’s output distribution, preventing the **teacher network from dominating** the learning process and allowing the student to capture softer class relationships more effectively.

### Large Learning Rate, Batch Size, and Extended Training Epochs

The training was configured with a relatively **large learning rate (1e−2)**, **batch size (128)**, and **1000 epochs** to ensure thorough convergence of the compact model.

### Gradient Clipping

Used `max_norm=10` to stabilize gradients and prevent explosion during backpropagation.

### Model Checkpointing

Automatically saved the model achieving the best validation accuracy, ensuring optimal weights were preserved for testing.

---

## Results

| Metric               | Score       |
| :------------------- | :---------- |
| **Public Accuracy**  | **0.84408** |
| **Private Accuracy** | **0.84339** |
| **Leaderboard Rank** | **2 / 590** |

![This is an image](./result.png)
