# Face Verification with Ensemble Siamese Networks

## Overview
This project implements a sophisticated face verification system using an ensemble Siamese network architecture. The system is designed to verify whether two face images belong to the same person, even when one image contains various distortions (blur, fog, low light, rain, salt-and-pepper noise).

## Project Structure
```
Innovative Project/
├── README.md
├── requirements.txt
├── src/
│   ├── TASK_B_COLAB_FILE.ipynb
│   └── data/
│       ├── Innovation_reference/    # Clean reference images
│       └── Innovation_distortion/   # Distorted test images
```

## Dataset
- **Reference Images**: Clean, high-quality face images stored in `Innovation_reference/`
- **Distorted Images**: Various distorted versions of the reference images with:
  - Blur effects (`__blurry.jpg`)
  - Foggy conditions (`__foggy.jpg`)
  - Low light conditions (`__lowlight.jpg`)
  - Rain effects (`__rainy.jpg`)
  - Salt-and-pepper noise (`__saltpepper.jpg`)

## Model Architecture

### Ensemble Siamese Network Block Diagram

```
                    Input Pair: (Image A, Image B)
                           ↓              ↓
                    [160×160×1]    [160×160×1]
                           ↓              ↓
                    ┌─────────────────────────────────┐
                    │    Shared Embedding Network     │
                    │                                 │
                    │  ┌─────────────────────────────┐│
                    │  │     Stream 1: Simple CNN    ││
                    │  │ Conv2D(64,10×10) → MaxPool  ││
                    │  │ Conv2D(128,7×7) → MaxPool   ││
                    │  │ Conv2D(128,4×4) → Flatten   ││
                    │  └─────────────────────────────┘│
                    │                                 │
                    │  ┌─────────────────────────────┐│
                    │  │    Stream 2: ResNet50       ││
                    │  │ Grayscale → RGB (3-channel) ││
                    │  │ ResNet50(pretrained) → Pool ││
                    │  │ (Feature extraction only)   ││
                    │  └─────────────────────────────┘│
                    │                                 │
                    │  ┌─────────────────────────────┐│
                    │  │  Stream 3: FaceNet-like     ││
                    │  │ Conv2D(32,3×3) → GlobalPool ││
                    │  │ Dense(128) → ReLU           ││
                    │  └─────────────────────────────┘│
                    │                                 │
                    │       Concatenate Streams       │
                    │       Dense(256, ReLU)         │
                    │      [256-dim embeddings]       │
                    └─────────────────────────────────┘
                           ↓              ↓
                    Embedding A    Embedding B
                           ↓              ↓
                    ┌─────────────────────────────────┐
                    │      Distance Computation       │
                    │    L1 Distance: |emb_A - emb_B| │
                    └─────────────────────────────────┘
                                     ↓
                    ┌─────────────────────────────────┐
                    │     Final Classification        │
                    │    Dense(1, sigmoid)           │
                    │    Output: [0,1] similarity    │
                    └─────────────────────────────────┘
                                     ↓
                              Same/Different Person
```

### Architecture Details

#### Ensemble Embedding Network
The core of the system is an ensemble embedding network that combines three different feature extraction streams:

1. **Simple CNN Stream**:
   - Conv2D(64, 10×10) + ReLU → MaxPooling2D
   - Conv2D(128, 7×7) + ReLU → MaxPooling2D  
   - Conv2D(128, 4×4) + ReLU → Flatten

2. **ResNet50 Stream**:
   - Converts grayscale to RGB by channel replication
   - Uses pretrained ResNet50 (ImageNet weights, frozen)
   - Global average pooling for feature extraction

3. **FaceNet-inspired Stream**:
   - Conv2D(32, 3×3) + ReLU
   - GlobalAveragePooling2D
   - Dense(128) + ReLU

#### Siamese Architecture
- **Twin Networks**: Both input images pass through the same shared embedding network
- **Distance Metric**: L1 (Manhattan) distance between embeddings
- **Final Decision**: Single Dense layer with sigmoid activation

## Features

### Image Preprocessing Pipeline
```python
def load_and_preprocess_image(path):
    # Load and resize to 160×160
    # Apply median blur (salt-pepper noise reduction)
    # Apply Gaussian blur (light smoothing)
    # Convert to grayscale
    # Normalize to [0,1] range
    # Add channel dimension for CNN input
```

### Data Generation Strategy
- **Positive Pairs**: Reference image + corresponding distorted image (same identity)
- **Negative Pairs**: Reference image + distorted image from different identity (2 random negatives per positive)
- **Label**: 1 for same person, 0 for different persons

### Training Configuration
- **Optimizer**: Adam
- **Loss Function**: Binary Cross-entropy
- **Batch Size**: 16
- **Epochs**: 20
- **Train/Validation Split**: 80/20

## Evaluation Metrics

### Binary Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the Receiver Operating Characteristic curve

### Identity Verification Metrics
- **Top-1 Accuracy**: Percentage of distorted images correctly matched to their reference identity
- **Macro-averaged F1**: Average F1 score across all identities

## Usage

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Training the Model
Run the notebook cells in sequence:
1. Import dependencies and set up paths
2. Load and preprocess images
3. Generate training pairs
4. Build and compile the Siamese network
5. Train the model
6. Evaluate performance

### 3. Model Inference

#### Single Image Verification
```python
predict_identity_from_input(model)
# Prompts for test image path and finds best matching reference
```

#### Pair Verification
```python
verify_pair(img1_path, img2_path, model, threshold=0.5)
# Directly compares two specific images
```

## Key Components

### Functions Overview
- `load_and_preprocess_image()`: Image preprocessing pipeline
- `get_identity_name()`: Extracts identity from filename
- `generate_pairs()`: Creates positive/negative training pairs
- `build_embedding_model()`: Constructs ensemble embedding network
- `build_siamese_network()`: Builds complete Siamese architecture
- `evaluate_top1_and_macro_f1()`: Identity-level evaluation
- `predict_identity_from_input()`: Interactive identity prediction
- `verify_pair()`: Pairwise similarity verification

### Model Components
- **Input Shape**: (160, 160, 1) - Grayscale images
- **Embedding Dimension**: 256 features
- **Output**: Single probability score [0,1]

## Performance Characteristics

### Robust to Distortions
The ensemble architecture is specifically designed to handle:
- Blur and focus issues
- Environmental conditions (fog, rain)
- Lighting variations
- Noise corruption

### Multi-stream Learning
- **CNN Stream**: Learns local patterns and textures
- **ResNet Stream**: Leverages pre-trained ImageNet features
- **FaceNet Stream**: Focuses on facial structure

## Dependencies
```
tensorflow >= 2.x
numpy
pandas
scikit-learn
matplotlib
seaborn
keras
jupyter
Pillow
tqdm
opencv-python
```

## Future Enhancements
1. **Data Augmentation**: Add rotation, scaling, brightness variations
2. **Architecture Improvements**: Attention mechanisms, deeper networks
3. **Loss Functions**: Triplet loss, contrastive loss alternatives
4. **Threshold Optimization**: Automated threshold selection
5. **Real-time Inference**: Model optimization for deployment

## Note
This implementation focuses on grayscale face verification with robust distortion handling. The ensemble approach provides multiple complementary feature representations for improved accuracy across various challenging conditions.
