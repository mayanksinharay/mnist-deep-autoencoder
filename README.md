# 🧠 MNIST Deep Autoencoder

A TensorFlow/Keras implementation of a **dense autoencoder for MNIST image reconstruction**.

This project demonstrates how an autoencoder can learn a compact representation of handwritten digits and reconstruct the original images from that latent representation.

The complete pipeline covers:

**MNIST Dataset → Normalization → Encoder → Latent Representation → Decoder → Reconstruction → Visualization**

---

## 📌 Project Overview

Autoencoders are a type of neural network designed to learn an efficient representation of input data.

Unlike traditional supervised classification models, an autoencoder does not require class labels. Instead, it learns by attempting to reconstruct its own input.

In this project:

* The **Encoder** compresses a `28 × 28` MNIST image into a lower-dimensional latent vector.
* The **Latent Space** stores a compact representation of the image.
* The **Decoder** reconstructs the original image from the latent representation.
* **Mean Squared Error (MSE)** is used to measure reconstruction quality.
* The reconstructed images are visually compared with the original images.

---

## 🎯 Objectives

The primary objectives of this project are to:

1. Understand the fundamental architecture of an autoencoder.
2. Implement an encoder-decoder architecture using TensorFlow/Keras.
3. Learn a compressed latent representation of image data.
4. Train the network using reconstruction loss.
5. Evaluate reconstruction performance on unseen MNIST images.
6. Visualize the difference between original and reconstructed images.

---

## 🏗️ Architecture

The model consists of two major components:

### Encoder

The encoder transforms the input image into a compact latent representation.

```text
Input Image
   │
   │ 28 × 28 × 1
   ▼
Flatten
   │
   │ 784
   ▼
Dense Layer
   │
   │ 64-dimensional latent vector
   ▼
Latent Representation
```

### Decoder

The decoder attempts to reconstruct the original image from the latent representation.

```text
Latent Representation
        │
        │ 64
        ▼
   Dense Layer
        │
        │ 784
        ▼
   Reshape Layer
        │
        │ 28 × 28
        ▼
Reconstructed Image
```

### Complete Architecture

```text
                 AUTOENCODER

        ┌─────────────────────────┐
        │      Input Image        │
        │       28 × 28 × 1       │
        └────────────┬────────────┘
                     │
                     ▼
              ┌─────────────┐
              │   Flatten   │
              │    784      │
              └──────┬──────┘
                     │
                     ▼
              ┌─────────────┐
              │ Dense (64)  │
              │    ReLU     │
              └──────┬──────┘
                     │
                     ▼
              ┌─────────────┐
              │    LATENT   │
              │  SPACE (64) │
              └──────┬──────┘
                     │
                     ▼
              ┌─────────────┐
              │ Dense (784) │
              │   Sigmoid   │
              └──────┬──────┘
                     │
                     ▼
              ┌─────────────┐
              │   Reshape   │
              │   28 × 28   │
              └──────┬──────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │   Reconstructed Image   │
        │       28 × 28           │
        └─────────────────────────┘
```

---

## 🔬 Model Configuration

| Component           | Configuration      |
| ------------------- | ------------------ |
| Dataset             | MNIST              |
| Input Size          | `28 × 28 × 1`      |
| Flattened Input     | `784`              |
| Latent Dimension    | `64`               |
| Encoder Activation  | ReLU               |
| Decoder Activation  | Sigmoid            |
| Reconstruction Loss | Mean Squared Error |
| Optimizer           | Adam               |
| Epochs              | 10                 |
| Training Mode       | Unsupervised       |
| Framework           | TensorFlow / Keras |

---

## 📂 Dataset

This project uses the **MNIST handwritten digit dataset**.

MNIST contains grayscale images of handwritten digits from `0` to `9`.

Each image has dimensions:

```text
28 × 28 pixels
```

The pixel values are originally represented in the range:

```text
0 – 255
```

They are normalized to:

```text
0 – 1
```

using:

```python
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
```

Since this is an autoencoder, the labels are not required.

The training objective is simply:

```text
Input Image → Model → Reconstructed Image
```

Therefore:

```python
autoencoder.fit(x_train, x_train)
```

is used instead of the usual:

```python
model.fit(x_train, y_train)
```

---

## 🧩 Implementation Details

### 1. Loading the Dataset

```python
(x_train, _), (x_test, _) = mnist.load_data()
```

The underscore `_` represents the labels, which are intentionally ignored.

---

### 2. Data Normalization

Pixel values are converted from integers in `[0, 255]` to floating-point values in `[0, 1]`.

```python
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
```

This improves numerical stability during training.

---

### 3. Input Reshaping

The original MNIST images have shape:

```text
28 × 28
```

The neural network expects an explicit channel dimension:

```text
28 × 28 × 1
```

Therefore:

```python
x_train = np.reshape(x_train, (len(x_train), 28, 28, 1))
x_test = np.reshape(x_test, (len(x_test), 28, 28, 1))
```

---

### 4. Encoder

The encoder consists of:

```python
layers.Flatten()
layers.Dense(64, activation='relu')
```

The `Flatten` layer converts:

```text
28 × 28 × 1
```

into:

```text
784
```

The Dense layer then compresses these 784 values into a **64-dimensional latent representation**.

This means the network attempts to represent the essential information contained in the image using only 64 learned features.

---

### 5. Decoder

The decoder contains:

```python
layers.Dense(28 * 28, activation='sigmoid')
layers.Reshape((28, 28))
```

The Dense layer reconstructs 784 pixel values.

The `sigmoid` activation is appropriate because the input images have been normalized to `[0, 1]`.

The output is then reshaped back into:

```text
28 × 28
```

---

## 📉 Loss Function

The model uses **Mean Squared Error (MSE)**:

```python
loss=losses.MeanSquaredError()
```

Conceptually:

[
MSE = \frac{1}{N}\sum_{i=1}^{N}(x_i-\hat{x}_i)^2
]

where:

* (x_i) = original pixel value
* (\hat{x}_i) = reconstructed pixel value
* (N) = number of pixels

The objective of training is therefore to minimize the difference between the original and reconstructed images.

---

## ⚙️ Training

The model is compiled using the Adam optimizer:

```python
autoencoder.compile(
    optimizer='adam',
    loss=losses.MeanSquaredError()
)
```

Training is performed using the original images as both input and target:

```python
autoencoder.fit(
    x_train,
    x_train,
    epochs=10,
    shuffle=True,
    validation_data=(x_test, x_test)
)
```

This is the defining characteristic of the autoencoder training setup.

---

## 🖼️ Reconstruction Results

After training, the test images are first passed through the encoder:

```python
encoded_imgs = autoencoder.encoder(x_test).numpy()
```

The latent representations are then passed through the decoder:

```python
decoded_imgs = autoencoder.decoder(encoded_imgs).numpy()
```

Finally, original and reconstructed images are displayed side by side.

```text
┌───────────────────────────────────────────┐
│             Original Images               │
├───────────────────────────────────────────┤
│             Reconstructed Images           │
└───────────────────────────────────────────┘
```

A successful autoencoder should reconstruct the overall structure of each handwritten digit while potentially losing some fine-grained pixel information.

---

## 📊 Expected Learning Behavior

During training, the reconstruction loss should generally decrease as the model learns increasingly useful representations of the MNIST images.

Early in training:

```text
Latent representation → Poor reconstruction
```

Later in training:

```text
Latent representation → Better reconstruction
```

The reconstruction quality depends on factors such as:

* Latent-space dimensionality
* Number of training epochs
* Network architecture
* Optimizer
* Learning rate
* Reconstruction loss

---

## 🧠 Why 64 Latent Dimensions?

The original image contains:

```text
28 × 28 = 784
```

pixel values.

The encoder compresses this into:

```text
64
```

values.

Therefore, the model learns:

```text
784-dimensional input
        ↓
64-dimensional representation
        ↓
784-dimensional reconstruction
```

The latent representation is therefore approximately **12.25× smaller** than the flattened input.

This compression forces the network to learn meaningful features rather than simply memorizing the input pixels.

---

## 🔍 What This Project Demonstrates

This seemingly simple project introduces several important deep-learning concepts:

### Representation Learning

The model automatically learns useful features from raw image data.

### Dimensionality Reduction

The encoder compresses the original 784-dimensional representation into a 64-dimensional latent space.

### Unsupervised Learning

No class labels are required during training.

### Encoder-Decoder Architecture

The project establishes the foundation for more advanced architectures such as:

* Convolutional Autoencoders
* Denoising Autoencoders
* Variational Autoencoders (VAEs)
* Image compression models
* Anomaly detection systems

---

## 🚀 Future Improvements

This implementation intentionally starts with a simple dense architecture. Several improvements can make the project significantly more powerful.

### 1. Convolutional Autoencoder

Replace the Flatten/Dense architecture with convolutional layers to preserve spatial information.

```text
Image
 ↓
Conv2D
 ↓
Conv2D
 ↓
Latent Representation
 ↓
Conv2DTranspose
 ↓
Reconstructed Image
```

### 2. Experiment With Latent Dimensions

Compare:

```text
8 → 16 → 32 → 64 → 128 → 256
```

and analyze the trade-off between compression and reconstruction quality.

### 3. Denoising Autoencoder

Add noise to the input while keeping the clean image as the target:

```text
Noisy Image → Autoencoder → Clean Image
```

### 4. Variational Autoencoder

Extend the architecture into a VAE and learn a structured probabilistic latent space.

### 5. Latent-Space Visualization

Use PCA or t-SNE to visualize the learned latent representations.

### 6. Quantitative Evaluation

Add metrics such as:

* MSE
* MAE
* PSNR
* SSIM

to evaluate reconstruction quality.

---

## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/mnist-deep-autoencoder.git
cd mnist-deep-autoencoder
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Run the Python implementation:

```bash
python autoencoder.py
```

If you are using Google Colab or Jupyter Notebook, the cells can be executed sequentially.

The MNIST dataset will be automatically downloaded through Keras when required.

---

## 📁 Recommended Repository Structure

```text
mnist-deep-autoencoder/
│
├── autoencoder.py
├── requirements.txt
├── .gitignore
├── README.md
│
└── outputs/
    └── reconstruction.png
```

If you use a Jupyter/Colab notebook, an alternative structure is:

```text
mnist-deep-autoencoder/
│
├── notebooks/
│   └── mnist_autoencoder.ipynb
│
├── outputs/
│   └── reconstruction.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📚 Concepts Covered

```text
Deep Learning
│
├── Neural Networks
├── TensorFlow
├── Keras
├── Autoencoders
│   ├── Encoder
│   ├── Latent Space
│   └── Decoder
├── Representation Learning
├── Dimensionality Reduction
├── Unsupervised Learning
├── Reconstruction Loss
└── Image Reconstruction
```

---

## 👨‍💻 Author

**Mayank Sinharay**

B.Tech Computer Science & Engineering
IIIT Kalyani

Interested in:

* Deep Learning
* Computer Vision
* Artificial Intelligence
* Machine Learning
* Research & Applied AI

---

## ⭐ Acknowledgements

This project uses the **MNIST dataset** provided through the TensorFlow/Keras dataset API.

Built using:

* Python
* NumPy
* Matplotlib
* TensorFlow
* Keras

---

## 📄 License

This project is intended for educational and research purposes.

Feel free to explore, modify, and extend the implementation.

---

## ⭐ If You Found This Useful

Consider giving the repository a ⭐ and exploring the other machine-learning and deep-learning projects in my GitHub portfolio.
