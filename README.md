# BNN ESP32 FPGA

This project trains a CNN for handwritten digit recognition with MNIST, evaluates it in FP32, and compares the trained checkpoint with 8-bit post-training fake-quantization modes.

## Project workflow

### 1. Train the CNN and evaluate FP32

Open `training/train.ipynb` and run the setup, data-loading, model, and parameter cells. In `# Parameters for training`, choose which stages to run:

```python
train_enable = True
test_fp32_enable = True
test_weight_int8_enable = False
test_weight_activation_int8_enable = False
```

The training cell runs only when `train_enable` is `True`. The FP32 test cell runs only when `test_fp32_enable` is `True`. The best validation checkpoint is saved to `best model/mnist_cnn_best.pth` under the project root. When training is disabled, test cells load this existing checkpoint.

### 2. Evaluate 8-bit post-training quantization

Run the shared `quantize_dequantize` helper cell before either quantized evaluation cell. Enable one or both quantized test flags, then run the corresponding cells:

- `test_weight_int8_enable`: quantizes the weights and biases of every `Conv2d` and `Linear` layer. Inputs and activations stay FP32.
- `test_weight_activation_int8_enable`: quantizes those weights and biases, the input image, activations after ReLU, and final logits.

Weights and biases use signed 8-bit fake quantization (`-127..127`). Non-negative image and post-ReLU activations use unsigned 8-bit fake quantization (`0..255`). Final logits use signed 8-bit fake quantization.

These cells use post-training fake quantization: they quantize and dequantize values to simulate 8-bit rounding, then run the calculations in FP32. They do not perform Quantization-Aware Training (QAT), convert the network to integer operators, or measure real INT8 hardware speed or memory use.

Each quantized evaluation reports test loss and accuracy, the number and percentage of predictions that differ from the FP32 checkpoint, and logs the metrics and quantization mode to DagsHub through MLflow. Quantization can occasionally improve test accuracy; compare both accuracy and changed predictions against the FP32 result.

### 3. Run FP32 inference on an image

Run `inference/inference.ipynb` to load the trained FP32 checkpoint and predict a handwritten digit. The input image is converted to grayscale, resized to 28 ? 28 pixels, scaled to the [0, 1] range, and passed to the model as a tensor with shape `[1, 1, 28, 28]`. The notebook displays scores for digit classes 0?9 and the predicted digit.

## Comparison

Compare FP32 and quantized evaluation on the same test set and checkpoint:

```text
Accuracy change (percentage points) = quantized accuracy (%) - FP32 accuracy (%)
```

A negative result means accuracy decreased; a positive result means it increased. The changed-prediction count helps explain cases where aggregate accuracy stays the same.
