# Deep Learning Guide: Garment Classification (FashionMNIST)

This document serves as a summary of the Cloth Classification project and a reference for building future Deep Learning models.

## 1. Project Milestone
- **Final Accuracy:** 91.76% (Test Set)
- **Training Epochs:** 150
- **Hardware Used:** Intel Arc A750 (8GB VRAM) via `torch.xpu`

---

## 2. The Workflow (The "Recipe")
Every PyTorch project follows these steps. If you build another model, follow this sequence:

1. **Data Prep:** Load your dataset and wrap it in a `DataLoader`.
2. **Architecture:** Define your class inheriting from `nn.Module`.
3. **Hardware:** Move your model to the available device (`cpu`, `cuda`, or `xpu`).
4. **Criterion:** Choose a loss function (e.g., `CrossEntropyLoss` for classification).
5. **Optimizer:** Choose an algorithm to update weights (e.g., `Adam`).
6. **Training Loop:** The nested loop for Epochs and Batches.
7. **Evaluation:** Testing the model on unseen data.

---

## 3. Under the Hood: What’s Happening?

### A. The CNN (Convolutional Neural Network)
- **Convolutional Layers:** These are "Feature Finders." They scan the image for edges, corners, and textures. Instead of looking at the whole image at once, they look at tiny patches.
- **ReLU (Activation):** This is a "Filter." It turns off any negative signals. It helps the model learn complex patterns instead of just simple lines.
- **Pooling (MaxPool2d):** This is "Compression." It shrinks the image size while keeping the most important information. This makes the model faster and less likely to overfit.

### B. The Math
- **Forward Pass:** The model takes an image and outputs 10 numbers. The highest number is its "guess."
- **Loss Function:** It calculates the distance between the "guess" and the "truth." A high loss means the model was very confident but wrong.
- **Backward Pass (Gradients):** PyTorch calculates "slopes." It finds exactly which weights need to move and in which direction to make the loss smaller next time.
- **Optimizer Step:** The optimizer actually "turns the knobs" based on those gradients.

---

## 4. Pro-Tips for Future Models

### 💡 Tip 1: The "Sweet Spot" Batch Size
- **For Small Data (FashionMNIST):** 64 or 128 is perfect.
- **For Large Data (High-res images):** Use 32 or 16.
- **Rule of Thumb:** If you get an "Out of Memory" error, cut your batch size in half.

### 💡 Tip 2: Managing Your Device (CPU vs GPU)
Always use the "device agnostic" code snippet at the start of your notebook:
```python
device = torch.device('xpu' if torch.xpu.is_available() else 'cpu')
```
Remember: **Everything must be on the same device.** If you move the model to `xpu`, you must move `images` and `labels` to `xpu` inside the loop.

### 💡 Tip 3: Fighting Overfitting
If your training loss is very low but your test accuracy is also low:
- **Add Dropout:** `nn.Dropout(0.25)` randomly turns off neurons during training, forcing the model to learn more robust patterns.
- **Add Data Augmentation:** Flip or rotate your images during loading.

### 💡 Tip 4: Saving Your Progress
Always save only the `state_dict`. It is the smallest and most reliable way to save your model.
```python
torch.save(model.state_dict(), 'model_name.pth')
```

---

## 5. Troubleshooting Checklist
If your model isn't learning (loss doesn't go down):
1. Is the `optimizer.zero_grad()` inside the batch loop?
2. Did you forget `loss.backward()`?
3. Is your learning rate too high? (Try `0.0001` if `0.001` is exploding).
4. Is your data normalized? (`transforms.ToTensor()` is essential).

---

## 6. Intel Hardware Optimization (Arc A750)

### A. IPEX (Intel Extension for PyTorch)
To get maximum FPS during training:
```python
import intel_extension_for_pytorch as ipex
model, optimizer = ipex.optimize(model, optimizer=optimizer)
```

### B. Mixed Precision (AMP)
Use `torch.xpu.amp` to speed up math by using 16-bit floats instead of 32-bit. This can double training speed on Intel Arc.

### C. Data Bottlenecks
Ensure your `DataLoader` uses:
- `num_workers=4` (to use your 16GB RAM and CPU cores).
- `pin_memory=True` (for faster CPU-to-GPU transfer).

## 7. Common Intel-Specific Errors

### "Required aspect fp64 is not supported"
- **The Cause:** Intel Arc GPUs do not support 64-bit floats.
- **The Culprit:** Standard `GradScaler` uses `double()` internally.
- **The Fix:** Use the Intel-specific version.
- **Code Fix (Try in this order):** 
    1. `scaler = torch.xpu.amp.GradScaler()`
    2. `scaler = ipex.xpu.amp.GradScaler()`
    3. `scaler = torch.amp.GradScaler('xpu')`

---

## 8. Production Standards & Standardized Metrics

### A. Moving beyond Total Accuracy
In real-world projects, "Accuracy" is often not enough. If your model is 90% accurate but misses every "Shirt" in your store, it's failing its job.
- **Precision:** Of all items the model called "Shirts," how many were actually shirts? (Avoids False Positives).
- **Recall:** Of all the actual "Shirts" in your data, how many did the model find? (Avoids False Negatives).

### B. Why use `torchmetrics`?
Using `torchmetrics` instead of manual math is the professional standard:
1. **Standardization:** It ensures your math matches industry benchmarks.
2. **Stateful Accumulation:** Metrics "remember" batch results automatically, keeping your loops clean.
3. **Per-Class Metrics:** By setting `average=None`, you get a detailed report for every category instantly.

### C. Compliance & API Requirements
When building for a platform (like Datacamp, Kaggle, or a company's internal API), success is measured by two things:
1. **Performance:** Does the model work?
2. **Compliance:** Does the code output exactly what is requested?
    - **Naming:** Variables must be named exactly (e.g., `predictions`, `accuracy`).
    - **Types:** If a list is requested, don't return a NumPy array or a Tensor.
    - **Scale:** Use standard decimals (0.85) instead of percentages (85%) unless asked.
    - **Constraints:** Respect resource limits (like keeping epochs to 1 or 2 to prevent server timeouts).

---
*Created by Gemini CLI & You (The Data Scientist)*
