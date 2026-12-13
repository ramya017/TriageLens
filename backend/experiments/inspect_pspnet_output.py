
import torch
import torchxrayvision as xrv
import matplotlib.pyplot as plt
import cv2

path = "backend/gdcm-CR-MONO1-10-chest.dcm"

image = xrv.utils.read_xray_dcm(path)

model = xrv.baseline_models.chestx_det.PSPNet()
model.eval()

tensor = torch.from_numpy(image).float()
tensor = tensor.unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    output = model(tensor)

channels = [
    (4, "Left Lung", "lime"),
    (5, "Right Lung", "cyan"),
    (8, "Heart", "red")
]

fig, ax = plt.subplots(figsize=(8, 8))

ax.imshow(image, cmap="gray")

for index, name, color in channels:

    probabilities = torch.sigmoid(output[0, index])

    mask = (probabilities >= 0.5).cpu().numpy().astype("uint8")

    mask = cv2.resize(
        mask,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    ax.contour(
        mask,
        levels=[0.5],
        colors=[color],
        linewidths=1.5
    )

ax.set_title("PSPNet Anatomical Segmentation Overlay")
ax.axis("off")

plt.tight_layout()
plt.show()
