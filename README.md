# Medical Imaging Multi-Task Classification

Multi-task image classification across three medical imaging types — **Chest X-ray, Fracture, and Heart Echo** — with a Flask inference app.

## Approach
- **Backbone:** ResNet18 (ImageNet-pretrained in training notebook), shared feature extractor
- **Heads:** label head (Normal/Abnormal) + disease/modality head
- Class-weighted loss for imbalance; video-to-frame extraction for Heart Echo (`Video_to_Image.ipynb`)
- **Web app:** Flask + CORS endpoint loading a checkpoint (`model_epoch8.pth`, not included) and returning predictions for uploaded images

## Honest status
- Code in this repo uses **ResNet18**. No verified final accuracy is claimed here; results will be added only from reproducible notebook outputs/report.
- **Data and model weights are not included** (medical data must not be published). Folder names show the expected layout: `Chest_Xray/`, `Fracture/`, `Heart_Echo/`, `Heart_Echo_image/`.
- Local absolute paths were removed from copied files; set your own dataset paths before running.
- Research/educational project — **not a medical device** and not for clinical use.

## Tech
PyTorch, TorchVision, Flask, Pillow, Pandas, scikit-learn.
