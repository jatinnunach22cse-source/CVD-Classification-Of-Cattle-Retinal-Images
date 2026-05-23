# Cattle Retina CVD Classification

Live demo: [catal-ml.vercel.app](https://catal-ml.vercel.app)

A full deep learning benchmark and deployment project for classifying cattle retinal images associated with CVD status versus Non-CVD.

This repo combines:
- a submission-ready medical imaging pipeline
- benchmark experiments across multiple CNN backbones
- a final `ResNet50` deployment path
- a browser-based Vercel demo with ONNX inference

If you want the fastest way to understand the project:
- try the live demo: [https://catal-ml.vercel.app](https://catal-ml.vercel.app)
- open the final notebook: [cattle_retina_project_final.ipynb](./cattle_retina_project_final.ipynb)
- read the final report: [FInal_PROJECT_REPORT.pdf](./FInal_PROJECT_REPORT.pdf)

## Why This Repo Is Interesting

- It starts from a real veterinary retinal imaging dataset, not a toy benchmark.
- It includes both model development and an actual deployable inference UI.
- It keeps the project grounded in cautious scientific language instead of overclaiming diagnosis.
- It packages the best benchmark model into a lightweight web experience people can actually try.

## Live Demo

The deployed Vercel app is here:

[https://catal-ml.vercel.app](https://catal-ml.vercel.app)

The web app:
- loads the final `ResNet50` ONNX model directly in the browser
- lets you upload a retinal image for inference
- shows benchmark context and the final project framing

## Final Headline Results

Best benchmark model: `ResNet50`

Held-out test metrics:
- Accuracy: `0.818`
- Precision: `0.835`
- Recall: `0.816`
- F1-score: `0.826`
- AUROC: `0.901`
- AUPRC: `0.929`

Group-level test metrics:
- Accuracy: `0.846`
- F1-score: `0.841`
- AUROC: `0.931`
- AUPRC: `0.933`

These results should be interpreted as retinal-image classification associated with CVD status, not as clinical diagnosis.

## What’s Inside

- [retina_pipeline.py](./retina_pipeline.py): reusable training, evaluation, thresholding, explainability, and export pipeline
- [scripts/run_full_project.py](./scripts/run_full_project.py): end-to-end project runner
- [scripts/build_final_notebook.py](./scripts/build_final_notebook.py): notebook generator
- [scripts/build_final_report.py](./scripts/build_final_report.py): report generator
- [scripts/export_resnet50_onnx.py](./scripts/export_resnet50_onnx.py): exports the deployed ONNX model
- [app/page.js](./app/page.js): Vercel-ready Next.js inference UI
- [streamlit_app.py](./streamlit_app.py): optional local Streamlit app
- [outputs](./outputs): figures, CSV summaries, analysis tables, and report-ready outputs

## Quick Start

### 1. Run The Python Pipeline

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/build_final_notebook.py
.venv/bin/python scripts/run_full_project.py
```

### 2. Run The Vercel UI Locally

```bash
npm install
npm run dev
```

Then open `http://localhost:3000`.

### 3. Optional Local Streamlit UI

```bash
.venv/bin/streamlit run streamlit_app.py
```

## Best Benchmark Reproduction

The current best long-trained benchmark recipe is:
- winning backbone: `ResNet50`
- preprocessing: `clahe`
- augmentation: `C`
- split strategy: `image_stratified`
- training schedule: `10` head epochs, `10` fine-tune epochs
- patience: `4`

Reproduce the best single-model benchmark run with:

```bash
.venv/bin/python scripts/run_full_project.py \
  --models ResNet50 \
  --split-strategy image_stratified \
  --preprocessing clahe \
  --augmentation C \
  --head-epochs 10 \
  --finetune-epochs 10 \
  --patience 4
```

## Repo Highlights

- Duplicate conflicts across opposite labels were audited and removed.
- Multiple model families were benchmarked, including `MobileNetV2`, `ResNet50`, and `ResNet101`.
- The project includes ROC, PR, confusion matrix, threshold analysis, Grad-CAM, and error analysis.
- The final model was exported to ONNX for browser deployment.
- The repo contains both research outputs and a product-style demo path.

## Project Assets

- Final notebook: [cattle_retina_project_final.ipynb](./cattle_retina_project_final.ipynb)
- Final report: [FInal_PROJECT_REPORT.pdf](./FInal_PROJECT_REPORT.pdf)
- Report markdown: [FInal_PROJECT_REPORT.md](./FInal_PROJECT_REPORT.md)
- Results summary: [outputs/final_results_summary.csv](./outputs/final_results_summary.csv)
- Report-ready sections: [outputs/report_ready_sections.md](./outputs/report_ready_sections.md)

## Important Notes

- The dataset is intentionally excluded from version control.
- The Vercel app is a lightweight benchmark demo, not the full training environment.
- The stricter group-aware workflow remains available in the Python pipeline for more conservative analysis.
- This project has screening-support and research value, but it is not suitable for direct clinical deployment.

## If You Share This Repo

The most interesting angle is that this project closes the loop from:
- retinal image dataset
- to benchmark training
- to reproducible evaluation
- to an interactive browser deployment

That combination is what makes the repo easy to demo, discuss, and build on.
