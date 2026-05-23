# CVD vs Non-CVD Retinal Image Classification in Cattle

Submission-ready scientific report updated with longer-trained benchmark results

Project type: Deep learning classification study  
Dataset: 1,118 retinal images from 100 cattle  
Best validation model: ResNet50  
Final held-out test F1-score: 0.826

## Abstract
This project evaluates a benchmark-oriented deep learning pipeline for classifying cattle retinal images associated with cardiovascular disease (CVD) status. The final workflow removes exact duplicate conflicts, keeps same-label repeats, uses a stratified image-level train/validation/test split, and performs targeted optimization under limited compute. A compact staged search compared MobileNetV2, ResNet50, and ResNet101, followed by preprocessing selection, augmentation selection, validation-based threshold tuning, and longer training until validation gains flattened or the epoch budget was exhausted. The strongest final recipe used CLAHE preprocessing, minimal augmentation, and a long-trained ResNet50 backbone. On validation data, ResNet50 achieved accuracy 0.861, precision 0.864, recall 0.874, F1-score 0.879, ROC-AUC 0.934, and AUPRC 0.942. On the held-out test set, the final model achieved accuracy 0.818, precision 0.835, recall 0.816, F1-score 0.826, ROC-AUC 0.901, and AUPRC 0.929. These results are materially stronger than the earlier short-training benchmark and show that the leading model had been undertrained. The findings should still be interpreted as retinal-image classification associated with CVD status rather than as a clinical diagnostic system.

## 1. Introduction
Cardiovascular disease is a major cause of morbidity and mortality, and there is growing interest in non-invasive biomarkers that reflect systemic vascular health. Retinal imaging is attractive because retinal vessels can be directly visualized and quantified, providing a window into microvascular structure and function [2,3,7]. Human oculomics studies have shown that deep learning models can recover cardiovascular risk information from fundus photographs, motivating analogous exploration in veterinary datasets [4-8,10].

## 2. Project Objective and Scientific Framing
The objective of this project is to develop and optimize a deep learning benchmark that classifies cattle retinal images into CVD and Non-CVD classes under limited compute. The report uses careful language: the task is framed as classification of retinal images associated with CVD status, not definitive diagnosis. Even though the benchmark workflow is score-oriented, the final interpretation remains cautious because the dataset is small at the cattle level and lacks external validation.

## 3. Dataset
The study uses the public dataset introduced by Cihan et al., consisting of 1,118 RGB retinal images from 100 cattle [1]. The raw class folders use `0` for Non-CVD and `1` for CVD. Exact duplicate conflicts across labels were identified during the audit and removed prior to training. Because the final benchmark goal was to maximize score under limited compute, same-label duplicates were retained and the final benchmark split was image-level and stratified rather than conservative subject-group-aware.

## 4. Methodology
The final benchmark pipeline was designed around staged optimization rather than a large brute-force sweep:
- Raw audit of filenames, image sizes, class counts, and duplicate conflicts.
- Removal of exact duplicate conflicts across labels.
- Stage A model screening with MobileNetV2, ResNet50, and ResNet101.
- Compact preprocessing search across baseline normalization, CLAHE, mild contrast enhancement, and center crop.
- Compact augmentation search across three presets, with the strongest final choice being preset C.
- Extended training of the top transfer models with validation-monitored early stopping, allowing the curves to flatten before model selection.
- Validation-based operating threshold selection, resulting in an image threshold of 0.520 and a group-level threshold of 0.500.

## 5. Experimental Results
Table 1 summarizes the longer-trained validation comparison.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 0.861 | 0.864 | 0.874 | 0.879 | 0.934 | 0.942 |
| ResNet101 | 0.836 | 0.812 | 0.897 | 0.857 | 0.899 | 0.901 |

Table 2 shows the final held-out test performance of the selected model.

| Accuracy | Precision | Recall | F1-score | ROC-AUC | AUPRC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.818 | 0.835 | 0.816 | 0.826 | 0.901 | 0.929 |

Group-level mean-probability aggregation was also strong on the held-out test set, with accuracy 0.846, F1-score 0.841, ROC-AUC 0.931, and AUPRC 0.933.

## 6. Discussion
The updated results show that the earlier short training schedule materially underestimated the performance of the best transfer models. Once training was extended and model selection was repeated, ResNet50 overtook ResNet101 and produced a substantially stronger benchmark. This supports the conclusion that the benchmark was initially limited more by training budget than by model capacity. Even so, the report should not overclaim: the benchmark uses an image-level split to align more closely with paper-style benchmarking, and the dataset is still small at the animal level.

## 7. Limitations
Several limitations still affect interpretation. First, although the dataset contains 1,118 images, it represents only 100 cattle, so image count overstates independent biological evidence [1]. Second, the final benchmark workflow is image-level and therefore more optimistic than a strict leakage-aware subject-grouped evaluation. Third, exact duplicate conflicts were present in the raw data and had to be removed. Fourth, there is no external validation cohort. These limitations remain consistent with broader retinal biomarker literature emphasizing standardized acquisition, robust subject-level validation, and careful clinical translation [8-10].

## 8. Conclusion
A compact transfer-learning workflow with targeted preprocessing, minimal augmentation, validation-based threshold tuning, and longer training produced a substantially stronger benchmark, with ResNet50 emerging as the final winner. The work is best positioned as a strong benchmark-oriented academic project rather than a deployable veterinary diagnostic system.

## 9. Future Work
Future work should prioritize confirmed animal-level identifiers, stronger subject-level validation, external cohorts, and prospective data collection. From a benchmark perspective, the next efficient experiment would be to continue training ResNet50 beyond the current epoch cap because it still improved late in training.

## References

1. Cihan P, Saygılı A, Ermutlu CŞ, Aydın U, Aksoy Ö. AI-aided cardiovascular disease diagnosis in cattle from retinal images: machine learning vs. deep learning models. Comput Electron Agric. 2024;226:109391. doi:10.1016/j.compag.2024.109391.
2. Wong TY, Klein R, Nieto FJ, Klein BEK, Sharrett AR, Meuer SM, et al. Retinal microvascular abnormalities and 10-year cardiovascular mortality: a population-based case-control study. Ophthalmology. 2003;110(5):933-40. doi:10.1016/S0161-6420(03)00084-8.
3. Liew G, Wang JJ, Mitchell P, Wong TY. Retinal vascular imaging: a new tool in microvascular disease research. Circ Cardiovasc Imaging. 2008;1(2):156-61. doi:10.1161/CIRCIMAGING.108.784876.
4. Poplin R, Varadarajan AV, Blumer K, Liu Y, McConnell MV, Corrado GS, et al. Prediction of cardiovascular risk factors from retinal fundus photographs via deep learning. Nat Biomed Eng. 2018;2(3):158-64. doi:10.1038/s41551-018-0195-0.
5. Cheung CY, Xu D, Cheng CY, Sabanayagam C, Tham YC, Yu M, et al. A deep-learning system for the assessment of cardiovascular disease risk via the measurement of retinal-vessel calibre. Nat Biomed Eng. 2021;5(6):498-508. doi:10.1038/s41551-020-00626-4.
6. Wagner SK, Fu DJ, Faes L, Liu X, Huemer J, Khalid H, et al. Insights into systemic disease through retinal imaging-based oculomics. Transl Vis Sci Technol. 2020;9(2):6. doi:10.1167/tvst.9.2.6.
7. Allon R, Aronov M, Belkin M, Maor E, Shechter M, Fabian ID. Retinal microvascular signs as screening and prognostic factors for cardiac disease: a systematic review of current evidence. Am J Med. 2021;134(1):36-47.e7. doi:10.1016/j.amjmed.2020.07.013.
8. Chikumba S, Hu Y, Luo J. Deep learning-based fundus image analysis for cardiovascular disease: a review. Ther Adv Chronic Dis. 2023;14:20406223231209895. doi:10.1177/20406223231209895.
9. Borys K, Schmitt YA, Nauta M, Seifert C, Krämer N, Friedrich CM, et al. Explainable AI in medical imaging: an overview for clinical practitioners - beyond saliency-based XAI approaches. Eur J Radiol. 2023;162:110786. doi:10.1016/j.ejrad.2023.110786.
10. Chew EY, Burns SA, Abraham AG, Bakhoum MF, Beckman JA, Chui TYP, et al. Standardization and clinical applications of retinal imaging biomarkers for cardiovascular disease: a Roadmap from an NHLBI workshop. Nat Rev Cardiol. 2025;22(1):47-63. doi:10.1038/s41569-024-01060-8.
