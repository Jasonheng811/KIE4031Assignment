# 5-Slide Presentation Script

## Slide 1: Title and Smart-City Problem

**Title:** Machine Learning-Based Automated Waste Classification for Smart City Waste Management

Put on slide:

- team member names
- smart-city problem: manual waste sorting is slow, inconsistent, and costly
- why it matters:
  - recycling contamination reduces efficiency
  - manual handling increases labor and hygiene risk
  - cities need faster and smarter waste monitoring

Speaker note:

This project focuses on automated waste classification as a smart-city innovation. The goal is to use machine learning to identify waste types automatically and support smarter recycling operations.

## Slide 2: Proposed Framework

Put on slide:

- one workflow diagram:
  - waste item placed in front of camera
  - image capture
  - resize and preprocess to `300 x 300`
  - `EfficientNetB3` classification
  - predicted class
  - smart-bin routing or dashboard logging

- case study:
  - smart bin
  - smart recycling kiosk
  - sorting station

Speaker note:

The framework links computer vision with smart-city waste operations. The prediction can trigger sorting instructions and also provide data for a city dashboard.

## Slide 3: Dataset and Model Development

Put on slide:

- public dataset: `TrashNet`
- six classes:
  - cardboard
  - glass
  - metal
  - paper
  - plastic
  - trash
- data split: `80/10/10`
- final model: `EfficientNetB3` transfer learning
- key training setup:
  - image size `300 x 300`
  - augmentation
  - two-stage fine-tuning
  - focal loss
  - class weighting

Speaker note:

Transfer learning was selected because the dataset is relatively small. `EfficientNetB3` was the final model because it performed better than the earlier baseline models.

## Slide 4: Output of the Proposed Machine Learning Model

Put on slide:

- headline result:
  - `Test accuracy = 92.49%`
  - `Test macro-F1 = 0.9010`
- insert:
  - `outputs/efficientnetb3/test_confusion_matrix.png`
  - `outputs/efficientnetb3/training_curves.png`
- sample prediction:
  - image: `data/dataset-resized/plastic/plastic110.jpg`
  - output summary:
    - predicted class: `plastic`
    - probability: `0.9171`
    - next highest classes: `glass 0.0343`, `trash 0.0192`

Speaker note:

The model performed strongly on `cardboard`, `glass`, `metal`, and `paper`. The weakest class was `trash`, which is more visually varied and had fewer examples. Even so, the overall result shows that the model is effective as a smart-city proof-of-concept.

## Slide 5: Impact, Limitations, Future Work, and Ethics

Put on slide:

- impact:
  - faster waste sorting
  - improved recycling efficiency
  - useful data for smart-city planning
- limitations:
  - weaker performance on `trash`
  - dataset does not cover every real-world condition
- future work:
  - collect more local waste images
  - add more classes
  - deploy on smart-bin edge devices
- ethical issues:
  - privacy from camera capture
  - dataset bias and generalization
  - security of connected city systems

Speaker note:

The technology has clear value for urban sustainability, but deployment must be done carefully. Privacy, bias, security, and human oversight remain important in any real smart-city implementation.
