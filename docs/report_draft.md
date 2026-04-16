# Machine Learning-Based Automated Waste Classification for Smart City Waste Management

**Course:** KIE4031  
**Prepared by:** [Insert group member names]  
**Submission date:** [Insert date]

## 1. Background and Case Study

Smart cities aim to improve urban life through digital technologies such as the Internet of Things, artificial intelligence, cloud platforms, and real-time data analytics. One important application area is municipal solid waste management. As urban populations grow, cities face increasing pressure to process waste efficiently, reduce recycling contamination, and maintain safe working conditions for sanitation staff. Traditional manual sorting methods are slow, labor-intensive, and vulnerable to human error, especially when different materials have similar appearance or when waste items are contaminated.

This project focuses on automated waste classification as a smart-city case study. The proposed technology is a smart bin or smart recycling kiosk equipped with a camera and a machine learning model. When a user places a waste item in front of the camera, the system captures the image, predicts the waste category, and supports a routing or guidance decision. This approach can reduce sorting mistakes, improve recycling quality, and provide structured data for city-level waste monitoring. Therefore, the project demonstrates how machine learning can support sustainable and responsive smart-city operations.

## 2. Problem Statement and Objectives

The real-world problem addressed in this assignment is inefficient waste separation in urban environments. Many public waste systems still rely heavily on manual sorting or incorrect user disposal behavior. As a result, recyclable materials are often mixed with general waste, which lowers recycling efficiency and increases operational cost. In addition, city authorities may lack timely data on waste patterns, making planning and resource allocation more difficult.

The objectives of this project are:

- to propose a smart-city framework for automated waste classification
- to use a public dataset to develop a machine learning model for this task
- to evaluate the model performance using standard classification metrics
- to discuss the practical usefulness, limitations, and ethical issues of the proposed system

## 3. Methodology and Proposed Flow Diagram

The proposed framework is designed for deployment in a smart bin, smart recycling kiosk, or waste sorting station. The core idea is to integrate computer vision with automated decision support. A camera captures the waste item image, the image is preprocessed, and a trained classification model predicts the waste type. The prediction can then be used to trigger a routing instruction, user guidance message, or dashboard log.

```mermaid
flowchart TD
    A[Waste item placed in front of camera] --> B[Image capture]
    B --> C[Resize to 300 x 300 and preprocess]
    C --> D[EfficientNetB3 transfer learning model]
    D --> E[Predicted waste category]
    E --> F[Smart bin routing or user guidance]
    F --> G[Dashboard analytics and recycling operations]
```

*Figure 1. Proposed smart-city framework for automated waste classification.*

The workflow begins when a waste item is presented to the camera. The system resizes the image to `300 x 300` pixels and applies the preprocessing required by the transfer-learning model. The `EfficientNetB3` classifier then predicts one of six target classes: cardboard, glass, metal, paper, plastic, or trash. Based on the prediction, the smart waste system can guide the user, control a sorting mechanism, or record the result for monitoring and analysis. In a wider smart-city context, this output can contribute to cleaner recycling streams and better waste planning.

## 4. Dataset, Preprocessing, and Model Development

The final submission uses the public `TrashNet` dataset to demonstrate the proposed smart-city framework. `TrashNet` is a six-class waste image dataset that is suitable for machine learning-based recycling and waste management studies. The six classes used in this project are cardboard, glass, metal, paper, plastic, and trash.

The dataset was divided into training, validation, and test sets using an `80/10/10` split. The held-out test set was kept separate until final evaluation so that the reported result reflects model performance on unseen data.

| Split | Number of images |
|---|---:|
| Training | `1645` |
| Validation | `227` |
| Test | `253` |

*Table 1. Dataset split used in the final experiment.*

Because the dataset is relatively small, transfer learning was selected instead of building a convolutional neural network from scratch. The final model uses `EfficientNetB3` with ImageNet pre-trained weights. The original classification head was removed and replaced with a custom classifier composed of global average pooling, dropout, and a dense softmax output layer.

To improve generalization, the training pipeline applied data augmentation, including horizontal flipping, small rotation, zoom, translation, and contrast adjustment. The model was trained using two-stage fine-tuning. In Stage 1, the backbone was frozen and only the classifier head was trained. In Stage 2, the upper part of the backbone was unfrozen and fine-tuned with a lower learning rate. Class weighting, focal loss, and label smoothing were also used to reduce the impact of class imbalance and difficult samples.

| Item | Final configuration |
|---|---|
| Backbone | `EfficientNetB3` |
| Input size | `300 x 300` |
| Batch size | `16` |
| Optimizer | `Adam` |
| Stage 1 epochs | `5` |
| Stage 2 epochs | `20` |
| Stage 1 learning rate | `0.001` |
| Stage 2 learning rate | `0.00001` |
| Loss function | categorical focal loss |
| Label smoothing | `0.05` |
| Model selection metric | validation macro-F1 |

*Table 2. Final model configuration.*

## 5. Results and Discussion

### 5.1 Overall Performance

The final `EfficientNetB3` model achieved strong performance on the held-out `TrashNet` test set. Table 3 shows the main evaluation metrics. The model obtained `92.95%` validation accuracy and `92.49%` test accuracy. The test macro-F1 score was `0.9010`, which indicates balanced performance across the six classes rather than performance dominated only by the largest categories.

| Metric | Value |
|---|---:|
| Validation accuracy | `92.95%` |
| Validation macro-F1 | `0.9222` |
| Validation weighted-F1 | `0.9292` |
| Test accuracy | `92.49%` |
| Test macro-F1 | `0.9010` |
| Test weighted-F1 | `0.9255` |

*Table 3. Final evaluation metrics for the EfficientNetB3 model.*

The close relationship between validation accuracy and test accuracy suggests that the model generalizes well and does not show a large performance drop on unseen test data. This is an important result because it means the proposed approach is not only fitting the training distribution, but is also useful for practical inference.

### 5.2 Per-Class Performance

Table 4 presents the detailed test classification results for each waste category.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| cardboard | `0.9762` | `1.0000` | `0.9880` |
| glass | `0.9592` | `0.9400` | `0.9495` |
| metal | `0.9487` | `0.9024` | `0.9250` |
| paper | `0.9180` | `0.9492` | `0.9333` |
| plastic | `0.9149` | `0.8776` | `0.8958` |
| trash | `0.6667` | `0.7692` | `0.7143` |

*Table 4. Test classification report by class.*

The strongest classes were `cardboard`, `glass`, `metal`, and `paper`, all of which achieved F1-scores above `0.92`. This result shows that the model can recognize visually consistent recyclable materials with high reliability. The `plastic` class also performed well, with an F1-score of `0.8958`, although its recall was slightly lower than the best-performing categories.

The weakest class was `trash`, which recorded an F1-score of `0.7143`. This is still reasonable for a proof-of-concept, but it is notably lower than the recyclable classes. The most likely explanation is that `trash` is the most visually diverse category and also has fewer examples than the other classes. In practice, this means that the proposed system is strong enough to support smart-city sorting workflows, but low-confidence or ambiguous items should still be reviewed by a human or directed to a fallback bin.

### 5.3 Interpretation of the Result

The final result is strong for an academic assignment using a public dataset. A test accuracy of `92.49%` shows that transfer learning can be highly effective for automated waste classification, even when the dataset size is limited. In the context of smart-city technology, this means the model is capable of supporting faster sorting, reduced manual effort, and improved recycling operations. The result also shows that the selected approach is more suitable than a simple baseline CNN because the pre-trained network already contains rich visual features that can be adapted to the waste classification task.

At the same time, the discussion should remain realistic. The project is a prototype demonstration rather than a complete citywide deployment. Real public environments contain more lighting variation, camera angle changes, occlusions, dirty packaging, and mixed waste conditions than those found in the dataset. Therefore, although the result is strong, the system should be presented as a proof-of-concept for smart-city waste management rather than a fully deployment-ready product.

### 5.4 Figures to Insert in the Word Report

Insert the following artifacts into the final Word document:

- `outputs/efficientnetb3/training_curves.png` as *Figure 2. Training and validation curves of the EfficientNetB3 model.*
- `outputs/efficientnetb3/test_confusion_matrix.png` as *Figure 3. Confusion matrix on the held-out TrashNet test set.*
- `data/dataset-resized/plastic/plastic110.jpg` together with `outputs/efficientnetb3/sample_prediction_plastic110.txt` as *Figure 4. Example prediction output of the final model.*

The saved sample output is:

```text
Image: d:\FYP\GitHub\KIE4031Assignment\data\dataset-resized\plastic\plastic110.jpg
Predicted class: plastic
Top probabilities:
  plastic: 0.9171
  glass: 0.0343
  trash: 0.0192
```

## 6. Future Works

Several improvements can strengthen the proposed system in future studies. First, a larger and more diverse local waste dataset should be collected because real smart-city environments contain more variation than the current dataset. Second, more categories such as e-waste, food waste, and hazardous waste can be added to make the system more practical. Third, the classifier can be optimized for deployment on edge devices inside smart bins. Finally, the image classifier can be combined with additional sensors such as fill-level or weight sensors to create a more complete smart waste management platform.

## 7. Ethical Issues

Ethical considerations remain important even when the model performance is high. If the system is deployed in public places, cameras may capture people or background details unintentionally. This creates privacy concerns and requires careful data minimization, storage control, and retention policies. Dataset bias is another concern because a model trained on limited samples may not generalize equally well to all cities, packaging styles, or environmental conditions. Security is also important because a connected smart-city system may be vulnerable to cyberattacks or tampering. Finally, human oversight should remain part of the deployment strategy because uncertain or unusual waste items should not rely entirely on automated decisions.

## 8. Conclusion

This project proposed a smart-city framework for automated waste classification using computer vision and transfer learning. Using the public `TrashNet` dataset and an `EfficientNetB3` model, the final system achieved `92.49%` test accuracy and `0.9010` test macro-F1 on the held-out test set. The strongest performance was observed in the recyclable categories of cardboard, glass, metal, and paper, while the `trash` class remained the most challenging. Overall, the result demonstrates that machine learning can provide meaningful decision support for smart bins and recycling stations. The system is therefore a strong proof-of-concept for smart-city waste management, with clear potential for future expansion and real-world integration.

## References

1. Gowtham M. `trash-classification-cnn-transferlearning`. GitHub repository. https://github.com/g-wtham/trash-classification-cnn-transferlearning
2. Feyza Z. Kefe. `TrashNet` dataset. Kaggle. https://www.kaggle.com/datasets/feyzazkefe/trashnet
