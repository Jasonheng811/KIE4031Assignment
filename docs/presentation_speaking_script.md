# Slide-by-Slide Speaking Script

## Slide 1: Title and Smart-City Problem

Good [morning/afternoon]. Our project is titled *Machine Learning-Based Automated Waste Classification for Smart City Waste Management*. In smart cities, waste management is still a major challenge because manual sorting is slow, inconsistent, and costly. When recyclable and non-recyclable waste are mixed together, recycling efficiency drops and city operations become less sustainable. Because of that, we proposed a machine learning approach that can automatically identify waste categories from images. The main idea is to support smarter waste sorting in smart bins, recycling kiosks, or sorting stations, while also generating useful data for city-level monitoring and planning.

## Slide 2: Proposed Framework

This slide shows the proposed framework. First, a waste item is placed in front of a camera. The system captures the image, resizes it to `300 x 300`, and preprocesses it before sending it into the `EfficientNetB3` model. The model predicts one of six classes: cardboard, glass, metal, paper, plastic, or trash. After that, the prediction can be used to guide the user, trigger a smart-bin routing decision, or send information to a dashboard for analytics. This framework is relevant to smart cities because it combines AI with practical urban waste operations.

## Slide 3: Dataset and Model Development

For the dataset, we used the public `TrashNet` dataset, which contains images of six waste categories. We split the data into training, validation, and test sets using an `80/10/10` ratio. Our final model was `EfficientNetB3` with transfer learning. We selected transfer learning because the dataset is relatively small, so using a pre-trained model is more effective than training from scratch. We also used augmentation, class weighting, focal loss, and two-stage fine-tuning to improve performance. In Stage 1, we trained only the classifier head, and in Stage 2, we fine-tuned the upper part of the backbone with a lower learning rate.

## Slide 4: Output of the Proposed Machine Learning Model

This slide presents the final output of the proposed model. Our `EfficientNetB3` classifier achieved `92.49%` test accuracy and a `0.9010` test macro-F1 score, which shows strong overall performance across the six classes. The confusion matrix and training curves help us see that the model learned the task effectively and generalized well on unseen data. We also included one example prediction. For the image `plastic110.jpg`, the model predicted `plastic` with probability `0.9171`, while the next highest classes were `glass` and `trash` with much lower scores. The strongest classes were cardboard, glass, metal, and paper, while `trash` remained the most difficult class because it is visually more diverse.

## Slide 5: Impact, Limitations, Future Work, and Ethics

In terms of impact, this technology can help cities improve waste sorting speed, reduce manual effort, and produce better data for recycling and urban planning. However, the system still has limitations. The `trash` class is more difficult, and the dataset does not fully represent every real-world environment. For future work, we suggest collecting more local waste images, adding more waste categories, and deploying a lightweight version on edge devices in smart bins. Ethical issues are also important. Public camera systems raise privacy concerns, limited datasets may introduce bias, and connected smart-city systems must be protected against security risks. So, while the technology is promising, human oversight is still necessary in real deployments.
