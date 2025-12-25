# Intelligent System for Information Pupil Detection and Eye Tracking Using Ensemble Machine Learning Algorithms

## Abstract
This research paper aims to present an efficient and low-cost system for detecting the eye pupil and tracking its movement, intended as an assistive tool for individuals with motor disabilities for text entry. The proposed system relies on integrating traditional Computer Vision algorithms, such as Haar Cascades and Contour Analysis, to extract the eye region and pupil, with Machine Learning algorithms to classify movements and translate them into commands or letters. Ensemble Learning techniques, specifically the Stacking Classifier, were employed to combine multiple models (Random Forest, XGBoost, SVM) to improve classification accuracy. Experimental results demonstrated the superiority of the Stacking model with an accuracy of **66.6%** compared to individual models, proving the effectiveness of the hybrid approach in addressing eye-tracking challenges in unconstrained environments.

## 1. Introduction
Eye Tracking technologies are among the most important pillars of Human-Computer Interaction (HCI), opening wide horizons for applications ranging from medical diagnosis and cognitive psychology studies to Assistive Technologies. For people with severe motor impairments (such as Amyotrophic Lateral Sclerosis (ALS) or spinal cord injuries), eye movement may be the only means of communicating and interacting with the outside world.

Most current commercial systems rely on specialized Infrared Sensors and high-speed cameras, making them expensive and inaccessible to a wide segment of users. Furthermore, systems based on standard webcams face significant challenges related to lighting changes, head movement, and low image resolution.

This research presents an open-source software framework (Pupil-AI) that uses a standard webcam and smart digital processing to overcome these challenges, providing an economical and practical solution for eye typing.

## 2. Literature Review
Previous research works in the field of eye tracking were reviewed and classified into two main categories:

### 2.1 Traditional Computer Vision Methods
These methods rely on the geometric properties of the pupil (circular shape and dark color):
*   **Circular Hough Transform (CHT):** Used to detect circular shapes. Studies have proven its high accuracy in determining the pupil center, but it suffers from slow processing (Computationally Expensive) and sensitivity to noise such as lighting reflections.
*   **Starburst Algorithm:** Relies on firing rays from an estimated center point to determine pupil edges. It is characterized by speed but may fail if the contrast between the pupil and the iris is weak.
*   **Ellipse Fitting:** Used to model the pupil shape, especially when viewed from oblique angles. It is considered one of the most accurate methods but is strongly affected by the presence of eyelashes or eyelids covering part of the eye.

### 2.2 Deep Learning Methods
Recent years have seen a surge in the use of neural networks:
*   **Convolutional Neural Networks (CNNs):** Shown great superiority in extracting complex features and resisting lighting changes. Models like **DeepLabCut** have demonstrated high efficiency in tracking key points.
*   **Deep Learning Challenges:** These models usually require powerful Graphics Processing Units (GPUs) to work in Real-time, which may conflict with the project's goal of providing a low-cost solution that runs on standard personal computers.

### 2.3 Proposed Methodology
The Pupil-AI system blends the speed of traditional methods (for Region of Interest - ROI extraction) with the accuracy of machine learning (for classification). This hybrid approach allows for high efficiency on standard Central Processing Units (CPUs) while maintaining a good level of accuracy.

## 3. Methodology

### 3.1 Data Collection
A custom tool (`get_pupil_data.py`) was built to collect a dataset specific to the project. The tool relies on the following steps:
1.  **Video Capture:** Using the OpenCV library to access the video stream from the webcam.
2.  **Face Detection:** Using the `haarcascade_frontalface_default.xml` classifier to identify the face region.
3.  **Eye Detection:** Within the face region, `haarcascade_eye.xml` is used to identify the eye region (Region of Interest - ROI).
4.  **Data Labeling:** The system directs the user to look in specific directions or trace specific letters, and automatically saves cropped eye images with the corresponding label.

### 3.2 Preprocessing & Pupil Extraction
For each collected eye image, a series of operations is applied:
1.  **Grayscale Conversion:** To simplify processing.
2.  **Gaussian Blur:** To remove noise and smooth edges (Kernel size: 7x7).
3.  **Inverse Thresholding:** Since the pupil is the darkest region, the image is converted so that the pupil becomes white and the rest of the eye black. The threshold used is 45.
4.  **Contour Analysis:** Using `cv2.findContours` to find connected shapes. The largest contour is selected assuming it represents the pupil.
5.  **Result Filtering:** Excluding very small contours that may represent noise.

### 3.3 Feature Extraction
Instead of feeding raw images into the models, geometric and statistical features describing the shape and content of the pupil were extracted:
*   **Histogram Features:** Pixel intensity distribution (32 bins) to represent contrast and lighting.
*   **Statistical Features:** Mean and Standard Deviation of the eye region, to distinguish "blinking" or "eye closing" states.
*   **Geometric Features:** Pupil Area (Contour Area) and Perimeter, which change with the direction of gaze (where the pupil looks oval when looking sideways and circular when looking forward).

### 3.4 Machine Learning Models
Several models were trained and tested using the Scikit-Learn library:
1.  **Decision Tree:** As a simple and fast baseline model.
2.  **Random Forest:** To improve accuracy and reduce Variance (Overfitting) found in single trees.
3.  **XGBoost & LightGBM:** Gradient Boosting algorithms to handle complex data.
4.  **Support Vector Machine (SVM):** To find optimal separators between classes in multi-dimensional space.

To achieve maximum possible accuracy, Ensemble Models were built:
*   **Voting Classifier:** Combines predictions from strong models (RF, XGB, SVM, LGBM) and takes the majority vote (or average probabilities - Soft Voting).
*   **Stacking Classifier:** Uses a final model (Meta-Learner), which is Logistic Regression, to learn how to optimally combine the predictions of base models.

## 4. Experiments & Results
The data was split into 75% for training and 25% for testing. Performance was measured using Accuracy.

### 4.1 Performance Summary
| Model | Accuracy |
| :--- | :--- |
| **Bagging Classifier** | 56.79% |
| **Voting Ensemble** | 65.66% |
| **Stacking Classifier** | **66.60%** |

The results indicate that the **Stacking Classifier** model achieved the best performance, outperforming Voting and Bagging. This is due to Stacking's ability to learn appropriate weights for each sub-model, reducing the individual weaknesses of each algorithm.

### 4.2 Performance Analysis
Although an accuracy of 66% might seem moderate compared to complex deep learning systems, it is considered a very promising result given:
1.  **Simplicity of Features:** Relying only on simple geometric features (OpenCV) instead of deep neural networks.
2.  **Performance Speed:** The system runs efficiently on standard processors without the need for specialized hardware.
3.  **Data Diversity:** The data was collected under normal lighting conditions (not strictly controlled in a lab).

## 5. Conclusion & Future Work
This paper presented an integrated low-cost system for eye tracking based on combining classical computer vision with advanced machine learning techniques (Stacking). The project demonstrated the feasibility of extracting useful pupil features using simple tools and achieving acceptable classification accuracy for assistive applications.

**Future Recommendations:**
1.  **Integrating Lightweight Deep Learning:** Replacing the manual feature extraction phase with a lightweight CNN (such as MobileNetV3) to improve accuracy without significantly sacrificing speed.
2.  **Improving Preprocessing:** Adding algorithms to reduce the effect of eyeglass reflections and strong lighting.
3.  **Expanding the Dataset:** Collecting data from a larger number of users to increase the model's ability to generalize.

## References
1.  OpenCV Documentation: https://docs.opencv.org/
2.  Scikit-Learn Ensemble Methods: https://scikit-learn.org/stable/modules/ensemble.html
3.  Viola, P., & Jones, M. (2001). "Rapid object detection using a boosted cascade of simple features".
4.  Breiman, L. (1996). "Bagging predictors". Machine learning.
5.  Wolpert, D. H. (1992). "Stacked generalization". Neural networks.
