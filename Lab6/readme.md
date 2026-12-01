result before improving the model

![alt text](readme_images/result.png)
![alt text](readme_images/image-1.png)
![alt text](readme_images/image.png)

result after updating the code with model

```text
Training: Model 1 (1x30)
================================
Test Accuracy: 97.5 %
Test Loss: 0.0985

Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.97      0.97       100
           1       0.97      0.98      0.98       100

    accuracy                           0.97       200
   macro avg       0.98      0.97      0.97       200
weighted avg       0.98      0.97      0.97       200


Training: Model 2 (2x15)
================================
Test Accuracy: 99.0 %
Test Loss: 0.0424

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.98      0.99       100
           1       0.98      1.00      0.99       100

    accuracy                           0.99       200
   macro avg       0.99      0.99      0.99       200
weighted avg       0.99      0.99      0.99       200


Training: Model 3 (3x10)
================================
Test Accuracy: 99.0 %
Test Loss: 0.0369

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.98      0.99       100
           1       0.98      1.00      0.99       100

    accuracy                           0.99       200
   macro avg       0.99      0.99      0.99       200
weighted avg       0.99      0.99      0.99       200


FINAL MODEL COMPARISON
================================
                Test Accuracy  Test Loss  Training Accuracy  Validation Accuracy
Model 1 (1x30)           97.5       0.10              95.47                96.25
Model 2 (2x15)           99.0       0.04              97.03                97.50
Model 3 (3x10)           99.0       0.04              97.81                97.50
```

![alt text](readme_images/image-2.png)
![alt text](readme_images/image-3.png)
![alt text](readme_images/image-4.png)
![alt text](readme_images/image-5.png)