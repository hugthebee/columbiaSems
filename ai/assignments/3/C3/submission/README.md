Name: Sreeja Guduri
UNI: sg4765

1. One-hot encoding turns an integer label into a vector with a 1 in that label's position and 0s everywhere else, so label 3 becomes [0,0,0,1,0]. It's needed because categorical_crossentropy compares the model's output probabilities to a target vector of the same length, and our optimal target would have a probability of 1 at the position of the true label. In Keras I used to_categorical(labels, num_classes=25).

2. Dropout randomly turns off/drops a fraction of neurons on each training step, so the network can't depend on any single neuron. That makes it harder to memorize the training data, which reduces overfitting.

3. ReLU outputs max(0, x), while sigmoid squashes any input into the range 0 to 1. Sigmoid flattens out for large positive or negative inputs, which makes gradients tiny and slows training. ReLU doesn't saturate for positive inputs, so it trains faster and is cheaper to compute.

4. Softmax turns the 25 raw output scores into probabilities that are all positive and add up to 1. That lets us read the output as a probability for each class and pick the biggest one, and it's what categorical crossentropy expects.

5. Conv layer: (100 - 5) / 1 + 1 = 96, so the output is 96 x 96 x 16. Max pooling with a 2x2 window halves each side, so the output is 48 x 48 x 16.

6. My validation accuracy was 100% and my test accuracy was 92.6%, so validation was higher. The images in train.csv were made by augmenting a small set of original photos (shifts, brightness changes, etc.), so a random split puts near copies of the same photo in both train and validation. The model has basically seen the validation images already, while the test set comes from different photos.

Architecture:
I normalized pixels to [0,1], reshaped to (28,28,1), one-hot encoded the labels, and did a 85/15 train/validation split. The model is two Conv2D layers (32 and 64 filters, 3x3, ReLU), each followed by 2x2 max pooling, then Flatten, Dense(128, ReLU), Dropout(0.3), and a Dense(25, softmax) output layer. It's compiled with ADAM and categorical_crossentropy. predict() applies the same normalize/reshape and returns argmax of the output probabilities.
