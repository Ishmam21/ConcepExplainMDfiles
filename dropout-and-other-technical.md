# Keras training and CNN pooling
### Q&A notes with MNIST digits and wall cracks

## Dropout and validation

**Q. What does dropout do in a Sequential model?**  
During training, `Dropout(0.2)` gives each incoming value a 20% chance of being temporarily set to zero. The selection changes from pass to pass, so the network gets practice making predictions with different features available. This can reduce overfitting.

**Q. If I put dropout after 256 neurons, how many values reach the next layer?**  
Still **256 per image**. Some values are zero, and Keras scales the surviving values up during training to compensate. Dropout turns off for validation, testing, and prediction.

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    keras.Input(shape=(784,)),              # One flattened MNIST image
    layers.Dense(256, activation="relu"),   # 256 values per image
    layers.Dropout(0.2),                    # Still 256 values
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"), # One probability per digit
])
```

**Q. Which data gives me training, validation, and test accuracy?**

| Accuracy | Where it comes from | What you use it for |
|---|---|---|
| Training | Examples used to update weights | Track how well the model fits its training examples |
| Validation | Examples held out during training | Compare settings such as dropout or choose an epoch |
| Test | A separate set reserved for the end | Evaluate the model after making those choices |

**Q. Does validation accuracy automatically come from X_test?**  
With `validation_split=0.1`, Keras sets aside 10% of the training arrays once, before training. Each epoch it learns from the other 90%, then checks that same held-out 10% without updating weights. If you explicitly supply `validation_data=(X_test, y_test)`, you are using the test set as your validation set.

**Q. What does it mean if training accuracy rises while validation accuracy falls?**  
Suppose training accuracy goes from **95% to 99%**, while validation accuracy goes from **92% to 90%**. The model is improving on familiar images while making more mistakes on held-out images. A persistent pattern like this suggests **overfitting**. To see whether dropout helps, train a fresh model with dropout and compare validation results using the same split.

## Optimizer, learning rate, and loss

**Q. Is Adam the learning rate?**  
Adam is the **optimizer**. It uses gradients to decide how to update the weights. The **learning rate** scales the size of its steps. In `Adam(learning_rate=0.001)`, Adam is the rule and 0.001 is its learning rate.

**Q. Why use Adam? Can I set the learning rate myself?**  
Adam uses the recent direction and size of gradients to adapt the update for each weight. You can keep Adam’s default learning rate, set your own, or use another optimizer with its own learning rate.

**Q. What if I leave out optimizer= in model.compile()?**  
**Keras uses a default optimizer because its training loop needs a rule for updating the weights.** Leaving out the argument still gives you an optimizer. If no weight updates happen, the network can make predictions, but it cannot learn from its mistakes.

**Q. What does categorical cross-entropy calculate?**  
It measures how much probability the model gave the correct class. For one image with one correct label, the loss is `-log(probability of the correct class)`. If the true digit is 7, assigning it 90% probability gives a loss of about **0.11**. Assigning it 10% gives a loss of about **2.30**. Lower is better.

**Q. Which cross-entropy should I use for MNIST?**

| How one label is stored | Keras loss |
|---|---|
| Integer digit, e.g. `7` | `sparse_categorical_crossentropy` |
| One-hot vector, e.g. `[0,0,0,0,0,0,0,1,0,0]` | `categorical_crossentropy` |

Both calculate the same loss for equivalent labels and predictions. The original MNIST labels are integers.

**Q. How do loss, backpropagation, and the optimizer work together?**  
For each training batch, the model predicts, the loss scores those predictions, backpropagation calculates how the loss changes with each weight, and the optimizer uses those gradients to update the weights. Accuracy tells you what fraction of predictions were correct.

```python
# Continue from the model above. Keep the original integer labels.
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.reshape(-1, 784).astype("float32") / 255
X_test = X_test.reshape(-1, 784).astype("float32") / 255

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(X_train, y_train, epochs=5, validation_split=0.1)
test_loss, test_accuracy = model.evaluate(X_test, y_test)
```

## CNN pooling

**Q. What does “pooling downsamples a feature map” mean?**  
A feature map is a grid of scores showing where a filter responds to a pattern, such as a dark edge on a wall. A 2 × 2 **max pooling** layer with stride 2 divides the grid into non-overlapping blocks of four values. Each block supplies one number to the next layer: its largest score.

**Q. Why can a small shift give the same pooled result?**  
Follow the strongest response as the crack edge shifts one position.

| Same block | Top row | Bottom row | Maximum |
|---|---|---|---:|
| Before the shift | 9, 2 | 1, 3 | **9** |
| After the shift | 2, 9 | 1, 3 | **9** |

The next layer sees 9 in both cases because the strongest response stayed inside the same block. If the response crosses a block boundary, the pooled output can change.

**Q. Which dimensions shrink, and why does that save computation?**  
Height and width shrink. A `(64, 64, 16)` tensor becomes `(32, 32, 16)`. Each of the 16 maps now has **1,024 positions instead of 4,096**, so the next convolution has one-quarter as many positions to process. The tradeoff is less precise location information, which matters if you want to trace a thin crack.

```python
# A separate CNN example. Each image has 16 feature maps.
pool = layers.MaxPooling2D(pool_size=2, strides=2)
maps = keras.Input(shape=(64, 64, 16))
print(pool(maps).shape)  # (None, 32, 32, 16); None is the batch size
```
