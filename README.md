 # Fashion-MNIST Image Classifier (CNN)

My first neural network project. I built a convolutional neural network that looks at a tiny 28x28 grayscale picture and decides which of 10 clothing types it is: T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag or ankle boot.

## How it did ?

**90.27% accuracy on the 10,000 test images.**

Some classes were easy and some were not:

| Class | F1 score |
|---|---|
| Trouser | 0.99 |
| Sandal, Bag | 0.98 |
| Ankle boot | 0.97 |
| Sneaker | 0.96 |
| Dress | 0.89 |
| T-shirt/top, Pullover | 0.85 |
| Coat | 0.84 |
| **Shirt** | **0.72** |

Shoes, bags and trousers are almost always right. Tops are where it struggles.

## What I noticed

**Shirts are the problem.** Only 647 of 1,000 shirts were identified correctly. The model kept calling them T-shirts (122 times), coats (102) or pullovers (77). To be fair, at 28x28 pixels these are hard to tell apart even for a person.

### Confusion Matrix

![Confusion matrix](outputs/confusion_matrix.png)

**Some mistakes are understandable.** A long dress that looks like a coat, a coat that looks like a pullover. A few are just odd, like a sneaker predicted as a bag.

### Misclassified Examples

![Misclassified examples](outputs/misclassified.png)

**It overfits a little.** Training accuracy kept rising (about 93% by the last epoch) while validation accuracy stalled around 90-91%. I used early stopping, which restores the best weights, but a gap is still there. Data augmentation would probably help.

### Training Curves

![Training curves](outputs/training_curves.png)

## The model

```text
Conv(32) -> BatchNorm -> MaxPool
Conv(64) -> BatchNorm -> MaxPool
Flatten -> Dropout(0.4) -> Dense(128) -> Softmax(10)
```

- Optimizer: Adam
- Loss: sparse categorical crossentropy
- Batch size: 128, up to 20 epochs with early stopping (it stopped after 6)
- 10% of the training data held out for validation


```

## What I'd do next!!!

- Add data augmentation to reduce overfitting
- Try transfer learning
- Build a small web demo where you upload a photo
- Work on the shirt problem specifically

## Built with

Python, TensorFlow/Keras, scikit-learn, Matplotlib, Seaborn

## License

MIT