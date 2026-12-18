# Viva preparation - every member must answer all of these

## Data & preprocessing
1. Why divide pixels by 255? Why flatten to 784 for the MLP but not for the CNN?
2. What is the train / validation / test split and why do we need all three? Which one chose the hyper-parameters?
3. What does one-hot encoding do and where is it used?

## From-scratch MLP
4. Write the forward pass for a 784-128-10 network and give every array's shape.
5. Why do we need non-linear activations? What happens with none?
6. Derive dZ2 = A2 - Y for softmax + cross-entropy. (Hint: dL/dz_i = p_i - y_i.)
7. Derive dW1 and dZ1 = (dZ2 W2^T) * f'(Z1). Where does the chain rule appear?
8. Why divide gradients by the batch size m?
9. Why He init for ReLU and Xavier for sigmoid/tanh? What breaks with all-zero init?
10. Why subtract the row max inside softmax?
11. Explain the gradient check. Why a centred difference and what relative error is acceptable? (Why did ReLU need non-zero biases?)
12. Batch vs mini-batch vs stochastic gradient descent: trade-offs. What is an epoch?

## Experiments
13. What did a too-small / too-large learning rate look like in your curves? Which activation was most sensitive and why (vanishing gradients for sigmoid)?
14. How did hidden-unit count affect accuracy, overfitting and time?
15. Read your loss curves: is the model overfitting? How can you tell? How could you reduce it (L2, early stopping, dropout)?
16. Which digits does the model confuse most and why?
17. Precision vs recall; why accuracy alone can mislead (not here, but in general).

## CNN & comparison
18. What do convolution and max-pooling do? How many parameters in Conv(1->16, 3x3)?
19. Why does the CNN beat the MLP? Why does it have fewer parameters than a big MLP yet higher accuracy?
20. Why Adam for the CNN but SGD for the MLP comparison? Is that comparison fair? (Be honest about it.)

## Demo & ethics
21. Walk through `preprocess.to_mnist`. Why invert, crop, scale to 20x20, centre by mass?
22. Why can the model fail on your own handwriting or on Urdu digits? (Dataset bias.)
23. Misuse scenarios (forged cheques, document fraud), privacy, and mitigations. Pakistani context.
24. Which parts of the code were AI-assisted and what did you verify yourself?

## Extra results
25. Why does accuracy fall when digits are shifted by 2 pixels, and why does the CNN fall less?
26. The validation loss of the final MLP spikes around epoch 11. Why? How would you fix it?
