import numpy as np
from sklearn.datasets import load_iris

#class Dense Layer:
class Dense_Layer:
    
    def __init__(self, features_dim, number_of_neurons,weight_regularizer_l1=0, weight_regularizer_l2=0,bias_regularizer_l1=0, bias_regularizer_l2=0):
        
        self.weights = np.random.randn(features_dim, number_of_neurons) * 0.01
        self.biases = np.zeros((1, number_of_neurons)) 
        
        
        # Regularization strength
        self.weight_regularizer_l1 = weight_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases
        return self.output

    def backward(self, dvalues):
        
        #dvalues: gradient from the next layer
        
        # Gradient on parameters
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        
        # Gradient on values
        self.dinputs = np.dot(dvalues, self.weights.T) 
        
        ## Gradients on regularization
        # L1 on weights
        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1
        # L2 on weights
        if self.weight_regularizer_l2 > 0:
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights  
            
        # L1 on biases
        if self.bias_regularizer_l1 > 0:
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1
            self.dbiases += self.bias_regularizer_l1 * dL1
        # L2 on biases
        if self.bias_regularizer_l2 > 0:
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases
            
#class Activation ReLU:
class Activation_ReLU:
    
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)
        return self.output

    def backward(self, dvalues):
        
        # Gradient on values
        
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
             
#combined Softmax activation and Categorical Crossentropy loss function    
class Activation_Softmax_Loss_CategoricalCrossentropy:
    
    
    # Forward pass
    def forward(self, inputs, y_true):
        
        # a subtraction of the largest of the inputs to prevent very large numbers. 
        exp_values = np.exp(inputs - np.max(inputs, axis=1,keepdims=True))
        
        # Normalize them for each sample
        probabilities = exp_values / np.sum(exp_values, axis=1,keepdims=True)
        
        # Store output to use in backward pass
        self.output = probabilities
        
        # Number of samples in a batch
        samples = probabilities.shape[0]
        
        # Clip data to prevent np.log(0)= inf
        
        probabilities_clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
        
        # Probabilities for target values - only if categorical labels
        if len(y_true.shape) == 1:
            correct_confidences = probabilities_clipped[range(samples), y_true]
        
        # Mask values - only for one-hot encoded labels
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(probabilities_clipped * y_true, axis=1)
        
        # Losses
        negative_log_likelihoods = -np.log(correct_confidences)
        
        # Calculate mean loss
        data_loss = np.mean(negative_log_likelihoods)
        
        return data_loss
    
    
    # Backward pass
    def backward(self, dvalues, y_true):
        
        # Number of samples
        samples = len(dvalues)
        
        # If labels are one-hot encoded,
        # turn them into discrete values
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)
        # Copy so we can safely modify
        self.dinputs = dvalues.copy()
        # Calculate gradient
        self.dinputs[range(samples), y_true] -= 1
        # Normalize gradient
        self.dinputs = self.dinputs / samples 

## SGD optimizer
class Optimizer_SGD:

    def __init__(self, learning_rate=0.1,decay=0.,momentum=0.):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations=0
        self.momentum = momentum


    def update_params(self, layer):
        
        #Prevent overshooting when getting close to minimum
        #Decaying the learning rate → smaller and more precise steps near the minimum
        if self.decay:
            self.current_learning_rate = self.learning_rate * (1. / (1. + self.decay * self.iterations))
            self.iterations +=1  
        
        # Momentum updates
        if self.momentum:
            # If layer does not contain momentum arrays, create them
            if not hasattr(layer, 'weight_momentums'):
                layer.weight_momentums = np.zeros_like(layer.weights)
                layer.bias_momentums = np.zeros_like(layer.biases)
            
            # Build weight updates with momentum
            weight_updates = self.momentum * layer.weight_momentums - self.current_learning_rate * layer.dweights
            layer.weight_momentums = weight_updates
            
            # Build bias updates
            bias_updates = self.momentum * layer.bias_momentums - self.current_learning_rate * layer.dbiases
            layer.bias_momentums = bias_updates
            
            # Update weights and biases using momentum updates
            layer.weights += weight_updates
            layer.biases += bias_updates 
        else:
            # Vanilla SGD updates
        
            layer.weights -= self.current_learning_rate * layer.dweights
            layer.biases -= self.current_learning_rate * layer.dbiases      
        
# Regularization loss calculation class
class Regularization_Loss:
    
    def __init__(self):
        pass
    
   
    # L1 regularization
    def loss(self, layer):
        regularization_loss = 0
        
        # L1 on weights
        if layer.weight_regularizer_l1 > 0:
            regularization_loss += layer.weight_regularizer_l1 * np.sum(np.abs(layer.weights))
        
        # L1 on biases
        if layer.bias_regularizer_l1 > 0:
            regularization_loss += layer.bias_regularizer_l1 * np.sum(np.abs(layer.biases))
            
        # L2 on weights
        if layer.weight_regularizer_l2 > 0:
            regularization_loss += layer.weight_regularizer_l2 * np.sum(layer.weights * layer.weights)
            
        # L2 on biases
        if layer.bias_regularizer_l2 > 0:
            regularization_loss += layer.bias_regularizer_l2 * np.sum(layer.biases * layer.biases)
        
        return regularization_loss

# Dropout layer  
class Dropout_Layer:
    
    # Init
    def __init__(self, rate):
        # Store rate, we invert it as for example for dropout
        # of 0.1 we need success rate of 0.9
        self.rate = 1 - rate
        
    # Forward pass
    def forward(self, inputs):
        # Save input values
        self.inputs = inputs
        # Apply mask & scale up (inverted dropout to compensate for dropped neurons)
        self.binary_mask = np.random.binomial(1, self.rate,size=inputs.shape) / self.rate
        # Apply mask to output values
        self.output = inputs * self.binary_mask
        
    # Backward pass
    def backward(self, dvalues):
        # Gradient on values
        self.dinputs = dvalues * self.binary_mask
        
# create dataset

data = load_iris()
x = data.data     #shape (150,4)
y = data.target   #shape (150,)  
      
            
# create Dense layer with 4 input features and 5 output values
dense1=Dense_Layer(features_dim=4, number_of_neurons=512, weight_regularizer_l1= 5e-4, weight_regularizer_l2= 5e-4,) 

# Create ReLU activation layer 

activation_relu=Activation_ReLU() 

# Create dropout layer
dropout = Dropout_Layer(0.5)

# Create second Dense layer with 5 input features
# (should be equal to number of neurons from first layer )
# and 10 output values (number of neurons)  
dense2=Dense_Layer(features_dim=512, number_of_neurons=3,weight_regularizer_l1= 5e-4, weight_regularizer_l2= 5e-4,) 

# Create Softmax classifier’s combined loss and activation
loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

# Create regularization loss instance
regularizer = Regularization_Loss()

# Create optimizer
optimizer = Optimizer_SGD(decay=1e-3,momentum=0.5) 

# Train in loop 

for epoch in range(101):
    
    
    #shuffle the data
    
    indices = np.arange(len(x))

    np.random.shuffle(indices)
    x = x[indices] 
    y = y[indices]
    
    # Forward pass through first Dense layer
    dense1_output = dense1.forward(x)
    
    # Forward pass through ReLU activation function
    activation1_output = activation_relu.forward(dense1_output)
    
    # Perform a forward pass through Dropout layer
    dropout.forward(activation1_output)
    
    # Forward pass through second Dense layer
    dense2_output = dense2.forward(dropout.output)
    
    # Forward pass through Softmax activation and loss function
    data_loss = loss_activation.forward(dense2_output, y)
    
    # Calculate regularization penalty (use separate variable to avoid shadowing)
    reg_loss = regularizer.loss(dense1) + regularizer.loss(dense2)

    # Calculate overall loss
    loss = data_loss + reg_loss
    
    #calculate accuracy
    y_copy=y.copy()

    if len(y.shape) == 2:
     y_copy = np.argmax(y_copy, axis=1)
    predictions = np.argmax(loss_activation.output, axis=1)
    accuracy = np.mean(predictions == y_copy)    
    
    # Print epoch, loss and accuracy,learning rate
    if epoch % 10 == 0:
        print(f'Epoch: {epoch}, loss: {loss:.3f},accuracy: {accuracy:.3f},learning rate:{optimizer.current_learning_rate:.3f}')
    
    
    # Backward pass through Softmax activation and loss function
    loss_activation.backward(loss_activation.output, y) 
    
    # Backward pass through second Dense layer
    dense2.backward(loss_activation.dinputs) 
    
    # Backward pass through Dropout layer
    dropout.backward(dense2.dinputs)
    
    # Backward pass through ReLU activation function
    activation_relu.backward(dropout.dinputs)
    
    # Backward pass through first Dense layer
    dense1.backward(activation_relu.dinputs) 
    
    # Update weights and biases
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    
    
