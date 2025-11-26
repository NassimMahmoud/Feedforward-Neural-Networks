import numpy as np
from sklearn.datasets import load_diabetes

#class Dense Layer:
class Dense_Layer:
    
    def __init__(self, features_dim, number_of_neurons,weight_regularizer_l1=0, weight_regularizer_l2=0,bias_regularizer_l1=0, bias_regularizer_l2=0):
        # Initialize weights and biases
        self.weights = np.random.randn(features_dim, number_of_neurons) * 0.01
        self.biases = np.zeros((1, number_of_neurons)) 
        
        
        # Regularization strength
        self.weight_regularizer_l1 = weight_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs):
        # Forward pass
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
    
    # Forward pass
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)
        return self.output

    # Backward pass
    def backward(self, dvalues):
        
        # Gradient on values
        
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
             
#class Mean Squared Error Loss: 
class Mean_Squared_Error_Loss:
    
    
    # Forward pass
    def forward(self, inputs, y_true):
        
        self.inputs = inputs
        self.output = np.mean((y_true - inputs) ** 2)
        return self.output
    
    
    # Backward pass
    def backward(self, outputs, y_true):
        
        # Number of samples
        samples = len(outputs)
        
        # Gradient on values
        self.dinputs = -2 * (y_true - outputs)
        # Normalize gradient
        self.dinputs = self.dinputs / samples
    
#SGD optimizer
class Optimizer_SGD:
    
    # Initialize optimizer - set up learning rate and iteration counter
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

#class for linear activation function
class Activation_Linear:
    
    # Forward pass
    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs
        
    # Backward pass
    def backward(self, dvalues):
        self.dinputs = dvalues.copy()   
       
# create dataset
X, y = load_diabetes(return_X_y=True) #shape of X is (442,10)

X_min = X.min(axis=0)
X_max = X.max(axis=0)

x = (X - X_min) / (X_max - X_min)

y_min = y.min()
y_max = y.max()

y = (y - y_min) / (y_max - y_min)

y=y.reshape(-1,1)


# create Dense layer with 10 input features and 512 output values
dense1=Dense_Layer(features_dim=10, number_of_neurons=512, weight_regularizer_l1= 5e-4, weight_regularizer_l2= 5e-4,) 

# Create ReLU activation layer 
activation_relu=Activation_ReLU() 

# Create dropout layer
dropout = Dropout_Layer(0.7)

# Create second Dense layer with 512 input features
# (should be equal to number of neurons from first layer )
# and 1 output values (number of neurons)  
dense2=Dense_Layer(features_dim=512, number_of_neurons=1,weight_regularizer_l1= 5e-4, weight_regularizer_l2= 5e-4) 

# Create linear activation layer
linear_activation = Activation_Linear()

# Create MSE loss instance
Loss_fn = Mean_Squared_Error_Loss()

# Create regularization loss instance
regularizer = Regularization_Loss()

# Create optimizer
optimizer = Optimizer_SGD(decay=1e-3,momentum=0.5) 

# Train in loop 
for epoch in range(1001):
    
    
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
    
    # Forward pass through linear activation 
    linear_activation.forward(dense2_output)
    
    # Calculate data loss
    data_loss = Loss_fn.forward(linear_activation.output, y)
    
    # Calculate regularization penalty (use separate variable to avoid shadowing)
    reg_loss = regularizer.loss(dense1) + regularizer.loss(dense2)

    # Calculate overall loss
    loss = data_loss + reg_loss
    
    
    # Print epoch, loss and accuracy,learning rate
    if epoch % 100 == 0:
        print(f'Epoch: {epoch}, loss: {loss:.3f},learning rate:{optimizer.current_learning_rate:.3f}')
    
    # Backward pass through Loss function
    Loss_fn.backward(linear_activation.output, y) 
    
    # Backward pass through linear activation
    linear_activation.backward(Loss_fn.dinputs) 
    
    # Backward pass through second Dense layer
    dense2.backward(linear_activation.dinputs) 
    
    # Backward pass through Dropout layer
    dropout.backward(dense2.dinputs)
    
    # Backward pass through ReLU activation function
    activation_relu.backward(dropout.dinputs)
    
    # Backward pass through first Dense layer
    dense1.backward(activation_relu.dinputs) 
    
    # Update weights and biases
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    
    
