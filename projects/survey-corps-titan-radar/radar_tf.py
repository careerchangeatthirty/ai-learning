from statistics import stdev

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def generate_train_test_split(dataset,val_split,test_split):
    x_train = dataset[:]

if __name__ == "__main__":

    #Create input ddata
    x_normal = tf.random_normal_initializer(mean=[8,10],stddev=[2.5,3])(shape=(1000,2))
    x_abnormal = tf.random_normal_initializer(mean=[12,25],stddev=[3,5])(shape=(1000,2))
    x = tf.concat([x_normal,x_abnormal],axis=0)
    x = tf.constant(x)
    #Create label data
    y_normal = tf.zeros(shape=(1000,1))
    y_abnormal = tf.ones(shape=(1000,1))
    y = tf.concat([y_normal,y_abnormal],axis=0)
    y = tf.constant(y)
    #opted to not permutate the tensors as this already shown to be understood in radar_numpy
    #initialize wweight matrix and Bias vector for a single neuron thats expected to get 2 input features per sample
    W = tf.Variable(initial_value=np.zeros(shape=(2,1)),dtype="float32")
    B = tf.Variable(initial_value=np.zeros(shape=(1,)),dtype="float32")

    learning_rate = 0.001
    #print(x.dtype)
    #print(W.dtype)
    #I realize here that I'm not looping and do one massive gradient operation on the full dataset
    epochs = 10
    print("Start training....")
    for epoch in range(epochs):
        with tf.GradientTape(persistent=True) as tape:
            y_pred = tf.matmul(x,tf.cast(W,tf.float32))
            y_pred = tf.add(y_pred,tf.cast(B,tf.float32))
            loss = tf.reduce_mean(tf.square(y-y_pred))

        gradient_W = tape.gradient(loss,W)
        #print(gradient_W)
        gradient_B = tape.gradient(loss,B)
        #print(gradient_B)
        #print(f"loss:{loss}")

        W.assign_sub(learning_rate*gradient_W)
        B.assign_sub(learning_rate*gradient_B)
    #print(x.shape)
    print("Finish training....")
    #0.5 = x[:,0]*W[0,:] + x[:,1]*W[1,:]+B[0] #Op Y=0.5 ligt decision boundary dus functie omvormen
    #x[:,0] = 0.5/W[0,:] - x[:,1]*W[1,:]-B[0]
    print(W.shape)
    plt.scatter(x=x[:1000,0],y=x[:1000,1],label=y[:1000],c='b')
    plt.scatter(x=x[1000:-1,0],y=x[1000:-1,1],label=y[1000:-1],c='r')
    h = np.linspace(x[:,0].numpy().min()-1,x[:,0].numpy().max()+1,200)
    speed_boundary = (0.5-B-W[0]*h) / W[1]
    plt.plot(h,speed_boundary)
    plt.show()

