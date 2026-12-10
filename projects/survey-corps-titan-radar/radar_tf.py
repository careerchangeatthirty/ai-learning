from statistics import stdev

import tensorflow as tf
import numpy as np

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
    W = tf.Variable(initial_value=np.zeros(shape=(2,1)))
    B = tf.Variable(initial_value=np.zeros(shape=(1,)))

    learning_rate = 0.001
    #print(x.dtype)
    #print(W.dtype)
    #I realize here that I'm not looping and do one massive gradient operation on the full dataset
    epoch = 10
    for epoch in range(epoch):
        with tf.GradientTape(persistent=True) as tape:
            y_pred = tf.matmul(x,tf.cast(W,tf.float32))
            y_pred = tf.add(y_pred,tf.cast(B,tf.float32))
            loss = tf.reduce_mean(tf.square(y-y_pred))

        gradient_W = tape.gradient(loss,W)
        print(gradient_W)
        gradient_B = tape.gradient(loss,B)
        print(gradient_B)
        print(f"loss:{loss}")

        W.assign_sub(learning_rate*gradient_W)
        B.assign_sub(learning_rate*gradient_B)



